"""Bước 2 của pipeline: truy xuất lai (BM25 + dense) -> RRF -> reranker -> mở rộng -> ghép knowledge card."""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache

import numpy as np

from . import config, data, indexes
from .parser import _is_numeric_option

# ---------------------------------------------------------------- knowledge card


@lru_cache(maxsize=1)
def load_glossary() -> dict:
    return json.loads((config.CARDS_DIR / "glossary.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_table_cards() -> list[dict]:
    return json.loads((config.CARDS_DIR / "tables.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_formula_cards() -> list[dict]:
    """Tách formulas.md thành {id, title, keywords, body}. Bỏ dòng @check và dòng Từ khóa khỏi body."""
    text = (config.CARDS_DIR / "formulas.md").read_text(encoding="utf-8")
    parts = re.split(r"^## (F\d\d)\. (.+)$", text, flags=re.M)
    out = []
    for i in range(1, len(parts), 3):
        fid, title, body = parts[i], parts[i + 1].strip(), parts[i + 2]
        kws, lines = [], []
        for ln in body.strip().splitlines():
            if ln.startswith("- @check"):
                continue
            if ln.startswith("- Từ khóa:"):
                kws = [k.strip(" .") for k in ln.split(":", 1)[1].split(",") if k.strip(" .")]
                continue
            lines.append(ln)
        out.append({"id": fid, "title": title, "keywords": kws, "body": "\n".join(lines).strip()})
    return out


def _kw_in(text_lower: str, kw: str, text: str = "") -> bool:
    if len(kw) >= 2 and kw.isupper():   # viết tắt (HD, CAN, CRC, MTBF…): phân biệt hoa thường trên văn bản gốc
        return re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", text) is not None
    kw = kw.lower()
    if len(kw) < 3:
        return False
    return re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", text_lower) is not None


@lru_cache(maxsize=1)
def _kw_weights() -> dict[str, float]:
    """Từ khóa xuất hiện ở k thẻ chỉ được 1/k điểm, để từ khóa đặc trưng của một thẻ thắng từ khóa dùng chung."""
    df: dict[str, int] = {}
    for f in load_formula_cards():
        for k in {k.lower() for k in f["keywords"]}:
            df[k] = df.get(k, 0) + 1
    return {k: 1.0 / n for k, n in df.items()}


def keyword_scores(text: str) -> dict[str, tuple[int, float, int]]:
    """{id thẻ: (số từ khóa khớp, tổng trọng số, độ dài từ khóa khớp dài nhất)} cho các thẻ có khớp."""
    t = text.lower()
    w = _kw_weights()
    out = {}
    for f in load_formula_cards():
        hits = [k for k in f["keywords"] if _kw_in(t, k, text)]
        if hits:
            out[f["id"]] = (len(hits), sum(w[k.lower()] for k in hits), max(len(k) for k in hits))
    return out


def match_formulas(text: str, is_calc: bool) -> list[dict]:
    """Chọn thẻ chỉ theo từ khóa (dự phòng khi không có reranker). Ngưỡng tính trên SỐ từ khóa khớp
    (≥1 nếu câu tính toán, ≥2 nếu không); xếp theo tổng trọng số, hòa thì từ khóa khớp dài hơn đứng trước."""
    kw = keyword_scores(text)
    cards = {f["id"]: f for f in load_formula_cards()}
    ok = [(s, ln, fid) for fid, (n, s, ln) in kw.items() if n >= (1 if is_calc else 2)]
    ok.sort(key=lambda x: (-x[0], -x[1]))
    return [cards[fid] for *_, fid in ok[: 3 if is_calc else 2]]


def card_text(f: dict) -> str:
    return f"{f['title']}\n{f['body']}\nTừ khóa: {', '.join(f['keywords'])}"


def select_formulas(text: str, is_calc: bool, rerank_scores: list[float]) -> list[dict]:
    """Chọn thẻ theo điểm reranker (câu hỏi, nội dung thẻ) cộng điểm từ khóa.

    Khớp từ khóa thuần bỏ sót khi đề diễn đạt khác thẻ (đo trên 19 câu chưa dùng để chỉnh: 10/19
    so với 19/19 khi dùng reranker). rerank_scores theo đúng thứ tự load_formula_cards().
    """
    cards = load_formula_cards()
    kw = keyword_scores(text)
    scored = []
    for f, r in zip(cards, rerank_scores):
        n, s, _ = kw.get(f["id"], (0, 0.0, 0))
        score = float(r) + config.FORMULA_KW_BONUS * min(s, 1.0)
        if score >= (config.FORMULA_MIN_CALC if is_calc else config.FORMULA_MIN_LOOKUP):
            scored.append((score, f))
    scored.sort(key=lambda x: -x[0])
    return [f for _, f in scored[: 3 if is_calc else 2]]


def match_tables(text: str) -> list[dict]:
    t = text.lower()
    out = []
    for tb in load_table_cards():
        if any(_kw_in(t, k, text) for k in tb["keywords"]):
            out.append(tb)
    return out


_ABBR_TOKEN = re.compile(r"(?<![\w/+\-])[A-Za-z][A-Za-z0-9]*(?:[/+\-][A-Za-z0-9]+)*(?![\w/+\-])")


def find_abbreviations(text: str) -> list[str]:
    g = load_glossary()
    seen: list[str] = []
    for tok in _ABBR_TOKEN.findall(text):
        if tok in g and tok not in seen:
            seen.append(tok)
    return seen


def expand_query(q: str) -> str:
    """Thêm tên đầy đủ của các viết tắt có trong glossary vào cuối truy vấn."""
    g = load_glossary()
    extra = [g[a]["full"] for a in find_abbreviations(q)[:3] if g[a]["full"].lower() not in q.lower()]
    return q + (" (" + "; ".join(extra) + ")" if extra else "")


# ---------------------------------------------------------------- tra trực tiếp Hình/Bảng/mục

_REF = {
    "hinh": re.compile(r"[Hh]ình\s+(\d+(?:\.\d+)+)"),
    "bang": re.compile(r"[Bb]ảng\s+(\d+(?:\.\d+)+)"),
    "muc": re.compile(r"(?:[Mm]ục|[Pp]hần)\s+(\d+(?:\.\d+)*)"),
}


def direct_refs(text: str) -> list[str]:
    ix = data.load_index()
    out: list[str] = []
    for key, rx in _REF.items():
        for ref in rx.findall(text):
            v = ix[key].get(ref)
            if v and v["chunk_id"] not in out:
                out.append(v["chunk_id"])
    return out


# ---------------------------------------------------------------- hợp nhất và chọn lọc


def rrf(ranked_lists: list[list[str]], k: int = config.RRF_K) -> list[tuple[str, float]]:
    score: dict[str, float] = {}
    for lst in ranked_lists:
        for rank, cid in enumerate(lst, 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda x: -x[1])


def limit_figures(ranked: list[str], top_k: int, max_figs: int, forced: list[str] | None = None) -> list[str]:
    """Lấy top_k theo thứ tự, tối đa max_figs chunk hình. Chunk trong `forced` (nhắc thẳng Hình x.y) luôn được giữ."""
    cs = data.load_chunks()
    forced = forced or []
    out = list(dict.fromkeys(forced))[:top_k]
    figs = 0
    for cid in ranked:
        if len(out) >= top_k:
            break
        if cid in out:
            continue
        if cs[cid]["type"] == "figure":
            if figs >= max_figs:
                continue
            figs += 1
        out.append(cid)
    return out


def expand_context(top_ids: list[str], extra_ids: list[str], budget: int = config.CONTEXT_WORD_BUDGET,
                   parent_max_words: int = config.PARENT_MAX_WORDS) -> list[str]:
    """Danh sách chunk đưa vào ngữ cảnh, theo thứ tự trong sách.

    Ưu tiên: (0) top_ids luôn có mặt; (1) extra_ids (chunk bảng của card) và chunk được `links` trỏ tới;
    (2) chunk cha nếu ≤ parent_max_words, nếu không thì chunk liền kề ±1. Các mức 1–2 dừng khi hết ngân sách từ.
    """
    cs = data.load_chunks()
    chosen: list[str] = []
    used = 0

    def add(cid: str, force: bool = False) -> None:
        nonlocal used
        if cid in chosen or cid not in cs:
            return
        w = cs[cid]["words"]
        if force or used + w <= budget:
            chosen.append(cid)
            used += w

    for cid in top_ids:
        add(cid, force=True)
    for cid in extra_ids:
        add(cid)
    for cid in top_ids:
        for t in data.linked(cid):
            add(t)
    for cid in top_ids:
        p = data.parent_of(cid)
        if p["words"] <= parent_max_words:
            for child in p["child_ids"]:
                add(child)
        else:
            for nb in data.neighbors(cid):
                add(nb)
    return sorted(chosen, key=lambda c: cs[c]["seq"])


def _cite(c: dict) -> str:
    a, b = c["page_print"]
    pages = f"tr. {a}" if a == b else f"tr. {a}–{b}"
    return f"[{c['id']}] {c['breadcrumb']} ({pages})"


def format_context(context_ids: list[str], formulas: list[dict], glossary_lines: list[str]) -> str:
    cs = data.load_chunks()
    parts = []
    if formulas:
        parts.append("## Công thức liên quan (knowledge card)\n" + "\n\n".join(
            f"### {f['id']}. {f['title']}\n{f['body']}" for f in formulas))
    if glossary_lines:
        parts.append("## Viết tắt\n" + "\n".join(glossary_lines))
    parts.append("## Trích đoạn giáo trình\n" + "\n\n".join(
        f"{_cite(cs[c])}\n{data.prompt_field(cs[c])}" for c in context_ids))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- bộ truy xuất


class Retriever:
    def __init__(self, dense_model: str = config.DENSE_MODEL, use_reranker: bool = True):
        self.dense_model = dense_model
        self.use_reranker = use_reranker
        self._reranker = None

    # --- reranker nạp lười để test không có reranker vẫn chạy nhanh
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            from agent.indexes import model_dtype

            self._reranker = CrossEncoder(str(config.RERANK_PATH), max_length=config.RERANK_MAX_LEN,
                                          model_kwargs={"dtype": model_dtype()})
        return self._reranker

    def build_queries(self, stem: str, options: dict | None) -> list[str]:
        qs = [stem]
        for text in (options or {}).values():
            if text and not _is_numeric_option(text):
                qs.append(f"{stem} {text}")
        return [expand_query(q) for q in qs[:7]]

    def candidates(self, queries: list[str]) -> list[tuple[str, float]]:
        lists = [[c for c, _ in indexes.bm25_search(q, config.BM25_K)] for q in queries]
        emb, ids = indexes._load_dense(self.dense_model)
        qv = indexes.encode_queries(self.dense_model, queries)
        sims = qv @ emb.T
        for row in sims:
            order = np.argsort(-row)[: config.DENSE_K]
            lists.append([ids[i] for i in order])
        # trang "Danh mục thuật ngữ" chỉ có tên và số trang, không có nội dung: card glossary.json thay vai trò này
        cs = data.load_chunks()
        return [(c, s) for c, s in rrf(lists) if cs[c]["part"] != "glossary"]

    def rerank_scored(self, query: str, cand_ids: list[str]) -> list[tuple[str, float]]:
        cs = data.load_chunks()
        pairs = [(query, data.rerank_field(cs[c])) for c in cand_ids]
        scores = self.reranker().predict(pairs, batch_size=8, show_progress_bar=False)
        return sorted(zip(cand_ids, map(float, scores)), key=lambda x: -x[1])

    def rerank(self, query: str, cand_ids: list[str]) -> list[str]:
        return [c for c, _ in self.rerank_scored(query, cand_ids)]

    def option_candidates(self, option_queries: list[str], k: int = config.OPT_CAND_K) -> list[str]:
        """Ứng viên tìm riêng bằng chữ của từng phương án (k đoạn đầu mỗi phương án): đoạn chỉ khớp một phương án
        thường bị thân câu hỏi đẩy khỏi danh sách gộp chung (cv_F_03: đoạn CSRD xếp 31/20)."""
        if not option_queries:
            return []
        cs = data.load_chunks()
        emb, ids = indexes._load_dense(self.dense_model)
        qv = indexes.encode_queries(self.dense_model, option_queries)
        out: list[str] = []
        for q, v in zip(option_queries, qv):
            bm = [c for c, _ in indexes.bm25_search(q, config.BM25_K)]
            de = [ids[i] for i in np.argsort(-(emb @ v))[: config.DENSE_K]]
            fused = [c for c, _ in rrf([bm, de]) if cs[c]["part"] != "glossary"]
            out += [c for c in fused[:k] if c not in out]
        return out

    def rerank_per_option(self, stem_query: str, option_queries: list[str],
                          cand_ids: list[str]) -> tuple[list[str], float | None]:
        """Câu nhiều đáp án: mỗi phương án là một nhận định riêng cần bằng chứng riêng. Xếp theo thân câu hỏi,
        nhưng đưa đoạn tốt nhất của từng phương án lên đầu để không phương án nào thiếu bằng chứng.
        Chấm đoạn của phương án bằng CHỈ chữ của phương án: ghép thêm thân câu hỏi thì thân câu lấn át
        (cv_H_07: đề nói về chi phí đầu tư nên đoạn "5 triệu thiết bị PROFIBUS" của phương án B rơi xuống hạng 5)."""
        cs = data.load_chunks()
        queries = [stem_query] + option_queries
        pairs = [(q, data.rerank_field(cs[c])) for q in queries for c in cand_ids]
        scores = self.reranker().predict(pairs, batch_size=16, show_progress_bar=False)
        n = len(cand_ids)
        by_q = [sorted(zip(cand_ids, scores[i * n:(i + 1) * n]), key=lambda x: -x[1]) for i in range(len(queries))]
        head = []
        for ranked_q in by_q[1:]:
            c = ranked_q[0][0]
            if c not in head:
                head.append(c)
        top = float(by_q[0][0][1]) if by_q[0] else None
        return head + [c for c, _ in by_q[0] if c not in head], top

    def retrieve(self, stem: str, options: dict | None = None, is_calc: bool = False, per_option: bool = False) -> dict:
        t0 = time.perf_counter()
        full_text = stem + " " + " ".join((options or {}).values())
        forced = direct_refs(full_text)[:3]
        queries = self.build_queries(stem, options)
        fused = self.candidates(queries)
        t1 = time.perf_counter()

        cand = [c for c, _ in fused[: config.RERANK_N]]
        top_score = None   # điểm reranker cao nhất giữa thân câu hỏi và giáo trình: thấp = đề không liên quan tới sách
        if not self.use_reranker or not cand:
            ranked = cand
        elif per_option and options:
            opt_q = [expand_query(t) for t in options.values() if t][:6]
            cand += [c for c in self.option_candidates(opt_q) if c not in cand]
            ranked, top_score = self.rerank_per_option(queries[0], opt_q, cand)
        else:
            scored = self.rerank_scored(queries[0], cand)
            ranked, top_score = [c for c, _ in scored], scored[0][1]
        t2 = time.perf_counter()

        top = limit_figures(ranked, config.TOP_K, config.MAX_FIGS, forced)
        if self.use_reranker:
            cards_txt = [card_text(f) for f in load_formula_cards()]
            rs = self.reranker().predict([(full_text, c) for c in cards_txt], batch_size=len(cards_txt),
                                         show_progress_bar=False)
            formulas = select_formulas(full_text, is_calc, list(rs))
        else:
            formulas = match_formulas(full_text, is_calc)
        tables = match_tables(full_text)
        gl = [f"- {a}: {load_glossary()[a]['full']}" for a in find_abbreviations(full_text)[:8]]
        context_ids = expand_context(top, [t["chunk_id"] for t in tables])
        return {
            "chunks": top,
            "context_ids": context_ids,
            "formulas": [f["id"] for f in formulas],
            "tables": [t["id"] for t in tables],
            "queries": queries,
            "top_score": top_score,
            "context": format_context(context_ids, formulas, gl),
            "timings": {"fuse_s": round(t1 - t0, 2), "rerank_s": round(t2 - t1, 2),
                        "total_s": round(time.perf_counter() - t0, 2)},
        }


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
