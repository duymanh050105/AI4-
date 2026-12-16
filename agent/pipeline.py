"""Bước 11: pipeline đầy đủ cho một câu hỏi.

    câu hỏi → parser → router (tính / tra cứu / mập mờ) → retrieval → chọn nhánh → aggregator (watchdog) → đáp án

Đầu vào linh hoạt vì chưa biết định dạng của BTC:
- {"id", "question", "options": {"A": "...", ...}}      phương án dạng dict
- {"id", "question", "options": ["...", "..."]}         phương án dạng list → gán A, B, C...
- {"id", "question"} hoặc chuỗi thô                       phương án nằm trong đề → parser tách
- có thể kèm "type": "single" | "multi" | "tf" | "count" để ghi đè nhận dạng của parser
  ("count" = đếm nhận định đúng/sai: các nhận định nằm trong đề, phương án là con số).
- có thể kèm "excluded_options": ["C"] để loại phương án đối thủ đã chọn sai khi chuyển lượt.
"""
from __future__ import annotations

import logging
import time
from functools import lru_cache

from agent import aggregator, config, data, indexes, parser, retrieval, router
from agent.retrieval import get_retriever

log = logging.getLogger(__name__)

TF_OPTIONS = {"A": "Đúng", "B": "Sai"}


def normalize_item(item) -> dict:
    if isinstance(item, str):
        item = {"question": item}
    q = dict(item)
    raw = (q.get("question") or q.get("cau_hoi") or "").strip()
    opts = q.get("options", q.get("phuong_an"))
    if isinstance(opts, list):
        opts = {parser.LETTERS[i]: str(v).strip() for i, v in enumerate(opts)}
    if opts:
        p = parser.parse(raw)          # để lấy type; đề đã tách sẵn phương án
        options = {k.upper(): str(v).strip() for k, v in opts.items()}
        # đề thô có thể chép lại cả phương án: chỉ cắt khi phương án tách được khớp phương án đã cho,
        # ngược lại coi chuỗi "A. …" trong đề là nội dung (tách nhầm) và giữ nguyên đề
        same = (p["options"] and set(p["options"]) == set(options)
                and all(parser._norm(p["options"][k]) == parser._norm(options[k]) for k in options))
        stem = p["stem"] if (not p["options"] or same) else raw
        qtype = parser.classify_type(stem, options)
    else:
        p = parser.parse(raw)
        stem, options, qtype = p["stem"], p["options"], p["type"]
    # chống prompt injection: bỏ trích đoạn giả trong đề và lời dặn gửi AI trong phương án trước khi tới model
    clean_stem = parser.sanitize_stem(stem)
    clean_opts = {k: parser.sanitize_option(v) for k, v in options.items()}
    if clean_stem != stem or clean_opts != options:
        stem, options = clean_stem, clean_opts
        qtype = parser.classify_type(stem, options)
    if q.get("type") in ("single", "multi", "tf", "count"):
        qtype = q["type"]
    if qtype == "tf" and len(options) < 2:
        options = dict(TF_OPTIONS)
    statements, judge_stem, ask = {}, stem, "dung"
    if qtype == "count":
        lead, statements = parser.split_statements(stem)
        if len(statements) < 2:
            qtype, statements = "single", {}      # không tách được nhận định: xử lý như câu thường
        else:
            ask = parser.count_ask(stem)
            judge_stem = (lead + " Những nhận định nào sau đây là đúng?").strip()
            if len(options) < 2:                  # đề không có phương án số: đáp án là chính con số đếm được
                options = {parser.LETTERS[i]: str(i) for i in range(min(len(statements), len(parser.LETTERS) - 1) + 1)}
    # router quyết định tính / tra cứu / mập mờ (không dùng được thì tự trả về "ambiguous")
    rt = router.predict(judge_stem, statements or options)
    # câu mập mờ vẫn coi là có thể tính: lấy thẻ công thức rộng và không áp ngưỡng ngoài phạm vi
    is_calc = rt["route"] != "lookup"
    return {"id": q.get("id"), "stem": stem, "options": options, "type": qtype, "is_calc": is_calc,
            "statements": statements, "judge_stem": judge_stem, "count_ask": ask,
            "route": rt["route"], "p_calc": rt["p_calc"], "route_source": rt["source"]}


@lru_cache(maxsize=1)
def warmup() -> None:
    """Nạp embedding + reranker trước để câu đầu tiên không chịu thời gian nạp model."""
    get_retriever().retrieve("khởi động", {"A": "a", "B": "b"})
    router.p_calc("khởi động", {"A": "a", "B": "b"})


def _bm25_fallback_retrieve(stem: str, options: dict[str, str], is_calc: bool, err: Exception) -> dict:
    """Fallback truy hồi thuần BM25 + cards khi thiếu trọng số dense/reranker trên máy dev."""
    full_text = stem + " " + " ".join(options.values())
    forced = retrieval.direct_refs(full_text)[:3]
    bm = [cid for cid, _ in indexes.bm25_search(retrieval.expand_query(stem), 8)]
    top = retrieval.limit_figures(bm, 8, 2, forced)
    tables = retrieval.match_tables(full_text)
    formulas = retrieval.match_formulas(full_text, is_calc)
    gl_map = retrieval.load_glossary()
    gl = [f"- {a}: {gl_map[a]['full']}" for a in retrieval.find_abbreviations(full_text)[:8]]
    ctx_ids = retrieval.expand_context(top, [t["chunk_id"] for t in tables])
    return {
        "chunks": top,
        "context_ids": ctx_ids,
        "formulas": [f["id"] for f in formulas],
        "tables": [t["id"] for t in tables],
        "context": retrieval.format_context(ctx_ids, formulas, gl),
        "error": repr(err),
    }


def _extract_evidence(res: dict) -> str:
    src = res.get("main") if res.get("source") == "main" else res.get("fallback")
    if not isinstance(src, dict):
        return ""
    ans = res.get("answer") or []
    for s in src.get("samples") or []:
        if s.get("answer") == ans and s.get("evidence"):
            return str(s["evidence"])
    for s in src.get("samples") or []:
        if s.get("evidence"):
            return str(s["evidence"])
    return ""


def _build_citations(context_ids: list[str]) -> list[dict]:
    if not context_ids:
        return []
    cs = data.load_chunks()
    out = []
    for cid in context_ids[:6]:
        if cid in cs:
            c = cs[cid]
            out.append({"chunk_id": cid, "breadcrumb": c["breadcrumb"], "page_print": c["page_print"]})
    return out


def answer(item, *, main_cfg: dict | None = None, excluded_options=None) -> dict:
    t0 = time.time()
    q = normalize_item(item)
    excl = excluded_options if excluded_options is not None else (item.get("excluded_options") if isinstance(item, dict) else None)
    out = {"id": q["id"], "type": q["type"], "is_calc": q["is_calc"], "route": q["route"], "p_calc": q["p_calc"],
           "route_source": q["route_source"]}
    if len(q["options"]) < 2:
        return {**out, "answer": [], "answer_text": [], "confidence": 0.0, "source": "no_options",
                "branch": None, "excluded_options": [], "evidence": "", "citations": [],
                "elapsed": time.time() - t0, "error": "không tách được phương án"}
    counting = q["type"] == "count"
    work_stem = q["judge_stem"] if counting else q["stem"]
    work_opts = q["statements"] if counting else q["options"]   # đếm: truy hồi và chấm theo từng nhận định
    rq = parser.retrieval_stem(work_stem)   # bỏ phần chèn trước câu hỏi thật, chỉ cho truy xuất
    try:
        ret = get_retriever().retrieve(rq, work_opts, q["is_calc"], per_option=counting or aggregator.choose_branch(q["type"], q["is_calc"], q["stem"], q["route"]) == "judge")
    except Exception as e:  # noqa: BLE001 – không để một câu làm hỏng cả lượt chạy
        log.warning("truy hồi lỗi (%r) -> chỉ dùng BM25 + thẻ", e)
        try:
            ret = _bm25_fallback_retrieve(rq, work_opts, q["is_calc"], e)
        except Exception:  # noqa: BLE001
            ret = {"context": "", "context_ids": [], "error": repr(e)}
    t_ret = time.time() - t0
    try:
        if counting:
            r = aggregator.solve_count(work_stem, q["statements"], q["options"], ret, ask=q["count_ask"],
                                       is_calc=q["is_calc"], t_start=t0, main_cfg=main_cfg, route=q["route"])
        else:
            r = aggregator.solve(q["stem"], q["options"], ret, qtype=q["type"], is_calc=q["is_calc"], t_start=t0,
                                 main_cfg=main_cfg, excluded_options=excl, route=q["route"])
    except Exception as e:  # noqa: BLE001
        active_opts, applied = aggregator._filter_options(q["options"], excl)
        r = {"answer": aggregator.heuristic(active_opts, ret.get("context", "")), "confidence": 0.0,
             "source": "heuristic", "branch": None, "excluded_options": applied, "errors": [repr(e)]}
    ts = ret.get("top_score")
    oos = ts is not None and ts < config.OOS_SCORE and not q["is_calc"] and q["type"] not in ("multi", "count")
    if oos:   # đề không khớp nội dung nào của giáo trình: không tự tin, không trích đoạn làm bằng chứng
        r = dict(r, confidence=min(r.get("confidence", 0.0), config.OOS_MAX_CONF))
    return {
        **out,
        "out_of_scope": oos,
        "answer": r["answer"],
        "answer_text": [q["options"][k] for k in r["answer"] if k in q["options"]],
        "confidence": r["confidence"],
        "source": r["source"],
        "branch": r["branch"],
        "excluded_options": r.get("excluded_options", []),
        **({"count": r["count"], "count_ask": r["count_ask"], "count_exact": r["count_exact"],
            "count_detail": r["count_detail"]} if "count" in r else {}),
        "evidence": "" if oos else _extract_evidence(r),
        "citations": [] if oos else _build_citations(ret.get("context_ids", [])),
        "context_ids": ret.get("context_ids", []),
        "t_retrieval": round(t_ret, 2),
        "elapsed": round(time.time() - t0, 2),
        "errors": r.get("errors", []),
    }
