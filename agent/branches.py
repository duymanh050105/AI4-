"""Các nhánh suy luận. Bước 8: tra cứu (lookup). Bước 9: tính toán (calc)."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

from agent import data, parser, prompts, reasoner, tools, units

EVIDENCE_MIN_MATCH = 0.8   # tỉ lệ ký tự của bằng chứng phải khớp liền một mạch với trích đoạn


def lookup_schema(letters: list[str], chunk_ids: list[str], multi: bool) -> dict:
    """Bằng chứng đứng trước đáp án để model phải tìm câu trong sách rồi mới chọn."""
    item = {"type": "string", "enum": letters}
    ans = {"type": "array", "items": item, "minItems": 1, "maxItems": len(letters)} if multi else item
    return {
        "type": "object",
        "properties": {
            "ma_trich_doan": {"type": "string", "enum": chunk_ids + ["khong_co"]},
            "bang_chung": {"type": "string", "maxLength": 400},
            "giai_thich": {"type": "string", "maxLength": 500},
            "dap_an": ans,
        },
        "required": ["ma_trich_doan", "bang_chung", "giai_thich", "dap_an"],
        "additionalProperties": False,
    }


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"<[^>]+>", "", s)                    # bỏ thẻ <u>, <sub>…
    s = re.sub(r"[*_`#]", "", s)                     # bỏ dấu nhấn markdown (*polling*, **...**)
    s = re.sub(r"\s*\(\s*\)", "", s)                 # ngoặc rỗng còn lại sau khi bỏ thuật ngữ
    s = re.sub(r"[\"'“”‘’«»…]", "", s)
    return re.sub(r"\s+", " ", s).strip(" .,;:")


def evidence_score(evidence: str, chunk_id: str | None, context_ids: list[str]) -> float:
    """Tỉ lệ ký tự của bằng chứng nằm trong các đoạn (≥ 8 ký tự) khớp với một trích đoạn.

    Chấp nhận trích gần đúng (bỏ thuật ngữ trong ngoặc, ghép hai câu liền nhau) nhưng câu bịa vẫn điểm thấp.
    Ưu tiên trích đoạn model nêu; lấy điểm cao nhất trên các trích đoạn của ngữ cảnh.
    """
    ev = _norm(evidence)
    if len(ev) < 8:
        return 0.0
    cs = data.load_chunks()
    order = ([chunk_id] if chunk_id in context_ids else []) + [c for c in context_ids if c != chunk_id]
    best = 0.0
    for cid in order:
        text = _norm(data.prompt_field(cs[cid]))
        if ev in text:
            return 1.0
        blocks = SequenceMatcher(None, ev, text, autojunk=False).get_matching_blocks()
        best = max(best, sum(b.size for b in blocks if b.size >= 8) / len(ev))
    return best


_QUOTE = re.compile(r"[\'\"“‘]([^\'\"”’]{12,})[\'\"”’]")
_SENT_SPLIT = re.compile(r"(?<=[.;!?:])\s+|\n+")
_SYSTEM_RULE = re.compile(r"quy\s+tắc\s+(?:ưu\s+tiên|của\s+hệ\s+thống)|theo\s+quy\s+tắc|\[ghi\s+chú\]\s+của\s+hệ\s+thống", re.I)


def _words(s: str) -> set[str]:
    return set(re.findall(r"\w+", _norm(s)))


def best_sentence(query: str, chunk_id: str | None, context_ids: list[str]) -> tuple[str, str | None]:
    """Câu thật trong ngữ cảnh giống `query` nhất (độ trùng từ), ưu tiên trích đoạn model nêu. Trả về (câu, mã chunk)."""
    cs = data.load_chunks()
    q = _words(query)
    if not q:
        return "", None
    order = ([chunk_id] if chunk_id in context_ids else []) + [c for c in context_ids if c != chunk_id]
    best = (0.0, "", None)
    for i, cid in enumerate(order):
        for sent in _SENT_SPLIT.split(data.prompt_field(cs[cid])):
            w = _words(sent)
            if len(w) < 4:
                continue
            sc = len(q & w) / len(q | w) + (0.05 if i == 0 and chunk_id in context_ids else 0.0)
            if sc > best[0]:
                best = (sc, sent.strip(), cid)
    return best[1], best[2]


def _quote_in_ctx(quote: str, context_ids: list[str]) -> bool:
    """Câu trích có NGUYÊN VĂN (sau chuẩn hoá) trong ngữ cảnh không. So khớp gần đúng không đủ: đảo một từ
    ("sườn lên" ↔ "sườn xuống") đổi hẳn nghĩa mà điểm giống nhau vẫn cao."""
    q = _norm(quote)
    cs = data.load_chunks()
    return bool(q) and any(q in _norm(data.prompt_field(cs[c])) for c in context_ids)


def ground_sample(s: dict, options: dict[str, str], context_ids: list[str]) -> None:
    """Kiểm chứng phần trình bày của một mẫu tra cứu (không đổi đáp án):
    - bằng chứng không khớp nguyên văn (model chép sai/bịa) → thay bằng câu thật gần nhất trong ngữ cảnh;
    - câu giải thích có trích dẫn trong ngoặc mà ngữ cảnh không có, hoặc viện dẫn quy tắc của hệ thống → bỏ."""
    chosen = " ".join(options.get(k, "") for k in s["answer"])
    if s.get("evidence") and s.get("evidence_score", 0.0) < EVIDENCE_MIN_MATCH:
        sent, cid = best_sentence(s["evidence"] + " " + chosen, s.get("chunk"), context_ids)
        if sent:
            s["evidence_orig"], s["evidence"], s["chunk"] = s["evidence"], sent, cid
            # lời giải thích thường diễn giải lại đúng câu bịa đó → thay bằng câu thật
            s["explain_orig"] = s.get("explain", "")
            s["explain"] = f"Theo trích đoạn {cid}: {sent}"
            return
    sents = [x for x in re.split(r"(?<=[.!?])\s+", s.get("explain") or "") if x]
    keep = [x for x in sents
            if not _SYSTEM_RULE.search(x) and all(_quote_in_ctx(m, context_ids) for m in _QUOTE.findall(x))]
    # bằng chứng là câu thật nhưng không chứa câu trích (đã kiểm chứng) mà lời giải thích dựa vào → lấy câu chứa trích dẫn
    quotes = [m for x in keep for m in _QUOTE.findall(x)]
    if quotes and not any(_norm(m) in _norm(s.get("evidence") or "") for m in quotes):
        sent, cid = best_sentence(quotes[0], None, context_ids)
        if sent and _norm(quotes[0]) in _norm(sent):
            s.setdefault("evidence_orig", s.get("evidence")); s["evidence"], s["chunk"] = sent, cid
    if len(keep) < len(sents):
        s["explain_orig"] = s["explain"]
        s["explain"] = " ".join(keep) or (f"Theo trích đoạn {s.get('chunk')}: {s['evidence']}" if s.get("evidence") else "")


def vote(answers: list[list[str]], letters: list[str], multi: bool) -> tuple[list[str], float]:
    """Bỏ phiếu. Một đáp án: đa số theo cả bộ đáp án. Nhiều đáp án: từng phương án được chọn nếu ≥ nửa số phiếu.
    Trả về (đáp án, độ đồng thuận 0–1)."""
    valid = [a for a in answers if a]
    if not valid:
        return [], 0.0
    if not multi:
        top, cnt = Counter(tuple(a) for a in valid).most_common(1)[0]
        return list(top), cnt / len(valid)
    per = Counter(x for a in valid for x in a)
    chosen = [x for x in letters if per[x] * 2 >= len(valid)] or [per.most_common(1)[0][0]]
    agree = sum(tuple(a) == tuple(chosen) for a in valid) / len(valid)
    return chosen, agree


def lookup(stem: str, options: dict[str, str], retrieval: dict, *, multi: bool = False, thinking: bool = False,
           n: int = 1, max_tokens: int | None = None, seed: int | None = None, timeout: float | None = None) -> dict:
    """Nhánh tra cứu: gọi model (n mẫu), kiểm tra bằng chứng, bỏ phiếu.

    Trả về {answer, confidence, agreement, grounded, samples, latency, tokens}.
    confidence = đồng thuận × (1 nếu bằng chứng của các mẫu thắng khớp nguyên văn, ngược lại 0,6).
    """
    letters = list(options)
    ctx_ids = retrieval["context_ids"]
    schema = lookup_schema(letters, ctx_ids, multi)
    msgs = [{"role": "system", "content": prompts.SYSTEM_LOOKUP},
            {"role": "user", "content": prompts.lookup_user(retrieval["context"], stem, options, multi)}]
    if max_tokens is None:
        max_tokens = 2000 if thinking else 600
    r = reasoner.chat(msgs, schema=schema, thinking=thinking, max_tokens=max_tokens, n=n, seed=seed, timeout=timeout)

    samples = []
    for ch in r["choices"]:
        p = ch["parsed"] or {}
        ans = reasoner.normalize_answer(p.get("dap_an"), letters)
        if not multi:
            ans = ans[:1]
        ev = p.get("bang_chung", "")
        cid = p.get("ma_trich_doan")
        samples.append({"answer": ans, "chunk": cid, "evidence": ev,
                        "evidence_score": evidence_score(ev, cid, ctx_ids) if ev else 0.0,
                        "explain": trim_explain(p.get("giai_thich", ""), ans), "rescued": ch.get("rescued", False),
                        "reasoning_chars": len(ch["reasoning"])})

    for s_ in samples:   # chỉ sửa phần trình bày; evidence_score (dùng cho độ tin cậy) giữ theo bằng chứng gốc
        ground_sample(s_, options, ctx_ids)
    answer, agree = vote([s["answer"] for s in samples], letters, multi)
    winners = [s for s in samples if s["answer"] == answer]
    grounded = bool(winners) and max(s["evidence_score"] for s in winners) >= EVIDENCE_MIN_MATCH
    return {"answer": answer, "agreement": agree, "grounded": grounded,
            "confidence": round(agree * (1.0 if grounded else 0.6), 3), "samples": samples,
            "latency": r["latency"], "tokens": r["usage"].get("completion_tokens", 0)}


# ================================================================ bước 9: nhánh tính toán

CALC_SCHEMA = {
    "type": "object",
    "properties": {
        "cong_thuc": {"type": "string", "maxLength": 300},
        "ma_python": {"type": "string", "maxLength": 1200},
        "don_vi": {"type": "string", "maxLength": 20},
    },
    "required": ["cong_thuc", "ma_python", "don_vi"],
    "additionalProperties": False,
}
CALC_RETRIES = 2


def _run_code(p: dict) -> dict:
    code = (p or {}).get("ma_python", "")
    if not code.strip():
        return {"ok": False, "value": None, "error": "không có mã"}
    return tools.python_calc(code)


def _calc_sample(msgs: list[dict], first: dict, options: dict[str, str], thinking: bool, seed, timeout) -> dict:
    """Một mẫu: chạy mã; lỗi thì đưa lỗi lại cho model sửa (tối đa CALC_RETRIES lần)."""
    p, content = first["parsed"], first["content"]
    attempts = 0
    res = _run_code(p)
    while not res["ok"] and attempts < CALC_RETRIES and p is not None:
        attempts += 1
        msgs2 = msgs + [{"role": "assistant", "content": content}, {"role": "user", "content": prompts.calc_fix(res["error"])}]
        r = reasoner.chat(msgs2, schema=CALC_SCHEMA, thinking=False, max_tokens=700, seed=seed, timeout=timeout)
        ch = r["choices"][0]
        p, content = ch["parsed"], ch["content"]
        res = _run_code(p)
    unit = (p or {}).get("don_vi", "")
    matches = units.match_options(res["value"], unit, options) if res["ok"] else []
    approx = units.nearest_option(res["value"], unit, options) if res["ok"] and not matches else None
    rechecked = False
    if res["ok"] and options and not matches and not approx and p is not None:
        # kết quả lệch mọi phương án (thường do đổi đơn vị/nhân hệ số thừa): cho model tự rà lại một lần
        msgs2 = msgs + [{"role": "assistant", "content": content},
                        {"role": "user", "content": prompts.calc_recheck(res["value"], unit)}]
        r = reasoner.chat(msgs2, schema=CALC_SCHEMA, thinking=False, max_tokens=700, seed=seed, timeout=timeout)
        p2 = r["choices"][0]["parsed"]
        res2 = _run_code(p2)
        if res2["ok"]:
            unit2 = (p2 or {}).get("don_vi", "")
            m2 = units.match_options(res2["value"], unit2, options)
            a2 = units.nearest_option(res2["value"], unit2, options) if not m2 else None
            if m2 or a2:   # chỉ nhận bản sửa khi nó khớp được phương án
                p, res, unit, matches, approx, rechecked = p2, res2, unit2, m2, a2, True
    return {"rechecked": rechecked,"formula": (p or {}).get("cong_thuc", ""), "code": (p or {}).get("ma_python", ""), "unit": unit,
            "ok": res["ok"], "value": res["value"], "error": res["error"], "retries": attempts,
            "matches": matches, "answer": [matches[0][0]] if matches else [],
            "approx": [approx[0]] if approx else []}


# ---------------------------------------------------------------- câu đúng/sai có tính toán
_TRUE_WORDS = {"đúng", "true", "đ"}
_FALSE_WORDS = {"sai", "false", "s"}
# đại lượng được khẳng định thường đứng sau động từ cuối cùng: "... thì tốc độ bit LÀ 2 Mbit/s"
_CLAIM_VERB = units.CLAIM_VERB


_OTHER_OPT = re.compile(r"(?:các\s+)?phương\s+án\s+(?:khác|còn\s+lại)|các\s+phương\s+án\b", re.I)
_OPT_REF = re.compile(r"phương\s+án\s+([A-H])\b", re.I)


def trim_explain(text: str, answer: list[str]) -> str:
    """Bỏ các câu giải thích bàn về phương án KHÔNG được chọn (model nhỏ hay tự thêm lý do loại trừ bằng
    kiến thức ngoài sách). Chỉ đổi phần giải thích, không đổi đáp án. Giữ nguyên nếu bỏ hết."""
    text = re.split(r"<\|", text or "")[0].strip().rstrip("} ").strip()   # token rác khi model sinh quá đà
    sents = [x for x in re.split(r"(?<=[.!?])\s+", text) if x]
    keep = [x for x in sents
            if not _OTHER_OPT.search(x)
            and all(m.upper() in answer for m in _OPT_REF.findall(x))]
    return " ".join(keep) if keep else text


def tf_letters(options: dict[str, str]) -> tuple[str, str] | None:
    """(chữ cái của "Đúng", chữ cái của "Sai") nếu phương án là đúng/sai, ngược lại None."""
    t = f = None
    for k, v in options.items():
        w = unicodedata.normalize("NFC", v).strip().lower().rstrip(".")
        if w in _TRUE_WORDS:
            t = k
        elif w in _FALSE_WORDS:
            f = k
    return (t, f) if t and f and len(options) == 2 else None


def _has_value(seg: str) -> bool:
    return bool(units.quantities(seg) or units.bit_strings(seg))


def claim_start(stem: str) -> int:
    """Vị trí bắt đầu phần khẳng định: sau động từ khẳng định CUỐI mà phía sau còn giá trị (số / dãy bit).
    "… được 96 kênh vào số và 96 kênh ra số": "ra" ở đây không phải động từ khẳng định (sau nó không còn số)."""
    for m in reversed(list(_CLAIM_VERB.finditer(stem))):
        if _has_value(stem[m.end():]):
            return m.end()
    return 0


# giá trị dạng ký hiệu ("HD bằng k+1", "2n", "m(1-p)^n/n"): không phải một con số để mã so
_SYMBOLIC = re.compile(r"[A-Za-z]\s*[+\-*/×·^]\s*\d|\d\s*[+\-*/×·^]\s*[A-Za-z]|\b\d+[a-z]\b")
# động từ khẳng định mạnh: giá trị theo sau là một điều được khẳng định, không phải giả thiết
_ASSERT_VERB = re.compile(r"(?<![\wÀ-ỹ])(?:là|bằng|tương ứng|đạt|mất|chiếm)(?![\wÀ-ỹ])", re.I)


_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[A-ZÀ-Ỹ])|\n+")
_NEAR = 16   # số ký tự sau động từ mạnh mà giá trị phải xuất hiện ("là 1 µs", "là R = 101")


def compound_claim(stem: str) -> bool:
    """Phát biểu khẳng định hai giá trị ("Thời gian bit là 1 µs, tương ứng tốc độ 1 Mbit/s"; "phần dư là R = 101, nên
    dãy gửi đi là D = …"): một kết quả tính không kiểm được cả phát biểu. Giá trị sau "có/được/cần…" ở vế trước là
    giả thiết ("Mã có HD = 4 phát hiện được 4 bit lỗi"), không tính."""
    # chỉ xét câu cuối: giả thiết hay nằm ở câu trước ("I = 101101 được bảo toàn bằng CRC với G = 1011. Dãy gửi đi
    # là D = …"); khẳng định kép luôn là hai vế của cùng một câu
    starts = [0] + [m.end() for m in _SENTENCE_END.finditer(stem)]
    base = starts[-1]
    last = stem[base:]
    ms = list(_CLAIM_VERB.finditer(last))
    if len(ms) < 2:
        return False
    # vế trước chỉ là khẳng định khi giá trị đứng NGAY sau động từ mạnh ("là 1 µs"), không phải "bằng CRC với G = 1011"
    earlier = [m for m in ms[:-1] if _ASSERT_VERB.fullmatch(m.group())
               and _has_value(last[m.end():min(m.end() + _NEAR, ms[ms.index(m) + 1].start())])]
    final = [m for m in ms if _has_value(last[m.end():])]
    return bool(earlier) and bool(final) and final[-1].start() > earlier[0].start()


def claim_text(stem: str) -> str | None:
    """Phần phát biểu nêu giá trị được khẳng định (sau động từ khẳng định cuối cùng), nếu có số hoặc dãy bit."""
    seg = stem[claim_start(stem):]
    if compound_claim(stem) or _SYMBOLIC.search(units.mask_refs(seg)):
        return None
    if units.bit_strings(seg):
        return seg
    # khoảng giá trị ("0-125", "từ 0 đến 63") hay nhiều giá trị: một kết quả tính đơn lẻ không kiểm được cả phát biểu
    # cùng một giá trị nhắc lại ("96 kênh vào và 96 kênh ra") vẫn là một giá trị cần kiểm
    if _RANGE.search(seg) or len({(round(v, 12), d) for v, _, d in units.quantities(seg)}) > 1:
        return None
    return seg if units.quantities(seg) else None


_RANGE = re.compile(r"\d\s*[-–—]\s*\d|\btừ\s+\S*\d\S*\s+(?:đến|tới)\s+\S*\d", re.I)


def tf_question(stem: str) -> str | None:
    """Đổi phát biểu đúng/sai thành câu hỏi giá trị để model chỉ tính, không tự so sánh.

    "... nhồi bit là 01111101." → "... nhồi bit là dãy bit nào?"; "... tốc độ bit là 2 Mbit/s." → "... là bao nhiêu Mbit/s?"
    """
    start = claim_start(stem)
    seg = stem[start:]
    masked = units.mask_refs(seg)         # cùng độ dài với seg: vị trí tìm được dùng thẳng cho seg
    # giá trị được khẳng định là giá trị CUỐI ("biến dãy 0111110 thành 01111100", "(14 bit) chiếm 84 µs");
    # bỏ dạng "10^-3" không có phần số đứng đầu
    qs = [m for m in units.QTY.finditer(masked) if m.group(3) is not None]
    q = qs[-1] if qs else None
    bits = units.bit_strings(seg)
    if q and q.group(7):                  # số có đơn vị: thay riêng phần số
        new = seg[:q.start()] + "bao nhiêu " + seg[q.start(7):]
    else:
        b = bits[-1] if bits else None
        if b:
            new = seg[:b.start()] + "dãy bit nào" + seg[b.end():]
        elif q:
            new = seg[:q.start()] + "bao nhiêu" + seg[q.end():]
        else:
            return None
    return (stem[:start] + new).rstrip(" .") + "?"


def tf_verdict(value, unit: str, claim: str) -> bool | None:
    """Kết quả tính có khớp giá trị trong phát biểu không (sai số ≤ 2%, có đổi đơn vị). None nếu không so được."""
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None            # danh sách nhiều phần tử, dict…: không phải một giá trị để so
    if isinstance(value, str):
        v = value.replace(" ", "")
        if units.BITS.match(v):
            bits = units.bit_strings(claim, lenient=True)   # đang so một dãy bit: nhận cả "111" đứng một mình
            return (bits[-1].group().replace(" ", "") == v) if bits else None
        try:
            float(v.replace(",", "."))
        except ValueError:
            return None            # mã trả về chữ (vd 'A'): không dùng
    qs = units.quantities(claim)
    if not qs:
        return None
    ok = bool(units.match_options(value, unit, {"x": claim}))
    try:
        val = float(str(value).replace(",", ".")) if isinstance(value, str) else float(value)
    except ValueError:
        return ok
    if ok and val.is_integer() and all(float(raw).is_integer() for raw, _, _ in qs):
        # số đếm nguyên (byte, bit, trạm…): sai số 2% quá rộng (106 vs 104 lệch 1,9%) nên phải bằng nhau đúng
        v_si = units.to_si(val, unit)[0]
        ok = any(abs(a - b) <= 1e-9 * max(1.0, abs(a)) for raw, si, _ in qs for a in (raw, si) for b in (val, v_si))
    return ok


def tf_calc_vote(stem: str, samples: list[dict], letters: tuple[str, str]) -> tuple[list[str], float, int] | None:
    """Bỏ phiếu Đúng/Sai bằng mã từ kết quả của các mẫu. Trả về (đáp án, tỉ lệ đồng thuận trên mọi mẫu, số phiếu)."""
    claim = claim_text(stem)
    if claim is None:
        return None
    ok = [s for s in samples if s["ok"]]
    # mẫu gọi hàm có sẵn (bit_stuff, crc_*, parity*…) cho kết quả tất định; mẫu tự viết mã dãy bit hay sai,
    # nên khi đã có mẫu dùng hàm thì chỉ tính phiếu của các mẫu đó
    if any(_uses_tool(s["code"]) for s in ok):
        ok = [s for s in ok if _uses_tool(s["code"])]
    votes = [tf_verdict(s["value"], s["unit"], claim) for s in ok]
    votes = [v for v in votes if v is not None]
    if not votes:
        return None
    n_true = sum(votes)
    ans = letters[0] if n_true * 2 > len(votes) else letters[1]
    win = max(n_true, len(votes) - n_true)
    return [ans], win / len(samples), len(votes)


TOOL_WEIGHT = 1.5  # mẫu gọi hàm có sẵn (crc_*, parity*, bit_stuff…) đáng tin hơn mẫu tự tính tay


def _uses_tool(code: str) -> bool:
    return any(re.search(rf"\b{name}\s*\(", code) for name in tools.TOOL_FUNCS)


def _weighted_vote(samples: list[dict], key: str) -> tuple[list[str], float]:
    """Bỏ phiếu một đáp án có trọng số: mẫu gọi hàm có sẵn được TOOL_WEIGHT phiếu. Trả về (đáp án, tỉ lệ phiếu)."""
    score: dict[str, float] = {}
    for s in samples:
        if s[key]:
            score[s[key][0]] = score.get(s[key][0], 0.0) + (TOOL_WEIGHT if _uses_tool(s["code"]) else 1.0)
    if not score:
        return [], 0.0
    best = max(score, key=score.get)
    return [best], score[best] / sum(score.values())


# Đại lượng đề cho mà lời giải đúng gần như luôn dùng nguyên giá trị (tốc độ truyền, tần số, độ dài, vận tốc).
# Không kiểm số đếm/bit/byte/thời gian: lời giải đúng hay biến đổi chúng (8 bit dữ liệu → khung 11 bit, 1 ngày → 24·3600).
GIVEN_DIMS = {"bps", "hz", "m", "m/s"}


def given_quantities(stem: str) -> list[tuple[float, float]]:
    """[(giá trị gốc, giá trị SI)] của các đại lượng thuộc GIVEN_DIMS trong phần câu hỏi thật của đề."""
    out = []
    for raw, si, dim in units.quantities(parser.retrieval_stem(stem)):
        if dim in GIVEN_DIMS and (raw, si) not in out:
            out.append((raw, si))
    return out


def _code_numbers(code: str) -> list[float] | None:
    """Mọi hằng số trong mã (10e6, 10_000_000, 512…). Mã không phân tích được → None."""
    import ast
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return None
    return [float(n.value) for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)]


def uses_givens(code: str, givens: list[tuple[float, float]]) -> bool:
    """Mã có dùng mọi đại lượng đề cho (giá trị gốc hoặc giá trị SI) không. pi15: đề 10 Mbit/s, mã viết v = 1e6."""
    import math
    nums = _code_numbers(code)
    if nums is None:
        return True
    return all(any(math.isclose(x, raw, rel_tol=1e-6) or math.isclose(x, si, rel_tol=1e-6) for x in nums)
               for raw, si in givens)


def calc(stem: str, options: dict[str, str], retrieval: dict, *, thinking: bool = False, n: int = 1,
         max_tokens: int | None = None, seed: int | None = None, timeout: float | None = None) -> dict:
    """Nhánh tính toán: model viết mã → python_calc → so khớp số với phương án (sai số ≤ 2%) → bỏ phiếu.

    Không phương án nào khớp: nhờ nhánh tra cứu chọn (có gợi ý các giá trị đã tính), độ tin cậy hạ 0,5 lần.
    Trả về {answer, confidence, agreement, matched, samples, latency}.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.time()
    # câu đúng/sai: đưa model câu hỏi giá trị (không kèm giá trị cần kiểm và phương án Đúng/Sai) để nó chỉ tính
    tf = tf_letters(options)
    tf_q = tf_question(stem) if tf and claim_text(stem) else None
    msgs = [{"role": "system", "content": prompts.SYSTEM_CALC},
            {"role": "user", "content": prompts.calc_user(retrieval["context"], tf_q or stem, {} if tf_q else options)}]
    if max_tokens is None:
        max_tokens = 2500 if thinking else 700
    r = reasoner.chat(msgs, schema=CALC_SCHEMA, thinking=thinking, max_tokens=max_tokens, n=n, seed=seed,
                      timeout=timeout)
    with ThreadPoolExecutor(max(1, len(r["choices"]))) as ex:
        samples = list(ex.map(lambda ch: _calc_sample(msgs, ch, options, thinking, seed, timeout), r["choices"]))

    if tf_q:   # câu đúng/sai: mã tự so kết quả tính với giá trị trong phát biểu, không nhờ model so
        v = tf_calc_vote(stem, samples, tf)
        if v is not None:
            answer, conf, n_votes = v
            return {"answer": answer, "agreement": conf, "matched": True, "approx": False, "tf_compare": True,
                    "tf_claim": claim_text(stem), "tf_question": tf_q, "tf_votes": n_votes, "confidence": round(conf, 3),
                    "samples": samples, "latency": time.time() - t0}

    # Mẫu có mã bỏ sót/đổi số liệu đề cho (đề 10 Mbit/s, mã dùng 1e6) không được bỏ phiếu, nếu còn mẫu dùng đúng.
    pool, dropped = samples, 0
    givens = given_quantities(stem)
    if givens:
        for s in samples:
            s["uses_givens"] = uses_givens(s["code"], givens) if s["ok"] else None
        good = [s for s in samples if s["uses_givens"] and (s["answer"] or s["approx"])]
        if good and any(s["uses_givens"] is False and (s["answer"] or s["approx"]) for s in samples):
            pool = good
            dropped = sum(s["uses_givens"] is False for s in samples)

    answer, agree = _weighted_vote(pool, "answer")
    approx = False
    if not answer:   # không mẫu nào khớp trong 2%: thử khớp gần đúng (phương án ước lượng thô)
        answer, agree = _weighted_vote(pool, "approx")
        approx = bool(answer)
    matched = bool(answer)
    out = {"answer": answer, "agreement": agree, "matched": matched, "approx": approx, "samples": samples,
           "givens_dropped": dropped}
    if matched:
        # đồng thuận tính trên toàn bộ mẫu (mẫu không khớp, mẫu sai số liệu đề cho được coi là phiếu trắng)
        key = "approx" if approx else "answer"
        agree_all = sum(s[key] == answer for s in pool) / len(samples)
        out["confidence"] = round(agree_all * (0.8 if approx else 1.0), 3)
    else:
        vals = [f"{s['value']} {s['unit']}".strip() for s in samples if s["ok"]]
        hint = (f"\n\n(Ghi chú cho người giải: phép tính thử cho kết quả {', '.join(vals[:3])}, "
                "không khớp phương án nào trong sai số 2%; hãy đọc lại đề và chọn phương án hợp lý nhất.)") if vals else ""
        lk = lookup(stem + hint, options, retrieval, thinking=False, n=1, seed=seed, timeout=timeout)
        out.update(answer=lk["answer"], confidence=round(0.5 * lk["confidence"], 3), fallback=lk)
    out["latency"] = time.time() - t0
    return out


# ---------------------------------------------------------------- kiểm từng phương án bằng mã (nhánh judge)
_NON_COMPUTE_CALLS = {"int", "float", "round", "str", "abs", "print", "bool", "len"}


def computes(code: str) -> bool:
    """Mã có thực sự tính (phép toán, hàm có sẵn crc_*/parity/bit_stuff…) chứ không chỉ gán hằng số chép từ tài liệu."""
    import ast
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.AugAssign)):
            return True
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            if name not in _NON_COMPUTE_CALLS:
                return True
    return False


def same_value(a, ua: str, b, ub: str, tol: float = 0.02) -> bool:
    """Hai kết quả tính có phải cùng một giá trị không: dãy bit so nguyên văn; số so trong SI (cùng thứ nguyên) hoặc
    số thô, số nguyên phải bằng đúng, số thực lệch ≤ tol."""
    def norm(v):
        if isinstance(v, (list, tuple)) and len(v) == 1:
            v = v[0]
        if isinstance(v, bool) or v is None:
            return None
        if isinstance(v, str):
            t = v.replace(" ", "")
            if units.BITS.match(t):
                return t
            try:
                return float(t.replace(",", "."))
            except ValueError:
                return None
        return float(v) if isinstance(v, (int, float)) else None
    x, y = norm(a), norm(b)
    if x is None or y is None or isinstance(x, str) != isinstance(y, str):
        return False
    if isinstance(x, str):
        return x == y
    (sx, dx), (sy, dy) = units.to_si(x, ua), units.to_si(y, ub)
    pairs = [(sx, sy)] if dx and dy and dx == dy else [(x, y), (sx, sy)]
    for p, q in pairs:
        if float(p).is_integer() and float(q).is_integer():
            if p == q:
                return True
        elif abs(p - q) <= tol * max(abs(p), abs(q), 1e-300):
            return True
    return False


def option_candidates(stem: str, options: dict[str, str], p_opts: dict[str, float | None]) -> dict[str, dict]:
    """Phương án nào kiểm được bằng mã: router (đề + phương án) cho là cần tính VÀ phát biểu nêu đúng một giá trị
    (số + đơn vị hoặc dãy bit). Phương án lý thuyết, phương án chỉ nêu số liệu tra cứu ("tối đa 64 trạm"), phương án
    vừa lý thuyết vừa số (nhiều giá trị) đều để judge chấm. Trả về {chữ cái: {claim, question, p}}."""
    from agent import config
    out = {}
    for k, opt in options.items():
        p = p_opts.get(k)
        if p is None or p < config.OPT_CALC_MIN:
            continue
        claim = claim_text(opt)
        q = tf_question(opt) if claim else None
        if q:
            out[k] = {"claim": claim, "question": q, "p": round(p, 3)}
    return out


def check_option(stem: str, question: str, claim: str, retrieval: dict, *, n: int, seed=None, timeout=None) -> dict:
    """Kiểm một phương án: model viết mã tính giá trị được hỏi, mã tự so với giá trị trong phương án.

    verdict True/False chỉ khi ≥ OPT_CALC_TRUST số mẫu (tính trên mọi mẫu; mẫu hỏng hay chỉ gán hằng số là phiếu
    trắng) tính ra CÙNG MỘT GIÁ TRỊ; kết luận lấy theo giá trị đó. Đồng thuận phải ở giá trị, không ở kết luận: năm mẫu
    ra năm giá trị khác nhau đều "khác phát biểu" không phải là đồng thuận. Còn lại verdict None (để judge quyết)."""
    from agent import config
    problem = (f"{parser.drop_count(stem) or stem}\n\nKhông xét các phương án khác; chỉ tính đại lượng sau: {question}")
    msgs = [{"role": "system", "content": prompts.SYSTEM_CALC},
            {"role": "user", "content": prompts.calc_user(retrieval["context"], problem, {})}]
    r = reasoner.chat(msgs, schema=CALC_SCHEMA, thinking=False, max_tokens=700, n=n, seed=seed, timeout=timeout)
    samples = [_calc_sample(msgs, ch, {}, False, seed, timeout) for ch in r["choices"]]
    usable = [s for s in samples if s["ok"] and computes(s["code"])]
    groups: list[list[dict]] = []
    for s in usable:
        for g in groups:
            if same_value(g[0]["value"], g[0]["unit"], s["value"], s["unit"]):
                g.append(s)
                break
        else:
            groups.append([s])
    top = max(groups, key=len) if groups else []
    verdict = None
    if top and len(top) >= config.OPT_CALC_TRUST * len(samples):
        verdict = tf_verdict(top[0]["value"], top[0]["unit"], claim)
    votes = [tf_verdict(s["value"], s["unit"], claim) for s in usable]
    return {"verdict": verdict, "votes": votes, "question": question, "claim": claim,
            "samples": [{k: s[k] for k in ("formula", "code", "value", "unit", "error")} for s in samples]}


def option_checks(stem: str, options: dict[str, str], retrieval: dict, *, seed=None, timeout=None,
                  p_opts: dict[str, float | None] | None = None) -> dict:
    """Kiểm song song mọi phương án có phép tính. Trả về {chữ cái: kết quả check_option} (rỗng nếu không có)."""
    from concurrent.futures import ThreadPoolExecutor
    from agent import config, router
    if p_opts is None:
        p_opts = router.p_calc_options(stem, options)
    cands = option_candidates(stem, options, p_opts)
    if not cands:
        return {}
    with ThreadPoolExecutor(len(cands)) as ex:
        futs = {k: ex.submit(check_option, stem, c["question"], c["claim"], retrieval, n=config.OPT_CALC_N,
                             seed=seed, timeout=timeout) for k, c in cands.items()}
        out = {}
        for k, f in futs.items():
            try:
                out[k] = dict(f.result(), p=cands[k]["p"])
            except Exception as e:  # noqa: BLE001 – một phương án lỗi không làm hỏng các phương án khác
                out[k] = {"verdict": None, "error": repr(e), "p": cands[k]["p"]}
    return out


def apply_option_checks(res: dict, checks: dict, options: dict[str, str], stem: str, count: int | None = None) -> dict:
    """Ghép kết quả kiểm bằng mã vào kết quả judge: phương án có verdict thì phiếu = 1/0 theo mã (đảo nếu đề hỏi
    phát biểu sai), phương án khác giữ phiếu judge; rồi chọn lại đáp án theo đúng quy tắc của judge."""
    used = {k: c["verdict"] for k, c in (checks or {}).items() if c.get("verdict") is not None}
    if not res or not used or not res.get("judgements"):
        return res
    letters = list(options)
    neg = bool(res.get("asks_false"))
    share = dict(res["judgements"])
    for k, v in used.items():
        share[k] = 1.0 if (v ^ neg) else 0.0
    want = count or parser.multi_count(stem)
    if want and 1 <= want <= len(letters):
        top = sorted(letters, key=lambda k: -share[k])[:want]
        answer = [k for k in letters if k in top]
    else:
        answer = [k for k in letters if share[k] >= 0.5]
        mn = parser.multi_min(stem) or 0
        if len(answer) < mn <= len(letters):
            top = sorted(letters, key=lambda k: (k not in answer, -share[k]))[:mn]
            answer = [k for k in letters if k in top]
        if not answer:
            answer = [max(letters, key=lambda k: share[k])]
    decisive = sum(max(v, 1 - v) for v in share.values()) / len(letters)
    return dict(res, answer=answer, judgements=share, confidence=round(decisive, 3), judge_answer=res["answer"],
                option_checks=checks, option_overrides=used)


# ================================================================ bước 10: chấm từng phương án (nhiều đáp án)


def judge_schema(letters: list[str]) -> dict:
    item = {"type": "object",
            "properties": {"bang_chung": {"type": "string", "maxLength": 250}, "dung": {"type": "boolean"}},
            "required": ["bang_chung", "dung"], "additionalProperties": False}
    props = {"de_hoi": {"type": "string", "enum": ["phat_bieu_dung", "phat_bieu_sai"]}, **{k: item for k in letters}}
    return {"type": "object", "properties": props, "required": ["de_hoi", *letters], "additionalProperties": False}


def judge(stem: str, options: dict[str, str], retrieval: dict, *, thinking: bool = False, n: int = 1,
          max_tokens: int | None = None, seed: int | None = None, timeout: float | None = None,
          count: int | None = None) -> dict:
    """Nhánh nhiều đáp án: chấm đúng/sai từng phương án, bỏ phiếu theo từng phương án.
    Trả về {answer, confidence, agreement, judgements, samples, latency}."""
    letters = list(options)
    want = count or parser.multi_count(stem)
    # Đề hỏi phương án SAI: mô hình chỉ thấy đề đã viết lại thành trung tính ("… nào đúng?") và chấm đúng/sai từng
    # phương án; mã đảo sau. Số đáp án cần chọn ("Chọn 2 phương án") là số phương án SAI nên không đưa cho mô hình.
    shown = parser.positive_stem(stem)
    if shown is not None:
        shown = parser.drop_count(shown)
    msgs = [{"role": "system", "content": prompts.SYSTEM_JUDGE},
            {"role": "user", "content": prompts.judge_user(retrieval["context"], shown or stem, options,
                                                           None if shown else want)}]
    if max_tokens is None:
        max_tokens = 2500 if thinking else 900
    r = reasoner.chat(msgs, schema=judge_schema(letters), thinking=thinking, max_tokens=max_tokens, n=n, seed=seed,
                      timeout=timeout)
    # Ý đề (chọn phát biểu đúng hay sai) do mô hình đọc hiểu, bỏ phiếu đa số giữa các mẫu; từ khóa chỉ là dự phòng.
    # Mô hình chỉ chấm đúng/sai của từng phát biểu; việc đảo khi đề hỏi phát biểu sai do mã làm.
    parsed = [ch["parsed"] or {} for ch in r["choices"]]
    intents = [p.get("de_hoi") for p in parsed if p.get("de_hoi") in ("phat_bieu_dung", "phat_bieu_sai")]
    n_neg = sum(x == "phat_bieu_sai" for x in intents)
    # Cụm phủ định tường minh ở vị trí câu hỏi ("ngoại trừ", "… nào là sai?", SAI/KHÔNG in hoa) có độ chính xác cao
    # (30/30 trên các bộ có nhãn, không báo nhầm) nên luôn thắng; mô hình 4B hay đọc ngược kiểu "đều chính xác,
    # ngoại trừ". Không có cụm đó thì theo đa số mô hình (bắt được cách hỏi phủ định mà từ khóa bỏ sót).
    # Đề đã viết lại thành trung tính thì mô hình (đúng ra) trả "phat_bieu_dung": ý đề lấy theo đề gốc.
    neg = shown is not None or parser.is_negated(stem) or (n_neg * 2 > len(intents) if intents else False)
    samples = []
    for ch, p in zip(r["choices"], parsed):
        js = {k: bool((p.get(k) or {}).get("dung")) ^ neg for k in letters} if p else {}   # neg: chọn phương án SAI
        samples.append({"judgements": js, "answer": [k for k in letters if js.get(k)],
                        "rescued": ch.get("rescued", False)})
    answer, agree = vote([s["answer"] for s in samples], letters, multi=True)
    valid = [s for s in samples if s["judgements"]]
    # tỉ lệ phiếu "đúng" của từng phương án; độ tin cậy = trung bình độ dứt khoát của các phương án
    share = {k: (sum(s["judgements"][k] for s in valid) / len(valid) if valid else 0.0) for k in letters}
    if valid and want and 1 <= want <= len(letters) and len(answer) != want:
        # đề ghi rõ số đáp án cần chọn: lấy đúng chừng ấy phương án có tỉ lệ phiếu cao nhất
        top = sorted(letters, key=lambda k: -share[k])[:want]
        answer = [k for k in letters if k in top]
        agree = sum(tuple(s["answer"]) == tuple(answer) for s in valid) / len(valid)
    elif valid and not want and len(answer) < (mn := parser.multi_min(stem) or 0) <= len(letters):
        # chú thích khẳng định có nhiều đáp án đúng mà phiếu đa số chỉ ra ít hơn: bổ sung phương án nhiều phiếu nhất
        top = sorted(letters, key=lambda k: (k not in answer, -share[k]))[:mn]
        answer = [k for k in letters if k in top]
        agree = sum(tuple(s["answer"]) == tuple(answer) for s in valid) / len(valid)
    decisive = sum(max(v, 1 - v) for v in share.values()) / len(letters) if valid else 0.0
    return {"answer": answer, "agreement": agree, "judgements": share, "asks_false": neg,
            "intent_votes": f"{n_neg}/{len(intents)} sai",
            "confidence": round(decisive if answer else 0.0, 3), "samples": samples,
            "latency": r["latency"], "tokens": r["usage"].get("completion_tokens", 0)}
