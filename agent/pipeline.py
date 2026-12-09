"""Bước 11: pipeline đầy đủ cho một câu hỏi.

    câu hỏi → parser → retrieval → chọn nhánh → aggregator (watchdog) → đáp án

Đầu vào linh hoạt vì chưa biết định dạng của BTC:
- {"id", "question", "options": {"A": "...", ...}}      phương án dạng dict
- {"id", "question", "options": ["...", "..."]}         phương án dạng list → gán A, B, C...
- {"id", "question"} hoặc chuỗi thô                       phương án nằm trong đề → parser tách
- có thể kèm "type": "single" | "multi" | "tf" để ghi đè nhận dạng của parser.
"""
from __future__ import annotations

import time
from functools import lru_cache

from agent import aggregator, parser
from agent.retrieval import get_retriever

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
        p = parser.parse(raw)          # để lấy type/is_calc; đề đã tách sẵn phương án
        stem, options = (p["stem"] if not p["options"] else raw), {k.upper(): v for k, v in opts.items()}
        qtype = parser.classify_type(stem, options)
        is_calc = parser.is_calc(stem, options)
    else:
        p = parser.parse(raw)
        stem, options, qtype, is_calc = p["stem"], p["options"], p["type"], p["is_calc"]
    if q.get("type") in ("single", "multi", "tf"):
        qtype = q["type"]
    if qtype == "tf" and len(options) < 2:
        options = dict(TF_OPTIONS)
    return {"id": q.get("id"), "stem": stem, "options": options, "type": qtype, "is_calc": is_calc}


@lru_cache(maxsize=1)
def warmup() -> None:
    """Nạp embedding + reranker trước để câu đầu tiên không chịu thời gian nạp model."""
    get_retriever().retrieve("khởi động", {"A": "a", "B": "b"})


def answer(item, *, main_cfg: dict | None = None) -> dict:
    t0 = time.time()
    q = normalize_item(item)
    out = {"id": q["id"], "type": q["type"], "is_calc": q["is_calc"]}
    if len(q["options"]) < 2:
        return {**out, "answer": [], "answer_text": [], "confidence": 0.0, "source": "no_options",
                "branch": None, "elapsed": time.time() - t0, "error": "không tách được phương án"}
    try:
        ret = get_retriever().retrieve(q["stem"], q["options"], q["is_calc"])
    except Exception as e:  # noqa: BLE001 – không để một câu làm hỏng cả lượt chạy
        ret = {"context": "", "context_ids": [], "error": repr(e)}
    t_ret = time.time() - t0
    try:
        r = aggregator.solve(q["stem"], q["options"], ret, qtype=q["type"], is_calc=q["is_calc"], t_start=t0,
                             main_cfg=main_cfg)
    except Exception as e:  # noqa: BLE001
        r = {"answer": aggregator.heuristic(q["options"], ret.get("context", "")), "confidence": 0.0,
             "source": "heuristic", "branch": None, "errors": [repr(e)]}
    return {**out, "answer": r["answer"], "answer_text": [q["options"][k] for k in r["answer"]],
            "confidence": r["confidence"], "source": r["source"], "branch": r["branch"],
            "context_ids": ret.get("context_ids", []), "t_retrieval": round(t_ret, 2),
            "elapsed": round(time.time() - t0, 2), "errors": r.get("errors", [])}
