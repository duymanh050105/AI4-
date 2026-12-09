"""Xuất dữ liệu để chấm kiểu RAGAS (giám khảo ngoài): câu hỏi, ngữ cảnh theo thứ tự xếp hạng, đáp án, lời giải thích.

  .venv/bin/python eval/dump_for_judge.py eval/dev_seed.jsonl eval/dev_tf_calc.jsonl ... --out judge_dump.jsonl

Mỗi dòng: {id, set, question, options, gold, pred, correct, branch, confidence,
           ranked: [{id, breadcrumb, page, snippet}] (top-K sau rerank, đúng thứ tự),
           formulas, gold_chunks, gold_rank, response: {...}}
Chỉ số tính sẵn không cần giám khảo: id_context_recall (chunk vàng có trong ngữ cảnh), gold_rank (vị trí trong top-K).
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import aggregator, data, pipeline  # noqa: E402


def snippet(c: dict, n: int = 70) -> str:
    words = c["text"].replace("\n", " ").split()
    return " ".join(words[:n])


def response_of(res: dict, options: dict | None = None) -> dict:
    """Lời giải thích của mẫu thắng (nhánh tra cứu/chấm từng phương án) hoặc công thức + mã (nhánh tính toán)."""
    main = res.get("main") or res.get("fallback") or {}
    samples = main.get("samples") or []
    ans = res["answer"]
    if res.get("branch") == "calc" and samples:
        if main.get("tf_compare"):   # câu đúng/sai: mẫu thắng = mẫu (ưu tiên dùng hàm có sẵn) có phán quyết = đáp án
            from agent import branches
            claim, tf = main.get("tf_claim"), branches.tf_letters(options or {})
            def verdict_ok(s):
                v = branches.tf_verdict(s.get("value"), s.get("unit", ""), claim) if s.get("ok") and claim else None
                return v is not None and tf is not None and (tf[0] if v else tf[1]) in ans
            win = ([s for s in samples if verdict_ok(s) and branches._uses_tool(s.get("code", ""))]
                   or [s for s in samples if verdict_ok(s)] or samples)
        else:
            win = ([s for s in samples if s.get("answer") == ans] or [s for s in samples if s.get("approx") == ans]
                   or samples)
        s = win[0]
        out = {"kind": "calc", "formula": s.get("formula", ""), "code": s.get("code", ""),
               "value": repr(s.get("value")), "unit": s.get("unit", "")}
        if main.get("tf_compare"):
            out["tf_question"] = main.get("tf_question")
        if main.get("fallback"):
            fs = (main["fallback"].get("samples") or [{}])[0]
            out["fallback_explain"] = fs.get("explain", "")
        return out
    if samples:
        win = [s for s in samples if s.get("answer") == ans] or samples
        s = win[0]
        return {"kind": res.get("branch"), "explain": s.get("explain", ""), "evidence": s.get("evidence", ""),
                "evidence_chunk": s.get("chunk"),
                **({"per_option": s.get("per_option")} if s.get("per_option") else {})}
    return {"kind": "none"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cs = data.load_chunks()
    pipeline.warmup()
    with open(args.out, "w", encoding="utf-8") as fo:
        for f in args.files:
            for line in Path(f).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                q = json.loads(line)
                t0 = time.time()
                item = pipeline.normalize_item({"id": q["id"], "question": q["question"], "options": q["options"]})
                ret = pipeline.get_retriever().retrieve(item["stem"], item["options"], item["is_calc"])
                res = aggregator.solve(item["stem"], item["options"], ret, qtype=item["type"],
                                       is_calc=item["is_calc"], t_start=t0)
                gold = sorted(q["answer"])
                gc = q.get("gold_chunks", [])
                ranked = ret["chunks"]
                row = {
                    "id": q["id"], "set": Path(f).stem, "question": q["question"], "options": q["options"],
                    "gold": gold, "pred": res["answer"], "correct": res["answer"] == gold,
                    "branch": res.get("branch"), "confidence": res.get("confidence"),
                    "ranked": [{"id": c, "breadcrumb": cs[c]["breadcrumb"], "page": cs[c]["page_print"],
                                "snippet": snippet(cs[c])} for c in ranked],
                    "context_ids": ret["context_ids"], "formulas": ret.get("formulas", []),
                    "gold_chunks": gc,
                    "id_context_recall": (bool(set(gc) & set(ret["context_ids"])) if gc else None),
                    "gold_rank": next((i + 1 for i, c in enumerate(ranked) if c in gc), None) if gc else None,
                    "response": response_of(res, item["options"]),
                }
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(q["id"], "✓" if row["correct"] else "✗", row["branch"], "rank", row["gold_rank"], flush=True)


if __name__ == "__main__":
    main()
