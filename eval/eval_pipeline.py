"""Bước 11: đánh giá toàn pipeline (parser → retrieval → nhánh → aggregator) và phân tích lỗi.

  .venv/bin/python eval/eval_pipeline.py [--dev eval/dev.jsonl] [--out chi_tiet.jsonl]

Dòng dev: {"id", "question", "options", "answer": [...], "kind"?: lookup|calc, "type"?, "gold_chunks"?}
Mặc định KHÔNG đưa "type" cho pipeline (để đo cả parser); thêm --give-type để đưa.
"""
import argparse
import json
import statistics
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import pipeline, reasoner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default=str(ROOT / "eval" / "dev_seed.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--give-type", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if not reasoner.server_ready():
        sys.exit("vLLM chưa chạy: bật serve/start_vllm.sh trước")

    qs = [json.loads(line) for line in Path(args.dev).read_text(encoding="utf-8").splitlines() if line.strip()]
    qs = qs[: args.limit] if args.limit else qs
    pipeline.warmup()
    rows = []
    for q in qs:
        item = {"id": q["id"], "question": q["question"], "options": q["options"]}
        if args.give_type and q.get("type"):
            item["type"] = q["type"]
        r = pipeline.answer(item)
        gold = sorted(q["answer"])
        kind = q.get("kind", "lookup")
        exp_branch = "calc" if kind == "calc" else ("judge" if q.get("type") == "multi" else "lookup")
        rows.append({**r, "gold": gold, "ok": r["answer"] == gold, "kind": kind, "expected_branch": exp_branch,
                     "ctx_hit": bool(set(q.get("gold_chunks", [])) & set(r.get("context_ids", [])))
                     if q.get("gold_chunks") else None, "errata": bool(q.get("errata"))})
        print(f"{q['id']:>4} {'✓' if rows[-1]['ok'] else '✗'} đoán {r['answer']} đúng {gold} "
              f"conf {r['confidence']:.2f} {r['source']}/{r['branch']} {r['elapsed']:.1f}s", flush=True)

    n = len(rows)
    print(f"\n=== {Path(args.dev).name}: {n} câu")
    print(f"Đúng: {sum(r['ok'] for r in rows)}/{n} = {sum(r['ok'] for r in rows) / n:.0%}")
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r["ok"])
    for k, v in by.items():
        print(f"  {k:8} {sum(v)}/{len(v)} = {sum(v) / len(v):.0%}")
    el = [r["elapsed"] for r in rows]
    print(f"Thời gian: TB {statistics.mean(el):.1f}s, chậm nhất {max(el):.1f}s, "
          f"số câu > 70 s: {sum(x > 70 for x in el)}")
    print(f"Nguồn đáp án: {dict(Counter(r['source'] for r in rows))}")
    hits = [r["ctx_hit"] for r in rows if r["ctx_hit"] is not None]
    print(f"Ngữ cảnh chứa chunk đúng: {sum(hits)}/{len(hits)}")

    # phân tích lỗi
    misroute = [r for r in rows if r["branch"] != r["expected_branch"]]
    print(f"\nPhân nhầm nhánh: {len(misroute)}")
    for r in misroute:
        print(f"  {r['id']}: vào {r['branch']}, đúng ra {r['expected_branch']} ({'vẫn đúng' if r['ok'] else 'sai'})")
    wrong = [r for r in rows if not r["ok"]]
    print(f"Câu sai: {len(wrong)}")
    for r in wrong:
        cause = ("không truy xuất được chunk đúng" if r["ctx_hit"] is False else
                 "phân nhầm nhánh" if r["branch"] != r["expected_branch"] else
                 "dùng đáp án dự phòng/heuristic" if r["source"] != "main" else "model chọn sai")
        print(f"  {r['id']}: đoán {r['answer']} đúng {r['gold']} conf {r['confidence']:.2f} → {cause}")
    ok_c = [r["confidence"] for r in rows if r["ok"]]
    bad_c = [r["confidence"] for r in rows if not r["ok"]]
    if ok_c and bad_c:
        print(f"Độ tin cậy TB: câu đúng {statistics.mean(ok_c):.2f}, câu sai {statistics.mean(bad_c):.2f}")
    if args.out:
        Path(args.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
