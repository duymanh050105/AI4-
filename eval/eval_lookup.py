"""Bước 8: đánh giá nhánh tra cứu trên bộ câu hỏi có đáp án.

  .venv/bin/python eval/eval_lookup.py                      # dev_seed.jsonl, so sánh thinking tắt/bật
  .venv/bin/python eval/eval_lookup.py --dev eval/dev.jsonl --modes think --n 5

Mỗi dòng của file dev: {"id", "question", "options": {"A": ...}, "answer": ["B"], "gold_chunks"?, "type"?, "errata"?}
"""
import argparse
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import branches, reasoner  # noqa: E402
from agent.retrieval import Retriever  # noqa: E402

MODES = {"nothink": dict(thinking=False), "think": dict(thinking=True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default=str(ROOT / "eval" / "dev_seed.jsonl"))
    ap.add_argument("--modes", nargs="+", default=["nothink", "think"], choices=list(MODES))
    ap.add_argument("--n", type=int, default=1, help="số mẫu mỗi câu (self-consistency)")
    ap.add_argument("--out", default=None, help="ghi chi tiết từng câu ra file jsonl")
    args = ap.parse_args()
    if not reasoner.server_ready():
        sys.exit("vLLM chưa chạy: bật serve/start_vllm.sh trước")

    qs = [json.loads(line) for line in Path(args.dev).read_text(encoding="utf-8").splitlines() if line.strip()]
    qs = [q for q in qs if q.get("kind", "lookup") == "lookup"]
    ret = Retriever()
    t0 = time.time()
    rets = {q["id"]: ret.retrieve(q["question"], q["options"], False) for q in qs}
    t_ret = (time.time() - t0) / len(qs)
    hit = sum(bool(set(q.get("gold_chunks", [])) & set(rets[q["id"]]["context_ids"])) for q in qs if q.get("gold_chunks"))
    n_gold = sum(1 for q in qs if q.get("gold_chunks"))
    print(f"Bộ: {Path(args.dev).name}, {len(qs)} câu. Ngữ cảnh chứa chunk đúng: {hit}/{n_gold}. "
          f"Truy xuất TB {t_ret:.2f} s/câu\n")

    detail = []
    summary = []
    for mode in args.modes:
        rows = []
        for q in qs:
            multi = q.get("type") == "multi"
            r = branches.lookup(q["question"], q["options"], rets[q["id"]], multi=multi, n=args.n, seed=0,
                                **MODES[mode])
            ok = r["answer"] == sorted(q["answer"])
            rows.append({"id": q["id"], "mode": mode, "ok": ok, "pred": r["answer"], "gold": q["answer"],
                         "conf": r["confidence"], "grounded": r["grounded"], "latency": r["latency"],
                         "errata": bool(q.get("errata")), "evidence": r["samples"][0]["evidence"][:160],
                         "chunk": r["samples"][0]["chunk"], "rescued": any(s["rescued"] for s in r["samples"])})
        detail += rows
        lat = [x["latency"] for x in rows]
        acc = sum(x["ok"] for x in rows) / len(rows)
        summary.append((mode, acc, sum(x["grounded"] for x in rows) / len(rows), statistics.mean(lat), max(lat),
                        sum(x["rescued"] for x in rows)))
        wrong = [x for x in rows if not x["ok"]]
        print(f"[{mode}] sai {len(wrong)}/{len(rows)}:")
        for x in wrong:
            print(f"   {x['id']} đoán {x['pred']} đúng {x['gold']} conf {x['conf']} [{x['chunk']}] «{x['evidence']}»")
        errata = [x for x in rows if x["errata"]]
        if errata:
            print("   câu lỗi in: " + ", ".join(f"{x['id']} {'đúng' if x['ok'] else 'SAI'}" for x in errata))
        print()

    print(f"{'chế độ':10} {'đúng':>6} {'bằng chứng khớp':>16} {'LLM TB':>8} {'LLM max':>8} {'mẫu được cứu':>13}")
    for mode, acc, gr, mlat, xlat, resc in summary:
        print(f"{mode:10} {acc:6.0%} {gr:16.0%} {mlat:7.1f}s {xlat:7.1f}s {resc:13}")
    # độ tin cậy có tách được câu đúng và sai không
    for mode in args.modes:
        rs = [x for x in detail if x["mode"] == mode]
        okc = [x["conf"] for x in rs if x["ok"]]
        bad = [x["conf"] for x in rs if not x["ok"]]
        if okc and bad:
            print(f"[{mode}] độ tin cậy TB: câu đúng {statistics.mean(okc):.2f}, câu sai {statistics.mean(bad):.2f}")
    if args.out:
        Path(args.out).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in detail), encoding="utf-8")


if __name__ == "__main__":
    main()
