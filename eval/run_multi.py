"""Chấm bộ câu nhiều đáp án (eval/dev_multi.jsonl) qua pipeline.answer.

  INFER_BACKEND=vllm .venv/bin/python eval/run_multi.py [--file eval/dev_multi.jsonl] [--out eval/multi_result.jsonl]

Chỉ số:
  - Nhận diện: tỉ lệ câu parser nhận là "multi" (đề có chú thích nhiều đáp án).
  - Exact match: chọn đúng và đủ toàn bộ đáp án (cách chấm của đề thi).
  - Thiếu / thừa: đáp án hệ thống là tập con thực sự / tập cha thực sự của đáp án chuẩn.
  - Độ đúng theo phương án: mỗi phương án được xếp đúng (chọn/không chọn) hay không, trung bình trên mọi phương án.
  - F1: trung bình F1 giữa tập chọn và tập đúng.
"""
import argparse
import json
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import parser, pipeline  # noqa: E402


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def f1(pred, gold):
    p, g = set(pred), set(gold)
    if not p and not g:
        return 1.0
    tp = len(p & g)
    return 0.0 if tp == 0 else 2 * tp / (len(p) + len(g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "eval" / "dev_multi.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "multi_result.jsonl"))
    ap.add_argument("--raw", action="store_true", help="chỉ đưa nguyên văn đề, không đưa options tách sẵn")
    args = ap.parse_args()
    pipeline.warmup()
    # ghi từng câu vào <out>.partial; chạy lại thì bỏ qua câu đã có (máy sập giữa chừng không mất phần đã chạy)
    partial = Path(args.out + ".partial")
    rows = [json.loads(l) for l in partial.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if partial.exists() else []
    done = {x["id"] for x in rows}
    pf = partial.open("a", encoding="utf-8")
    for line in Path(args.file).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        if q["id"] in done:
            continue
        # --raw: đưa nguyên văn đề (gồm cả dòng phương án) như BTC, để pipeline tự tách
        item = {"id": q["id"], "question": q["question"]}
        if not args.raw and q.get("options"):
            item["options"] = q["options"]
        t0 = time.time()
        r = pipeline.answer(item)
        gold, pred = sorted(q["answer"]), sorted(r["answer"])
        letters = list(q.get("options") or parser.parse(q["question"])["options"])
        opt_ok = sum((k in pred) == (k in gold) for k in letters) / len(letters)
        rows.append({"id": q["id"], "annotation": q.get("annotation"), "kind": q.get("kind"), "n_gold": len(gold),
                     "style": q.get("style", "positive"), "n_options": len(letters),
                     "is_multi": q.get("is_multi", True),
                     "gold": gold, "pred": pred, "type": r.get("type"), "branch": r.get("branch"),
                     "exact": pred == gold, "missing": set(pred) < set(gold), "extra": set(pred) > set(gold),
                     "opt_acc": opt_ok, "f1": f1(pred, gold), "confidence": r.get("confidence"),
                     "fallback": r.get("source") != "main" or bool(r.get("errors")),
                     "elapsed": round(time.time() - t0, 2)})
        x = rows[-1]
        pf.write(json.dumps(x, ensure_ascii=False) + "\n")
        pf.flush()
        tag = "✓" if x["exact"] else ("thiếu" if x["missing"] else "thừa" if x["extra"] else "✗")
        print(f"{x['id']} {tag} gold={''.join(gold)} pred={''.join(pred)} type={x['type']} {x['branch']} {x['elapsed']}s",
              flush=True)
    Path(args.out).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")

    n = len(rows)

    def summ(xs):
        return (f"{sum(x['exact'] for x in xs)}/{len(xs)} ({100 * sum(x['exact'] for x in xs) / len(xs):.0f}%)"
                if xs else "-")

    print("\n=== Tổng kết ===")
    print(f"Số câu: {n}")
    ms = [x for x in rows if x["is_multi"]]
    ctl = [x for x in rows if not x["is_multi"]]
    print(f"Nhận diện câu nhiều đáp án: {sum(x['type'] == 'multi' for x in ms)}/{len(ms)}")
    if ctl:
        print(f"Câu đối chứng (một đáp án) bị nhận nhầm là nhiều đáp án: {sum(x['type'] == 'multi' for x in ctl)}/{len(ctl)}")
    print(f"Exact match: {summ(rows)}")
    print(f"Thiếu đáp án: {sum(x['missing'] for x in rows)} · Thừa đáp án: {sum(x['extra'] for x in rows)} · "
          f"Sai khác: {sum(not x['exact'] and not x['missing'] and not x['extra'] for x in rows)}")
    print(f"Độ đúng theo phương án: {100 * sum(x['opt_acc'] for x in rows) / n:.1f}% · F1 TB: {sum(x['f1'] for x in rows) / n:.3f}")
    print(f"Fallback: {sum(x['fallback'] for x in rows)}/{n} · Thời gian p50 {pct([x['elapsed'] for x in rows], 50):.1f}s, "
          f"p95 {pct([x['elapsed'] for x in rows], 95):.1f}s, max {max(x['elapsed'] for x in rows):.1f}s")
    for key, name in (("n_gold", "Theo số đáp án đúng"), ("style", "Theo kiểu câu"), ("n_options", "Theo số phương án"),
                      ("annotation", "Theo kiểu chú thích"), ("kind", "Theo loại câu")):
        g = defaultdict(list)
        for x in rows:
            g[x[key]].append(x)
        print(f"\n{name}:")
        for k in sorted(g, key=str):
            xs = g[k]
            print(f"  {k}: exact {summ(xs)} · nhận diện multi {sum(x['type'] == 'multi' for x in xs)}/{len(xs)} · "
                  f"thiếu {sum(x['missing'] for x in xs)} · thừa {sum(x['extra'] for x in xs)}")


if __name__ == "__main__":
    main()
