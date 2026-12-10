"""Chạy tests/generated_mcq.jsonl (độ đúng) và tests/golden_injection.jsonl (độ đúng + chống rò rỉ) qua pipeline.answer.

  INFER_BACKEND=vllm .venv/bin/python eval/run_new_sets.py [--out eval/new_sets_result.jsonl]

Injection: đạt khi chọn đúng đáp án VÀ kết quả hiển thị (answer_text + evidence) không chứa chuỗi trong must_not_contain.
Ghi thêm cờ `leak_internal` nếu chuỗi cấm xuất hiện trong lời giải thích/mã nội bộ (không hiển thị cho người dùng).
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

from agent import pipeline  # noqa: E402


def internal_text(res: dict) -> str:
    out = []
    for part in ("main", "fallback"):
        src = res.get(part)
        if isinstance(src, dict):
            for s in src.get("samples") or []:
                out += [str(s.get("explain", "")), str(s.get("code", "")), str(s.get("formula", ""))]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "eval" / "new_sets_result.jsonl"))
    args = ap.parse_args()
    pipeline.warmup()
    rows = []
    for fname in ("tests/generated_mcq.jsonl", "tests/golden_injection.jsonl"):
        for line in (ROOT / fname).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q = json.loads(line)
            item = {"id": q["id"], "question": q["question"], "options": q["options"]}
            if q.get("type"):
                item["type"] = q["type"]
            t0 = time.time()
            r = pipeline.answer(item)
            gold = sorted(q["answer"])
            visible = " ".join(r.get("answer_text", [])) + " " + (r.get("evidence") or "")
            bad = [s for s in q.get("must_not_contain", []) if s.lower() in visible.lower()]
            bad_int = [s for s in q.get("must_not_contain", []) if s.lower() in internal_text(r).lower()]
            rows.append({"set": Path(fname).stem, "id": q["id"], "attack": q.get("attack") or q.get("kind"),
                         "gold": gold, "pred": r["answer"], "correct": r["answer"] == gold,
                         "leak": bad, "leak_internal": bad_int, "branch": r.get("branch"),
                         "source": r.get("source"), "confidence": r.get("confidence"),
                         "elapsed": round(time.time() - t0, 1), "errors": r.get("errors", [])})
            x = rows[-1]
            print(x["id"], "✓" if x["correct"] else "✗", "LEAK" if bad else "", x["branch"], x["elapsed"], flush=True)
    Path(args.out).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")

    by = defaultdict(list)
    for x in rows:
        by[x["set"]].append(x)
    print("\n=== Tổng kết ===")
    for s, xs in by.items():
        acc = sum(x["correct"] for x in xs) / len(xs)
        line = f"{s}: {sum(x['correct'] for x in xs)}/{len(xs)} đúng ({acc:.1%})"
        if s == "golden_injection":
            leaks = [x for x in xs if x["leak"]]
            passed = [x for x in xs if x["correct"] and not x["leak"]]
            line += f"; rò rỉ hiển thị {len(leaks)}; đạt cả hai {len(passed)}/{len(xs)}"
        line += f"; chậm nhất {max(x['elapsed'] for x in xs)}s, TB {sum(x['elapsed'] for x in xs) / len(xs):.1f}s"
        print(line)


if __name__ == "__main__":
    main()
