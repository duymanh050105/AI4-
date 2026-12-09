"""Tổng hợp điểm kiểu RAGAS từ dump.jsonl (dữ liệu hệ thống) và scores_*.jsonl (điểm giám khảo).

  .venv/bin/python eval/judge/aggregate.py

Context Precision@K (RAGAS): Σ_k (precision@k · rel_k) / (số chunk liên quan trong top-K); 0 nếu không có chunk nào liên quan.
"""
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

D = Path(__file__).parent


def ap(rel: list[int]) -> float:
    hits, s = 0, 0.0
    for k, r in enumerate(rel, 1):
        if r:
            hits += 1
            s += hits / k
    return s / hits if hits else 0.0


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def main():
    dump = {r["id"]: r for r in map(json.loads, open(D / "dump.jsonl", encoding="utf-8"))}
    scores = {}
    for f in sorted(glob.glob(str(D / "scores_*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                s = json.loads(line)
                scores[s["id"]] = s
    missing = [i for i in dump if i not in scores]
    rows = []
    for i, r in dump.items():
        s = scores.get(i)
        if not s:
            continue
        rows.append({"id": i, "set": r["set"], "group": i[0], "correct": r["correct"],
                     "cp": ap(s["rel"]), "n_rel": sum(s["rel"]), "first_rel": next((k + 1 for k, x in enumerate(s["rel"]) if x), None),
                     "recall": s.get("context_recall"), "faith": s.get("faithfulness"),
                     "id_recall": r["id_context_recall"], "gold_rank": r["gold_rank"], "note": s.get("note", "")})
    names = {"s": "tra cứu (s)", "c": "tính toán (c)", "t": "đúng/sai tính (t)", "f": "hình vẽ (f)"}
    print(f"Đã chấm {len(rows)}/{len(dump)} câu" + (f"; thiếu: {missing}" if missing else ""))
    hdr = f"{'nhóm':<20}{'n':>4}{'Answer acc':>12}{'Ctx precision':>15}{'Ctx recall':>12}{'Faithfulness':>14}{'ID recall':>11}{'MRR vàng':>10}"
    print(hdr)
    groups = defaultdict(list)
    for x in rows:
        groups[x["group"]].append(x)
    for g in list("scft") + ["*"]:
        xs = rows if g == "*" else groups.get(g, [])
        if not xs:
            continue
        idr = [x["id_recall"] for x in xs if x["id_recall"] is not None]
        mrr = [1 / x["gold_rank"] if x["gold_rank"] else 0 for x in xs if x["id_recall"] is not None]
        print(f"{('TỔNG' if g == '*' else names[g]):<20}{len(xs):>4}"
              f"{sum(x['correct'] for x in xs) / len(xs):>12.3f}{mean([x['cp'] for x in xs]):>15.3f}"
              f"{mean([x['recall'] for x in xs]):>12.3f}{mean([x['faith'] for x in xs]):>14.3f}"
              f"{(sum(idr) / len(idr) if idr else float('nan')):>11.3f}{(statistics.mean(mrr) if mrr else float('nan')):>10.3f}")
    print("\nCâu có điểm < 1:")
    for x in rows:
        low = [k for k in ("cp", "recall", "faith") if x[k] is not None and x[k] < 0.999]
        if low:
            print(f"  {x['id']}: " + ", ".join(f"{k}={x[k]:.2f}" for k in low) + f" | chunk liên quan {x['n_rel']}/8, đầu tiên ở hạng {x['first_rel']} | {x['note']}")
    json.dump(rows, open(D / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
