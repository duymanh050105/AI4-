"""So sánh BM25, BGE-M3 và Qwen3-Embedding trên bộ truy vấn thử.

Với mỗi truy vấn, in thứ hạng cao nhất của một chunk mong đợi (trong top 30; '-' nếu không có).
Chạy: python eval/compare_embeddings.py
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_queries import CORE, EXTRA  # noqa: E402

from agent import indexes  # noqa: E402

SYSTEMS = {
    "bm25": lambda q: indexes.bm25_search(q, 30),
    "bge-m3": lambda q: indexes.dense_search("bge-m3", q, 30),
    "qwen3": lambda q: indexes.dense_search("qwen3", q, 30),
}


def best_rank(results, gold):
    for r, (cid, _) in enumerate(results, 1):
        if cid in gold:
            return r
    return None


def main():
    rows, stats = [], {s: {"top1": 0, "top5": 0, "top8": 0, "n": 0, "mrr": 0.0} for s in SYSTEMS}
    for group, qs in (("CORE", CORE), ("EXTRA", EXTRA)):
        for q, gold in qs:
            ranks = {}
            for name, fn in SYSTEMS.items():
                r = best_rank(fn(q), gold)
                ranks[name] = r
                s = stats[name]
                s["n"] += 1
                s["top1"] += r == 1
                s["top5"] += bool(r and r <= 5)
                s["top8"] += bool(r and r <= 8)
                s["mrr"] += 1 / r if r else 0
            rows.append((group, q, ranks))
    print(f"{'':5} {'truy vấn':70} {'bm25':>5} {'bge-m3':>7} {'qwen3':>6}")
    for g, q, r in rows:
        f = lambda x: "-" if x is None else str(x)
        print(f"{g:5} {q[:68]:70} {f(r['bm25']):>5} {f(r['bge-m3']):>7} {f(r['qwen3']):>6}")
    print()
    for name, s in stats.items():
        n = s["n"]
        print(f"{name:7} top1={s['top1']}/{n}  top5={s['top5']}/{n}  top8={s['top8']}/{n}  MRR={s['mrr'] / n:.3f}")


if __name__ == "__main__":
    main()
