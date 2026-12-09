"""Đánh giá. Hiện có giai đoạn retrieval; các giai đoạn sau (accuracy, thời gian) bổ sung ở bước 8–11.

    python eval/run_eval.py --stage retrieval            # dùng eval/dev.jsonl nếu có, không thì 15 truy vấn thử
    python eval/run_eval.py --stage retrieval --no-rerank

dev.jsonl: mỗi dòng {"question", "options"?, "gold_chunks": [...], "is_calc"?}.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from probe_queries import CORE, EXTRA  # noqa: E402

from agent import config, indexes  # noqa: E402
from agent.retrieval import Retriever, rrf  # noqa: E402


def load_items():
    dev = HERE / "dev.jsonl"
    if dev.exists():
        items = [json.loads(line) for line in dev.read_text(encoding="utf-8").splitlines() if line.strip()]
        return "dev.jsonl", [(i["question"], i.get("options"), set(i["gold_chunks"]), i.get("is_calc", False)) for i in items]
    return "15 truy vấn thử (tự soạn)", [(q, None, g, False) for q, g in CORE + EXTRA]


def recall(rank_lists, golds, k):
    return sum(bool(set(r[:k]) & g) for r, g in zip(rank_lists, golds)) / len(golds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="retrieval", choices=["retrieval"])
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--dense", default=config.DENSE_MODEL)
    a = ap.parse_args()

    name, items = load_items()
    golds = [g for _, _, g, _ in items]
    print(f"Bộ đánh giá: {name}, {len(items)} câu; dense = {a.dense}\n")

    bm25 = [[c for c, _ in indexes.bm25_search(q, 30)] for q, _, _, _ in items]
    dense = [[c for c, _ in indexes.dense_search(a.dense, q, 30)] for q, _, _, _ in items]
    r = Retriever(a.dense, use_reranker=False)
    fused, fused_t = [], []
    for q, o, _, calc in items:
        t = time.perf_counter()
        res = r.retrieve(q, o, calc)
        fused_t.append(time.perf_counter() - t)
        fused.append(res["chunks"])
    results = {"bm25": bm25, "dense": dense, "BM25+dense RRF (không rerank)": fused}

    times = {}
    if not a.no_rerank:
        rr = Retriever(a.dense, use_reranker=True)
        ranked, tt = [], []
        for q, o, _, calc in items:
            t = time.perf_counter()
            res = rr.retrieve(q, o, calc)
            tt.append(time.perf_counter() - t)
            ranked.append(res["chunks"])
        results["RRF + reranker"] = ranked
        times["RRF + reranker"] = tt
    times["BM25+dense RRF (không rerank)"] = fused_t

    import torch
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"{'hệ thống':36} {'R@1':>6} {'R@5':>6} {'R@8':>6}   thời gian/câu ({dev})")
    for k, lists in results.items():
        tm = times.get(k)
        ts = f"{sum(tm) / len(tm):5.1f}s (max {max(tm):.1f}s)" if tm else ""
        print(f"{k:36} {recall(lists, golds, 1):6.0%} {recall(lists, golds, 5):6.0%} {recall(lists, golds, 8):6.0%}   {ts}")
    best = results.get("RRF + reranker", fused)
    miss = [q for (q, _, g, _), r in zip(items, best) if not set(r[:8]) & g]
    print("\nCâu không có chunk đúng trong top 8:", miss or "không có")


if __name__ == "__main__":
    main()
