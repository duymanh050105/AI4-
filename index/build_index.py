"""Dựng index. Ví dụ:
    python index/build_index.py --bm25
    python index/build_index.py --dense bge-m3 [--limit 20]
    python index/build_index.py --dense qwen3
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import indexes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bm25", action="store_true")
ap.add_argument("--dense", choices=list(indexes.MODELS))
ap.add_argument("--limit", type=int)
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()

if a.bm25:
    print("bm25:", indexes.build_bm25(), "chunk")
if a.dense:
    print(json.dumps(indexes.build_dense(a.dense, a.limit, a.batch), ensure_ascii=False))
