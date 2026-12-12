"""Huấn luyện router tính toán / tra cứu (agent/router.py) trên các bộ dev có nhãn, lưu index/router.npz.

Nhãn: kind == "calc" (các bộ eval), label calc/theory (dev_classify), is_calc (golden_injection).
In ra: độ chính xác kiểm định chéo 5 phần, kiểm tra theo từng bộ (train trên các bộ còn lại), so với regex,
và tỉ lệ câu rơi vào vùng mập mờ theo vài cặp ngưỡng.

Chạy:  python -m scripts.train_router [--no-save]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["AI4I_ROUTER"] = "0"          # chuẩn hóa đề như pipeline nhưng không gọi router cũ
from agent import pipeline, router  # noqa: E402

SETS = ["eval/dev_seed.jsonl", "eval/dev_tf_calc.jsonl", "eval/dev_figures.jsonl", "tests/generated_mcq.jsonl",
        "tests/golden_injection.jsonl", "eval/dev_btc100.jsonl", "eval/dev_calc50.jsonl", "eval/dev_multi.jsonl",
        "eval/dev_multi_v2.jsonl", "eval/dev_classify.jsonl"]
C = 4.0


def label(d: dict) -> bool | None:
    if d.get("kind"):
        return d["kind"] == "calc"
    if d.get("label") in ("calc", "theory"):
        return d["label"] == "calc"
    if isinstance(d.get("is_calc"), bool):
        return d["is_calc"]
    return None


def load() -> list[dict]:
    rows, seen = [], set()
    for s in SETS:
        for line in open(ROOT / s, encoding="utf-8"):
            d = json.loads(line)
            y = label(d)
            if y is None or d["question"] in seen:
                continue
            seen.add(d["question"])
            q = pipeline.normalize_item({k: v for k, v in d.items() if k in ("id", "question", "options")})
            rows.append({"src": Path(s).stem, "y": int(y), "regex": int(q["is_calc"]),
                         "text": router.text(q["stem"], q["options"])})
    return rows


def clf() -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    rows = load()
    y = np.array([r["y"] for r in rows]); src = np.array([r["src"] for r in rows])
    reg = np.array([r["regex"] for r in rows])
    X = router.encode([r["text"] for r in rows])
    print(f"{len(rows)} câu: {y.sum()} tính toán, {len(y) - y.sum()} tra cứu")

    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        p[te] = clf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    print(f"\nKiểm định chéo 5 phần: router {np.mean((p >= 0.5) == y):.1%} · regex {np.mean(reg == y):.1%}")
    print("Ngưỡng       mập mờ    đúng ở vùng chắc chắn")
    for lo, hi in ((0.2, 0.8), (0.3, 0.7), (0.35, 0.65), (0.4, 0.6)):
        amb = (p > lo) & (p < hi)
        sure = ~amb
        print(f"{lo:.2f}–{hi:.2f}   {amb.mean():6.1%}    {np.mean((p[sure] >= 0.5) == y[sure]):.1%}")

    print(f"\n{'Bộ (train trên các bộ khác)':30s} {'n':>4s}  regex   router")
    for s in dict.fromkeys(src):
        m = src == s
        pr = clf().fit(X[~m], y[~m]).predict(X[m])
        print(f"{s:30s} {m.sum():4d}  {np.mean(reg[m] == y[m]):6.1%}  {np.mean(pr == y[m]):6.1%}")

    if args.no_save:
        return
    model = clf().fit(X, y)
    router.MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(router.MODEL_FILE, coef=model.coef_[0].astype(np.float32), intercept=np.float32(model.intercept_[0]),
             n_calc=int(y.sum()), n_lookup=int(len(y) - y.sum()), encoder=router.ENCODER,
             trained=dt.date.today().isoformat())
    print(f"\nĐã lưu {router.MODEL_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
