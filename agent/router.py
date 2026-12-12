"""Router tính toán / tra cứu: Qwen3-Embedding (đề + phương án) → hồi quy logistic → p(cần tính toán).

Thay cho regex parser.is_calc ở bước chọn nhánh. Trọng số học bằng scripts/train_router.py, lưu ở index/router.npz;
lúc chạy chỉ cần numpy và encoder Qwen3 (cùng model với bước truy hồi, nạp một lần).

Ba đường ra:
- "calc"      p ≥ ROUTER_HI
- "lookup"    p ≤ ROUTER_LO
- "ambiguous" ở giữa: aggregator chạy cả nhánh tính và nhánh tra cứu rồi đối chiếu với phương án.
Thiếu file trọng số, tắt bằng AI4I_ROUTER=0, hay encoder lỗi: quay về regex (source = "regex").
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from . import config, indexes, parser

MODEL_FILE = config.INDEX_DIR / "router.npz"
ENCODER = "qwen3"
# Chỉ dẫn tác vụ riêng cho phân loại (Qwen3-Embedding dùng chỉ dẫn ở phía truy vấn).
PROMPT = ("Instruct: Classify whether answering this multiple-choice question about industrial communication "
          "networks requires a numerical calculation or only looking up facts in the textbook\nQuery:")


def enabled() -> bool:
    return os.getenv("AI4I_ROUTER", "1").strip() not in ("0", "false", "off", "")


def text(stem: str, options: dict[str, str] | None) -> str:
    opts = " | ".join(f"{k}. {v}" for k, v in (options or {}).items())
    return f"{stem}\nPhương án: {opts}" if opts else stem


def encode(texts: list[str]) -> np.ndarray:
    if ENCODER not in indexes._ENCODERS:
        indexes._ENCODERS[ENCODER] = indexes.load_encoder(ENCODER)
    return indexes._ENCODERS[ENCODER].encode([f"{PROMPT}{t}" for t in texts], normalize_embeddings=True,
                                             convert_to_numpy=True, show_progress_bar=False)


@lru_cache(maxsize=1)
def _weights() -> tuple[np.ndarray, float] | None:
    if not MODEL_FILE.exists():
        return None
    z = np.load(MODEL_FILE)
    return z["coef"].astype(np.float32), float(z["intercept"])


def p_calc(stem: str, options: dict[str, str] | None) -> float | None:
    """Xác suất câu hỏi cần tính toán; None khi router không dùng được."""
    w = _weights() if enabled() else None
    if w is None:
        return None
    try:
        x = encode([text(stem, options)])[0]
    except Exception:  # noqa: BLE001 – encoder lỗi thì quay về regex, không làm hỏng câu
        return None
    return float(1.0 / (1.0 + np.exp(-(x @ w[0] + w[1]))))


def p_calc_options(stem: str, options: dict[str, str]) -> dict[str, float | None]:
    """p(cần tính) cho từng phương án, mỗi phương án chấm cùng đề (một lần mã hóa cho mọi phương án).
    Router không dùng được: quay về regex parser.is_calc trên đề + phương án đó (1.0 / 0.0)."""
    w = _weights() if enabled() else None
    if w is not None and options:
        try:
            xs = encode([text(stem, {k: v}) for k, v in options.items()])
            return {k: float(1.0 / (1.0 + np.exp(-(x @ w[0] + w[1])))) for k, x in zip(options, xs)}
        except Exception:  # noqa: BLE001
            pass
    return {k: 1.0 if parser.is_calc(stem, {k: v}) else 0.0 for k, v in options.items()}


def route_of(p: float, lo: float | None = None, hi: float | None = None) -> str:
    lo = config.ROUTER_LO if lo is None else lo
    hi = config.ROUTER_HI if hi is None else hi
    return "calc" if p >= hi else "lookup" if p <= lo else "ambiguous"


def predict(stem: str, options: dict[str, str] | None) -> dict:
    """{route, p_calc, source}. route ∈ calc | lookup | ambiguous."""
    p = p_calc(stem, options)
    if p is None:
        return {"route": "calc" if parser.is_calc(stem, options or {}) else "lookup", "p_calc": None,
                "source": "regex"}
    return {"route": route_of(p), "p_calc": round(p, 4), "source": "router"}
