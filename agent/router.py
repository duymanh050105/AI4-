"""Router tính toán / tra cứu: Qwen3-Embedding (đề + phương án) → hồi quy logistic → p(cần tính toán).

Là bộ phân loại duy nhất ở bước chọn nhánh (đã bỏ regex). Trọng số học bằng scripts/train_router.py, lưu ở index/router.npz;
lúc chạy chỉ cần numpy và encoder Qwen3 (cùng model với bước truy hồi, nạp một lần).

Ba đường ra:
- "calc"      p ≥ ROUTER_HI
- "lookup"    p ≤ ROUTER_LO
- "ambiguous" ở giữa: aggregator chạy cả nhánh tính và nhánh tra cứu rồi đối chiếu với phương án.
Thiếu file trọng số, tắt bằng AI4I_ROUTER=0, hay encoder lỗi: coi là "ambiguous" (source = "fallback", có ghi
warning) để chạy cả hai nhánh, không mất câu nào.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np

from . import config, indexes

log = logging.getLogger(__name__)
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


_load_error: Exception | None = None   # nạp encoder lỗi một lần thì không nạp lại ở mỗi câu
_warned: set[str] = set()


def _warn_once(key: str, msg: str, *args, exc_info: bool = False) -> None:
    """Mỗi nguyên nhân chỉ cảnh báo một lần: lỗi kéo dài không làm ngập log ở mỗi câu."""
    if key not in _warned:
        _warned.add(key)
        log.warning(msg, *args, exc_info=exc_info)


def encode(texts: list[str]) -> np.ndarray:
    global _load_error
    if ENCODER not in indexes._ENCODERS:
        if _load_error is not None:
            raise RuntimeError("encoder của router đã nạp lỗi trước đó") from _load_error
        try:
            indexes._ENCODERS[ENCODER] = indexes.load_encoder(ENCODER)
        except Exception as e:
            _load_error = e
            raise
    return indexes._ENCODERS[ENCODER].encode([f"{PROMPT}{t}" for t in texts], normalize_embeddings=True,
                                             convert_to_numpy=True, show_progress_bar=False)


@lru_cache(maxsize=1)
def _weights() -> tuple[np.ndarray, float] | None:
    if not MODEL_FILE.exists():
        return None
    z = np.load(MODEL_FILE)
    return z["coef"].astype(np.float32), float(z["intercept"])


def _usable_weights() -> tuple[np.ndarray, float] | None:
    if not enabled():
        _warn_once("disabled", "router: tắt bằng AI4I_ROUTER -> coi câu là ambiguous")
        return None
    w = _weights()
    if w is None:
        _warn_once("no_weights", "router: thiếu %s -> coi câu là ambiguous", MODEL_FILE)
    return w


def _scores(texts: list[str], w: tuple[np.ndarray, float]) -> list[float] | None:
    """p(cần tính) cho từng văn bản; None khi encoder lỗi (đã cảnh báo)."""
    try:
        xs = encode(texts)
    except Exception as e:  # noqa: BLE001 – encoder lỗi không làm hỏng câu, nhưng phải thấy trong log
        _warn_once(f"encode:{type(e).__name__}", "router: encoder lỗi -> coi câu là ambiguous", exc_info=True)
        return None
    return [float(v) for v in 1.0 / (1.0 + np.exp(-(xs @ w[0] + w[1])))]


def p_calc(stem: str, options: dict[str, str] | None) -> float | None:
    """Xác suất câu hỏi cần tính toán; None khi router không dùng được (đã cảnh báo)."""
    w = _usable_weights()
    ps = _scores([text(stem, options)], w) if w is not None else None
    return ps[0] if ps else None


def p_calc_options(stem: str, options: dict[str, str]) -> dict[str, float | None]:
    """p(cần tính) cho từng phương án, mỗi phương án chấm cùng đề (một lần mã hóa cho mọi phương án).
    Router không dùng được: mọi phương án nhận đúng ngưỡng OPT_CALC_MIN (mập mờ, nghiêng về kiểm bằng mã); phương án
    vẫn phải nêu đúng một giá trị mới được kiểm (branches.option_candidates)."""
    w = _usable_weights() if options else None
    ps = _scores([text(stem, {k: v}) for k, v in options.items()], w) if w is not None else None
    return dict(zip(options, ps)) if ps else {k: config.OPT_CALC_MIN for k in options}


def route_of(p: float, lo: float | None = None, hi: float | None = None) -> str:
    lo = config.ROUTER_LO if lo is None else lo
    hi = config.ROUTER_HI if hi is None else hi
    return "calc" if p >= hi else "lookup" if p <= lo else "ambiguous"


FALLBACK = {"route": "ambiguous", "p_calc": None, "source": "fallback"}


def predict(stem: str, options: dict[str, str] | None) -> dict:
    """{route, p_calc, source}. route ∈ calc | lookup | ambiguous. Dưới 2 phương án (answer() sẽ dừng sớm) hay router
    không dùng được: FALLBACK."""
    p = p_calc(stem, options) if options and len(options) >= 2 else None
    if p is None:
        return dict(FALLBACK)
    return {"route": route_of(p), "p_calc": round(p, 4), "source": "router"}
