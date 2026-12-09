"""Tạo và đọc index: BM25 (bm25s) và dense (numpy). Dùng chung cho build_index.py và retrieval."""
from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np

from . import data
from .config import EMBED_ALT_PATH, EMBED_PATH, INDEX_DIR

MODELS = {
    "bge-m3": {"path": EMBED_PATH, "query_prompt": ""},
    "qwen3": {
        "path": EMBED_ALT_PATH,
        # Qwen3-Embedding nên có chỉ dẫn tác vụ ở phía truy vấn, không cần ở phía tài liệu.
        "query_prompt": "Instruct: Given a question about industrial communication networks, retrieve the passages "
                        "from the textbook that answer it\nQuery:",
    },
}
MAX_LEN = 1024

_TOKEN = re.compile(r"\w+(?:[./\-+]\w+)*[+\-]?", re.U)


def tokenize(text: str) -> list[str]:
    """Chữ thường; token ghép như 'csma/cd', '802.3', 'as-i' được giữ nguyên và tách thêm các phần của nó."""
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        out.append(tok)
        parts = re.split(r"[./\-+]", tok)
        if len(parts) > 1:
            out.extend(p for p in parts if p)
    return out


# ---------------------------------------------------------------- BM25


def build_bm25():
    import bm25s

    cs = data.load_chunks()
    ids = list(cs)
    corpus = [tokenize(data.bm25_field(cs[i])) for i in ids]
    retriever = bm25s.BM25()
    retriever.index(corpus, show_progress=False)
    out = INDEX_DIR / "bm25"
    out.mkdir(parents=True, exist_ok=True)
    retriever.save(str(out))
    (out / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    return len(ids)


@lru_cache(maxsize=1)
def _load_bm25():
    d = INDEX_DIR / "bm25"
    try:
        import bm25s

        return bm25s.BM25.load(str(d)), json.loads((d / "ids.json").read_text(encoding="utf-8"))
    except ModuleNotFoundError:
        from rank_bm25 import BM25Okapi

        cs = data.load_chunks()
        ids_path = d / "ids.json"
        ids = json.loads(ids_path.read_text(encoding="utf-8")) if ids_path.exists() else list(cs)
        corpus = [tokenize(data.bm25_field(cs[i])) for i in ids]
        return BM25Okapi(corpus), ids


def bm25_search(query: str, k: int = 30) -> list[tuple[str, float]]:
    retriever, ids = _load_bm25()
    q = tokenize(query)
    if not q:
        return []
    scores = retriever.get_scores(q)
    order = np.argsort(-scores)[:k]
    return [(ids[i], float(scores[i])) for i in order if scores[i] > 0]


# ---------------------------------------------------------------- dense


def dense_dir(name: str):
    return INDEX_DIR / "dense" / name


def model_dtype(device: str | None = None):
    """float16 trên GPU (tiết kiệm VRAM cho vLLM), float32 trên CPU (half rất chậm trên CPU)."""
    import torch

    use_gpu = torch.cuda.is_available() if device is None else str(device).startswith("cuda")
    return torch.float16 if use_gpu else torch.float32


def load_encoder(name: str, device: str | None = None):
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(str(MODELS[name]["path"]), device=device, model_kwargs={"dtype": model_dtype(device)})
    m.max_seq_length = MAX_LEN
    return m


def build_dense(name: str, limit: int | None = None, batch_size: int = 8, device: str | None = None) -> dict:
    import time

    import torch

    cs = data.load_chunks()
    ids = list(cs)[:limit] if limit else list(cs)
    texts = [cs[i]["embed_text"] for i in ids]
    t0 = time.time()
    model = load_encoder(name, device)
    t_load = time.time() - t0
    t0 = time.time()
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=False)
    t_enc = time.time() - t0
    out = dense_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb.astype(np.float32))
    (out / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    meta = {"model": name, "n": len(ids), "dim": int(emb.shape[1]), "max_len": MAX_LEN, "device": str(model.device),
            "dtype": str(next(model.parameters()).dtype),
            "load_s": round(t_load, 1), "encode_s": round(t_enc, 1), "torch": torch.__version__}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


@lru_cache(maxsize=4)
def _load_dense(name: str):
    d = dense_dir(name)
    return np.load(d / "embeddings.npy"), json.loads((d / "ids.json").read_text(encoding="utf-8"))


_ENCODERS: dict = {}


def encode_queries(name: str, queries: list[str]) -> np.ndarray:
    if name not in _ENCODERS:
        _ENCODERS[name] = load_encoder(name)
    prompt = MODELS[name]["query_prompt"]
    qs = [f"{prompt}{q}" if prompt else q for q in queries]
    return _ENCODERS[name].encode(qs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)


def dense_search(name: str, query: str, k: int = 30) -> list[tuple[str, float]]:
    emb, ids = _load_dense(name)
    q = encode_queries(name, [query])[0]
    scores = emb @ q
    order = np.argsort(-scores)[:k]
    return [(ids[i], float(scores[i])) for i in order]
