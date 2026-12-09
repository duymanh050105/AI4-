"""Kiểm thử bước 5: index BM25 và dense."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from probe_queries import CORE  # noqa: E402

from agent import data, indexes  # noqa: E402


def top(results, k):
    return [cid for cid, _ in results[:k]]


@pytest.fixture(scope="module", autouse=True)
def _free_encoders():
    """File này nạp cả 2 model embedding. Giải phóng model của các file test trước (reranker) trước khi chạy,
    và giải phóng cả hai embedding sau khi xong, để không hết VRAM khi vLLM chạy cùng GPU."""
    from conftest import free_gpu_models

    free_gpu_models()
    yield
    free_gpu_models()


# ---------------------------------------------------------------- tokenizer


def test_tokenizer_keeps_compounds_and_parts():
    t = indexes.tokenize("CSMA/CD trong IEEE 802.3 và AS-i, N+ N−")
    for x in ("csma/cd", "csma", "cd", "802.3", "802", "as-i", "as", "i"):
        assert x in t, x
    assert indexes.tokenize("") == []


# ---------------------------------------------------------------- BM25


def test_bm25_index_complete():
    ids = json.loads((indexes.INDEX_DIR / "bm25" / "ids.json").read_text())
    assert ids == list(data.load_chunks())


@pytest.mark.parametrize("query,gold", CORE, ids=[c[0][:40] for c in CORE])
def test_bm25_core_queries_in_top30(query, gold):
    assert set(top(indexes.bm25_search(query, 30), 30)) & gold


def test_bm25_exact_keyword_lookup():
    # từ khóa hiếm phải tìm đúng chunk chứa nó
    assert "c0372" in top(indexes.bm25_search("DDLM Direct Data Link Mapper", 30), 3)
    assert "c0516" in top(indexes.bm25_search("VCR Virtual Communication Relationships", 30), 5)


def test_bm25_nothing_for_garbage():
    assert indexes.bm25_search("zzzqqqxxx", 5) == []


# ---------------------------------------------------------------- dense (bỏ qua nếu chưa dựng)


def dense_ready(name):
    d = indexes.dense_dir(name)
    return (d / "embeddings.npy").exists() and json.loads((d / "meta.json").read_text())["n"] == 579


@pytest.mark.parametrize("name", list(indexes.MODELS))
def test_dense_index_shape_and_norm(name):
    if not dense_ready(name):
        pytest.skip(f"chưa dựng index {name}")
    emb, ids = indexes._load_dense(name)
    assert emb.shape[0] == len(ids) == 579 and emb.shape[1] >= 512
    assert ids == list(data.load_chunks())
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-3)
    assert np.isfinite(emb).all()


@pytest.mark.parametrize("name", list(indexes.MODELS))
def test_dense_chunk_finds_itself_like_query(name):
    """Truy vấn là chính câu đầu của chunk thì chunk đó phải nằm trong top 3."""
    if not dense_ready(name):
        pytest.skip(f"chưa dựng index {name}")
    cs = data.load_chunks()
    for cid in ("c0146", "c0172", "c0499"):
        first = cs[cid]["text"].split("\n\n")[1][:200] if "\n\n" in cs[cid]["text"] else cs[cid]["text"][:200]
        assert cid in top(indexes.dense_search(name, first, 5), 3), (name, cid)


def test_core_queries_hit_top5_bm25_or_dense():
    """Tiêu chí của kế hoạch: mỗi truy vấn có chunk mong đợi trong top 5 ở BM25 hoặc dense."""
    names = [n for n in indexes.MODELS if dense_ready(n)]
    if not names:
        pytest.skip("chưa dựng index dense nào")
    failed = []
    for q, gold in CORE:
        hit = bool(set(top(indexes.bm25_search(q, 5), 5)) & gold)
        for n in names:
            hit = hit or bool(set(top(indexes.dense_search(n, q, 5), 5)) & gold)
        if not hit:
            failed.append(q)
    assert not failed, failed
