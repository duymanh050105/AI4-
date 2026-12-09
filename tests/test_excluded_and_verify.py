"""Kiểm thử chiến thuật loại phương án đối thủ (excluded_options) và scripts/verify_params.py."""
import json
import struct
from pathlib import Path

from agent import aggregator, config, pipeline
from scripts.verify_params import count_model_params, verify_all


def _write_fake_safetensors(path: Path, tensors: dict[str, list[int]]) -> None:
    header = {name: {"dtype": "F16", "shape": shape, "data_offsets": [0, 0]} for name, shape in tensors.items()}
    raw = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)


def test_excluded_options_in_aggregator(monkeypatch):
    monkeypatch.setattr(config, "WATCHDOG_S", 2.0)
    monkeypatch.setattr(config, "HARD_LIMIT_S", 3.0)

    seen_options = []

    def fake_lookup(stem, options, retrieval, *, thinking=False, n=1, seed=None, timeout=None, **kw):
        seen_options.append(set(options))
        # Chỉ chọn từ phương án còn lại
        first = next(iter(options))
        return {"answer": [first], "confidence": 0.9}

    monkeypatch.setitem(aggregator.BRANCH_FUNCS, "lookup", fake_lookup)
    opts = {"A": "10BASE-T", "B": "10BASE2", "C": "10BASE5", "D": "Token Ring"}
    r = aggregator.solve("Chuẩn nào?", opts, {"context": "10BASE-T", "context_ids": []}, excluded_options=["A", "C"])
    assert r["excluded_options"] == ["A", "C"]
    assert all("A" not in s and "C" not in s for s in seen_options)
    assert r["answer"][0] in {"B", "D"}


def test_excluded_options_never_removes_all_options():
    opts = {"A": "Đúng", "B": "Sai"}
    filtered, applied = aggregator._filter_options(opts, ["A", "B"])
    assert filtered == opts and applied == []


def test_pipeline_bm25_fallback_and_excluded(monkeypatch):
    def broken_retriever():
        raise RuntimeError("No GPU weights on dev machine")

    monkeypatch.setattr(pipeline, "get_retriever", broken_retriever)
    monkeypatch.setattr(
        aggregator,
        "solve",
        lambda stem, opts, ret, **kw: {
            "answer": ["A"] if "A" not in (kw.get("excluded_options") or []) else ["B"],
            "confidence": 0.75,
            "source": "fallback",
            "branch": "lookup",
            "excluded_options": ["A"] if "A" in (kw.get("excluded_options") or []) else [],
            "errors": [],
        },
    )
    res = pipeline.answer(
        {
            "id": "t1",
            "question": "Chuẩn mạng Ethernet nào dùng cấu trúc hình sao và cáp xoắn cặp?",
            "options": {"A": "10BASE2", "B": "10BASE-T", "C": "10BASE5", "D": "Token Ring"},
            "excluded_options": ["A"],
        }
    )
    assert res["answer"] == ["B"]
    assert res["excluded_options"] == ["A"]
    assert len(res["context_ids"]) > 0
    assert len(res["citations"]) > 0


def test_verify_params_reads_safetensors_headers(tmp_path):
    llm_dir = tmp_path / "llm"
    emb_dir = tmp_path / "embed"
    rr_dir = tmp_path / "rerank"

    _write_fake_safetensors(
        llm_dir / "model-00001-of-00002.safetensors",
        {"model.embed_tokens.weight": [1000, 100], "visual.blocks.0.weight": [500, 100]},
    )
    _write_fake_safetensors(
        llm_dir / "model-00002-of-00002.safetensors",
        {"model.layers.0.weight": [2000, 100]},
    )
    _write_fake_safetensors(emb_dir / "model.safetensors", {"encoder.weight": [500, 100]})
    _write_fake_safetensors(rr_dir / "model.safetensors", {"classifier.weight": [250, 100]})

    llm_info = count_model_params(llm_dir)
    assert llm_info["language_params"] == 300_000
    assert llm_info["vision_params"] == 50_000
    assert llm_info["total_params"] == 350_000

    res = verify_all(llm_dir, emb_dir, rr_dir, limit=500_000)
    assert res["total_language_only_params"] == 375_000
    assert res["total_all_params"] == 425_000
    assert res["valid_all"] is True and res["all_present"] is True

    res_over = verify_all(llm_dir, emb_dir, rr_dir, limit=400_000)
    assert res_over["valid_language_only"] is True
    assert res_over["valid_all"] is False
