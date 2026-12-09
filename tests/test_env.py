"""Kiểm thử bước 0: môi trường."""
import importlib
import shutil

import pytest

from agent import config


@pytest.mark.parametrize("mod", ["bm25s", "sentence_transformers", "torch", "transformers", "openai", "numpy"])
def test_import(mod):
    importlib.import_module(mod)


@pytest.mark.parametrize("name", ["LLM_PATH", "EMBED_PATH", "EMBED_ALT_PATH", "RERANK_PATH", "DATA_DIR", "CARDS_DIR", "INDEX_DIR"])
def test_paths_exist(name):
    assert getattr(config, name).exists(), name


@pytest.mark.parametrize("f", ["chunks.jsonl", "parents.jsonl", "index_hinh_bang_muc.json"])
def test_data_files(f):
    assert (config.DATA_DIR / f).stat().st_size > 0


def test_model_weights_present():
    assert any(config.LLM_PATH.glob("*.safetensors"))
    assert any(config.EMBED_PATH.glob("pytorch_model.bin"))
    assert any(config.RERANK_PATH.glob("*.safetensors"))


def test_disk_free_at_least_10gb():
    assert shutil.disk_usage("/").free / 1e9 >= 10


def test_torch_reused_not_duplicated():
    import torch
    assert ".venv" not in torch.__file__, "torch bị cài trùng trong venv"
