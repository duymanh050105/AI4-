"""Nạp bộ chunk (chỉ đọc) và các hàm lấy trường theo từng bước xử lý."""
from __future__ import annotations

import json
import re
from functools import lru_cache

from .config import DATA_DIR


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=1)
def load_chunks() -> dict[str, dict]:
    """Trả về {chunk_id: chunk}, giữ nguyên thứ tự trong sách."""
    return {c["id"]: c for c in _read_jsonl(DATA_DIR / "chunks.jsonl")}


@lru_cache(maxsize=1)
def load_parents() -> dict[str, dict]:
    return {p["id"]: p for p in _read_jsonl(DATA_DIR / "parents.jsonl")}


@lru_cache(maxsize=1)
def load_index() -> dict:
    """Bảng tra: hinh, bang, muc, cong_thuc, bai_giai_mau."""
    with open(DATA_DIR / "index_hinh_bang_muc.json", encoding="utf-8") as f:
        return json.load(f)


def get_chunk(cid: str) -> dict:
    return load_chunks()[cid]


def get_parent(pid: str) -> dict:
    return load_parents()[pid]


def parent_of(cid: str) -> dict:
    return get_parent(get_chunk(cid)["parent_id"])


def neighbors(cid: str) -> list[str]:
    """Chunk liền trước và liền sau (nếu có)."""
    c = get_chunk(cid)
    return [x for x in (c["prev_id"], c["next_id"]) if x]


def linked(cid: str) -> list[str]:
    """Chunk được `links` trỏ tới (hình, bảng, mục), không trùng, giữ thứ tự."""
    out: list[str] = []
    for link in get_chunk(cid)["links"]:
        t = link.get("chunk_id")
        if t and t not in out:
            out.append(t)
    return out


# ---------- các trường dùng cho từng bước ----------

_DETAIL_RE = re.compile(r"^- \*\*chi_tiet_theo_loai:\*\*(.*?)(?=^- \*\*|\Z)", re.S | re.M)


def figure_detail(c: dict) -> str:
    """Nội dung trường chi_tiet_theo_loai của chunk hình ('' nếu không có)."""
    m = _DETAIL_RE.search(c["text"])
    return m.group(1).strip() if m else ""


def notes(c: dict) -> list[str]:
    """Các dòng [Ghi chú] (lỗi in của sách) nằm trong embed_text."""
    return [ln for ln in c["embed_text"].split("\n") if ln.startswith("[Ghi chú]")]


def bm25_field(c: dict) -> str:
    return c["embed_text"] + ("\n" + c["text"] if c["type"] == "figure" else "")


def rerank_field(c: dict) -> str:
    extra = figure_detail(c) if c["type"] == "figure" else ""
    return c["embed_text"] + ("\n" + extra if extra else "")


def prompt_field(c: dict) -> str:
    """Nội dung đưa cho model: text đầy đủ và các dòng [Ghi chú]."""
    ns = notes(c)
    return c["text"] + ("\n" + "\n".join(ns) if ns else "")
