"""Kiểm thử bước 1: nạp dữ liệu và tính toàn vẹn."""
import collections

import pytest

from agent import data


@pytest.fixture(scope="module")
def chunks():
    return data.load_chunks()


@pytest.fixture(scope="module")
def parents():
    return data.load_parents()


def test_counts(chunks, parents):
    assert len(chunks) == 579
    assert collections.Counter(c["type"] for c in chunks.values()) == {"text": 430, "table": 24, "figure": 125}
    assert len(parents) == 210


def test_ids_unique_and_ordered(chunks):
    seqs = [c["seq"] for c in chunks.values()]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


def test_prev_next_consistent(chunks):
    for c in chunks.values():
        if c["prev_id"]:
            assert chunks[c["prev_id"]]["next_id"] == c["id"], c["id"]
        if c["next_id"]:
            assert chunks[c["next_id"]]["prev_id"] == c["id"], c["id"]


def test_parent_links(chunks, parents):
    owner = {}
    for pid, p in parents.items():
        for cid in p["child_ids"]:
            assert cid in chunks, (pid, cid)
            assert cid not in owner, f"{cid} thuộc 2 chunk cha"
            owner[cid] = pid
    assert set(owner) == set(chunks), "có chunk không thuộc chunk cha nào"
    for c in chunks.values():
        assert c["parent_id"] in parents
        assert owner[c["id"]] == c["parent_id"], c["id"]
    assert all(p["child_count"] == len(p["child_ids"]) for p in parents.values())


def test_chunk_links_resolve(chunks):
    n = 0
    for c in chunks.values():
        for link in c["links"]:
            assert link["chunk_id"] in chunks, (c["id"], link)
            n += 1
    assert n > 100


def test_index_tables(chunks):
    ix = data.load_index()
    assert len(ix["hinh"]) == 125 and len(ix["bang"]) == 23 and len(ix["muc"]) == 154
    for key in ("hinh", "bang", "muc"):
        for ref, v in ix[key].items():
            assert v["chunk_id"] in chunks, (key, ref)
    for cid in list(ix["cong_thuc"]) + list(ix["bai_giai_mau"]):
        assert cid in chunks
    assert len(ix["cong_thuc"]) == 15 and len(ix["bai_giai_mau"]) == 10


def test_index_points_to_right_type(chunks):
    ix = data.load_index()
    assert all(chunks[v["chunk_id"]]["type"] == "figure" for v in ix["hinh"].values())
    # Bảng 4.2 và 4.5 đã được gộp vào chunk văn bản cùng câu dẫn (loại "text"),
    # nên điều kiện đúng là chunk đó mang table_ids chứa mã bảng.
    merged = {}
    for ref, v in ix["bang"].items():
        c = chunks[v["chunk_id"]]
        assert ref in c.get("table_ids", []), (ref, c["id"])
        if c["type"] != "table":
            merged[ref] = c["id"]
    assert merged == {"4.2": "c0353", "4.5": "c0424"}


def test_c0411_corrected_link():
    assert "c0418" in data.linked("c0411")
    assert "c0300" not in data.linked("c0411")


def test_known_chunks_exist_with_expected_content(chunks):
    assert "T_{MTBF}" in chunks["c0146"]["text"]
    assert "4.95" in chunks["c0499"]["text"]
    assert chunks["c0113"]["table_ids"] == ["2.1"]


def test_neighbors_and_parent():
    assert data.neighbors("c0001") == ["c0002"]
    assert data.parent_of("c0001")["id"] == "p0001"


def test_notes_count_and_prompt_field(chunks):
    with_notes = [c for c in chunks.values() if data.notes(c)]
    assert len(with_notes) == 20
    c = chunks["c0128"]  # Token Ring / Token Bus
    assert "802.4" in "".join(data.notes(c))
    assert data.prompt_field(c).startswith(c["text"])
    assert "[Ghi chú]" in data.prompt_field(c)
    assert "[Ghi chú]" not in data.prompt_field(chunks["c0001"])


def test_fields_for_figures(chunks):
    figs = [c for c in chunks.values() if c["type"] == "figure"]
    assert all(len(data.bm25_field(c)) > len(c["embed_text"]) for c in figs)
    with_detail = [c for c in figs if data.figure_detail(c)]
    assert len(with_detail) > 100, "regex chi_tiet_theo_loai không bắt được"
    c = figs[0]
    assert data.figure_detail(c) and data.figure_detail(c) in data.rerank_field(c)
    text = next(c for c in chunks.values() if c["type"] == "text")
    assert data.bm25_field(text) == text["embed_text"]
    assert data.rerank_field(text) == text["embed_text"]
