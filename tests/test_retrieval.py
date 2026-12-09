"""Kiểm thử bước 6: truy xuất lai."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from probe_queries import CORE, EXTRA  # noqa: E402

from agent import config, data, retrieval  # noqa: E402
from agent.retrieval import (Retriever, direct_refs, expand_context, expand_query, find_abbreviations,
                             limit_figures, match_formulas, match_tables, rrf)  # noqa: E402

# ---------------------------------------------------------------- hàm thuần (nhanh, không cần model)


def test_rrf_order_and_scores():
    r = rrf([["a", "b", "c"], ["a", "d"]], k=60)
    d = dict(r)
    assert [c for c, _ in r] == ["a", "b", "d", "c"] or [c for c, _ in r] == ["a", "d", "b", "c"]
    assert d["a"] == pytest.approx(1 / 61 + 1 / 61)
    assert d["b"] == pytest.approx(1 / 62) and d["c"] == pytest.approx(1 / 63) and d["d"] == pytest.approx(1 / 62)
    assert rrf([]) == []


def test_rrf_item_in_both_lists_beats_item_in_one():
    r = [c for c, _ in rrf([["x", "y"], ["z", "y"]])]
    assert r[0] == "y"


def test_direct_refs():
    ix = data.load_index()
    assert direct_refs("Theo Bảng 4.8, mã hàm nào đọc cuộn dây?") == [ix["bang"]["4.8"]["chunk_id"]]
    assert direct_refs("Hình 4.14 cho thấy gì?") == [ix["hinh"]["4.14"]["chunk_id"]]
    assert direct_refs("xem mục 2.5.5") == [ix["muc"]["2.5.5"]["chunk_id"]]
    assert set(direct_refs("Bảng 2.1. Hình 1.1")) == {ix["bang"]["2.1"]["chunk_id"], ix["hinh"]["1.1"]["chunk_id"]}
    assert direct_refs("Bảng 99.9 không tồn tại") == []
    assert direct_refs("không có tham chiếu") == []


def test_abbreviations_and_expansion():
    assert find_abbreviations("DDLM là gì? Khác với FDL ra sao") == ["DDLM", "FDL"]
    assert "Direct Data Link Mapper" in expand_query("DDLM là gì?")
    assert "CSMA/CD" in find_abbreviations("điều kiện của CSMA/CD")
    assert find_abbreviations("ddlm viết thường") == []
    q = "Cyclic Redundancy Check (CRC) là gì"
    assert expand_query(q).count("Cyclic Redundancy Check") == 1  # không thêm lại nếu đã có


def test_limit_figures_caps_and_forced():
    cs = data.load_chunks()
    figs = [c for c in cs if cs[c]["type"] == "figure"][:5]
    texts = [c for c in cs if cs[c]["type"] == "text"][:6]
    ranked = figs[:3] + texts  # 3 hình đứng đầu
    out = limit_figures(ranked, 5, 2)
    assert len(out) == 5 and sum(cs[c]["type"] == "figure" for c in out) == 2
    out = limit_figures(ranked, 5, 2, forced=[figs[4]])
    assert out[0] == figs[4] and len(out) == 5
    assert len(limit_figures(["c0001"], 8, 2)) == 1


def test_expand_context_parent_neighbors_and_order():
    cs = data.load_chunks()
    ctx = expand_context(["c0172"], [])
    assert "c0172" in ctx
    assert ctx == sorted(ctx, key=lambda c: cs[c]["seq"])
    p = data.parent_of("c0172")
    if p["words"] <= config.PARENT_MAX_WORDS:
        assert set(p["child_ids"]) <= set(ctx)


def test_expand_context_budget_and_forced():
    cs = data.load_chunks()
    top = ["c0146", "c0149", "c0172", "c0499", "c0136"]
    ctx = expand_context(top, [], budget=1)
    assert set(ctx) == set(top)  # top luôn có mặt dù vượt ngân sách
    big = expand_context(top, [], budget=100000)
    assert len(big) > len(ctx)
    ctx = expand_context(top, [], budget=sum(cs[c]["words"] for c in top) + 200)
    assert sum(cs[c]["words"] for c in ctx) <= sum(cs[c]["words"] for c in top) + 200


def test_expand_context_uses_neighbors_for_big_parent():
    big = next(p for p in data.load_parents().values() if p["words"] > config.PARENT_MAX_WORDS)
    cid = big["child_ids"][len(big["child_ids"]) // 2]
    ctx = expand_context([cid], [], budget=100000)
    assert set(data.neighbors(cid)) <= set(ctx)
    assert len(ctx) < len(big["child_ids"]) + 2 + len(data.linked(cid))  # không kéo cả chunk cha lớn


def test_expand_adds_linked_chunks():
    assert set(data.linked("c0411")) <= set(expand_context(["c0411"], [], budget=100000))


# ---------------------------------------------------------------- knowledge card


def test_match_formulas():
    ids = lambda q, calc: [f["id"] for f in match_formulas(q, calc)]
    assert "F09" in ids("Tính phần dư CRC với đa thức phát 1011", True)
    assert "F12" in ids("Chu kỳ bus AS-i có 33 bức điện, tính thời gian", True)
    assert "F06" in ids("Hiệu suất truyền dữ liệu E với m = 8 bit dữ liệu", True)
    assert ids("Chuẩn IEEE 802.3 dùng cho mạng nào?", False) == []
    assert len(ids("CRC parity nhồi bit hiệu suất MTBF", True)) <= 3
    assert len(ids("CRC phần dư đa thức G checksum parity chẵn lẻ", False)) <= 2


def test_match_formulas_ignores_short_keywords():
    # từ khóa ngắn hơn 3 ký tự (như "E") không được khớp bừa
    assert retrieval._kw_in("câu có chữ e và E", "E") is False


def test_select_formulas_uses_rerank_scores_and_thresholds():
    cards = retrieval.load_formula_cards()
    ids = [f["id"] for f in cards]
    scores = [0.0] * len(cards)
    # câu diễn đạt khác thẻ (không khớp từ khóa nào) vẫn chọn được thẻ nhờ điểm reranker
    scores[ids.index("F02")] = 0.9
    q = "Vận tốc tín hiệu bằng 2/3 tốc độ ánh sáng, đi hết 500 m cần"
    assert [f["id"] for f in retrieval.select_formulas(q, True, scores)] == ["F02"]
    # câu tra cứu: điểm thấp dưới ngưỡng thì không nhồi thẻ
    low = [0.1] * len(cards)
    assert retrieval.select_formulas("Nhược điểm của cấu trúc hình sao?", False, low) == []
    # tối đa 3 thẻ cho câu tính toán, 2 cho câu tra cứu
    assert len(retrieval.select_formulas("x", True, [0.9] * len(cards))) == 3
    assert len(retrieval.select_formulas("x", False, [0.9] * len(cards))) == 2


def test_match_formulas_uppercase_abbrev():
    # ký hiệu 2 chữ viết hoa (HD) khớp phân biệt hoa thường, không khớp "hd" trong từ thường
    assert retrieval._kw_in("khoảng cách hd = 4", "HD", "Khoảng cách HD = 4") is True
    assert retrieval._kw_in("video hd", "HD", "video hd") is False
    q = ("Một phương pháp bảo toàn dữ liệu có khoảng cách Hamming HD = 4. "
         "Số bit lỗi có thể phát hiện một cách chắc chắn trong một bức điện là")
    assert match_formulas(q, True)[0]["id"] == "F16"


def test_match_tables():
    assert [t["id"] for t in match_tables("RS-485 truyền tối đa bao xa")] == ["2.4"]
    assert "4.8" in [t["id"] for t in match_tables("Mã hàm Modbus nào đọc thanh ghi?")]
    assert match_tables("Token Ring là chuẩn nào") == []


def test_formula_cards_parsed_without_checks():
    fc = retrieval.load_formula_cards()
    assert len(fc) == 19 and all(f["body"] and f["keywords"] for f in fc)
    assert not any("@check" in f["body"] or "Từ khóa" in f["body"] for f in fc)


# ---------------------------------------------------------------- tích hợp (nạp model thật)


@pytest.fixture(scope="module")
def retr():
    from agent.retrieval import get_retriever

    return get_retriever()   # dùng chung bản đã nạp, không tạo thêm reranker thứ hai


@pytest.fixture(scope="module")
def retr_norank():
    return Retriever(use_reranker=False)


@pytest.mark.parametrize("q,gold", CORE, ids=[c[0][:35] for c in CORE])
def test_core_recall_at_8_with_reranker(retr, q, gold):
    res = retr.retrieve(q)
    assert set(res["chunks"]) & gold, (res["chunks"], gold)
    assert len(res["chunks"]) <= config.TOP_K
    assert sum(data.get_chunk(c)["type"] == "figure" for c in res["chunks"]) <= config.MAX_FIGS


def test_recall_without_reranker_for_comparison(retr_norank):
    hits = sum(bool(set(retr_norank.retrieve(q)["chunks"]) & g) for q, g in CORE + EXTRA)
    assert hits >= len(CORE + EXTRA) - 2


def test_no_glossary_index_chunks_in_results(retr_norank):
    for q, _ in CORE + EXTRA:
        res = retr_norank.retrieve(q)
        assert "c0601" not in res["context_ids"] and "c0602" not in res["context_ids"]


def test_direct_table_reference_forces_chunk(retr_norank):
    res = retr_norank.retrieve("Theo Bảng 4.8, mã hàm Modbus nào đọc trạng thái cuộn dây?")
    assert res["chunks"][0] == data.load_index()["bang"]["4.8"]["chunk_id"]
    assert "4.8" in res["tables"] and res["chunks"][0] in res["context_ids"]


def test_glossary_expansion_helps_abbreviation(retr_norank):
    res = retr_norank.retrieve("DDLM là gì?")
    assert "c0372" in res["chunks"]
    assert "Direct Data Link Mapper" in res["queries"][0]
    assert "- DDLM: Direct Data Link Mapper" in res["context"]


def test_calc_question_gets_formula_card_and_notes(retr_norank):
    res = retr_norank.retrieve("Thông tin nguồn 110101, đa thức G = 1011. Phần dư CRC là gì?",
                               {"A": "111", "B": "101", "C": "011"}, is_calc=True)
    assert "F09" in res["formulas"] and "## Công thức liên quan" in res["context"]
    assert "c0169" in res["context_ids"] or "c0168" in res["context_ids"]


def test_context_contains_book_error_notes(retr_norank):
    res = retr_norank.retrieve("Token Ring là chuẩn IEEE nào theo giáo trình?")
    assert any(c in res["context_ids"] for c in ("c0128", "c0129"))
    assert "[Ghi chú]" in res["context"] and "802.4" in res["context"]


def test_numeric_options_not_used_as_queries(retr_norank):
    res = retr_norank.retrieve("Tính E?", {"A": "0,72", "B": "0,325", "C": "Hiệu suất cao"})
    assert len(res["queries"]) == 2  # đề + đề với phương án chữ


def test_context_size_reasonable(retr_norank):
    for q, _ in CORE:
        res = retr_norank.retrieve(q)
        assert len(res["context"].split()) < 6000


def test_empty_options_and_weird_input(retr_norank):
    assert retr_norank.retrieve("zzzqqq")["chunks"]  # dense luôn trả về gì đó
    assert retr_norank.retrieve("")["context"] is not None
