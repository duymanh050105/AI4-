"""Bước 9: đọc số/đơn vị kiểu sách và so khớp với phương án."""
import pytest

from agent import units as U


@pytest.mark.parametrize("s,v", [
    ("0,72", 0.72), ("2.500", 2500), ("200.000.000", 2e8), ("1.5", 1.5), ("0.325", 0.325),
    ("1.234,5", 1234.5), ("1,234.5", 1234.5), ("51,2", 51.2), ("−3", -3), ("260 000", 260000),
])
def test_parse_number(s, v):
    assert U.parse_number(s) == pytest.approx(v)


@pytest.mark.parametrize("text,si,dim", [
    ("4,95 ms", 4.95e-3, "s"), ("51,2 µs", 51.2e-6, "s"), ("51,2 μs", 51.2e-6, "s"),
    ("2.500 m", 2500, "m"), ("10 Mbit/s", 1e7, "bps"), ("1200 bit/s", 1200, "bps"),
    ("10^-6", 1e-6, ""), ("10⁻⁶", 1e-6, ""), ("1,5·10⁻³ s", 1.5e-3, "s"), ("2×10^8 m/s", 2e8, "m/s"),
    ("1e-6", 1e-6, ""), ("64 byte", 512, "bit"), ("72%", 0.72, ""), ("3 kHz", 3000, "hz"),
    ("260 000 năm", 260000 * 31536000, "s"),
])
def test_quantities_single(text, si, dim):
    q = U.quantities(text)
    assert len(q) == 1, q
    assert q[0][1] == pytest.approx(si) and q[0][2] == dim


def test_quantities_two_numbers_not_merged():
    assert [round(x[0]) for x in U.quantities("từ 1 2 đến 3")] == [1, 2, 3]


OPTS_TIME = {"A": "4,95 ms", "B": "5,1 ms", "C": "6,45 ms", "D": "49,5 ms"}


def test_match_same_dimension_different_unit():
    assert U.match_options(0.00495, "s", OPTS_TIME)[0][0] == "A"
    assert U.match_options(4950, "µs", OPTS_TIME)[0][0] == "A"
    assert U.match_options(5.1, "ms", OPTS_TIME)[0][0] == "B"


def test_match_unitless_result_against_unit_options():
    # model quên ghi đơn vị nhưng tính ra đúng số theo ms
    assert U.match_options(6.45, None, OPTS_TIME)[0][0] == "C"
    # hoặc tính ra giây
    assert U.match_options(0.00645, "", OPTS_TIME)[0][0] == "C"


def test_match_tolerance_two_percent():
    opts = {"A": "0,72", "B": "0,325", "C": "0,413", "D": "0,5"}
    assert U.match_options(8 * (1 - 1e-3) ** 11 / 11, None, opts) == [("A", pytest.approx(0.0, abs=0.01))]
    assert U.match_options(0.80, None, opts) == []


def test_match_wrong_dimension_rejected():
    assert U.match_options(100, "m", {"A": "100 bit", "B": "100 m"})[0][0] == "B"
    assert [k for k, _ in U.match_options(100, "m", {"A": "100 bit"})] == []


def test_match_bits():
    opts = {"A": "110101111", "B": "110101000", "C": "111", "D": "000"}
    assert U.match_options("111", None, opts) == [("C", 0.0)]
    assert U.match_options("110101111", None, opts) == [("A", 0.0)]
    assert U.match_options(["111"], None, opts) == [("C", 0.0)]
    assert U.match_options("1 1 1", None, {"A": "1 1 1", "B": "0 1 1"}) == [("A", 0.0)]


def test_match_percent():
    assert U.match_options(0.72, None, {"A": "72%", "B": "27%"})[0][0] == "A"


def test_match_scientific_option():
    assert U.match_options(1e-6, None, {"A": "10^-6", "B": "10^-3"})[0][0] == "A"


def test_match_mislabeled_unit():
    # model tính ra giây nhưng ghi đơn vị "ms"
    assert U.match_options(0.00495, "ms", OPTS_TIME)[0][0] == "A"


def test_nearest_option_coarse_estimate():
    opts = {"A": "1 giờ", "B": "1 ngày", "C": "26 năm", "D": "1 phút"}
    assert U.match_options(83333.3, "s", opts) == []                 # lệch 3,5% > 2%
    k, ratio = U.nearest_option(83333.3, "s", opts)
    assert k == "B" and 1.03 < ratio < 1.05
    assert U.nearest_option(83333.3, None, opts)[0] == "B"          # không đơn vị: hiểu là giây


def test_nearest_option_refuses_when_ambiguous():
    # 0,8 nằm giữa 0,72 và 0,9: không đủ cách biệt → không đoán
    assert U.nearest_option(0.81, None, {"A": "0,72", "B": "0,9", "C": "0,3"}) is None
    # lệch quá 25% → không nhận
    assert U.nearest_option(2.0, None, {"A": "1", "B": "10"}) is None


def test_data_size_units_follow_book_1024():
    assert U.quantities("2 kbit")[0][1] == 2048
    assert U.quantities("1 Mbit")[0][1] == 1024 ** 2
    assert U.quantities("10 Mbit/s")[0][1] == 1e7          # tốc độ vẫn là 10⁶
