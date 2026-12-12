"""Kiểm thử bước 2: tool tính toán và sandbox."""
import math
import time

import pytest

from agent import data
from agent.tools import (bit_stuff, crc_remainder, hamming_distance, parity, parity_2d,
                         python_calc)

# ---------------------------------------------------------------- hàm có sẵn


def test_crc_book_example():
    # c0168/c0169: I = 110101, G = 1011 -> R = 111, D = 110101111
    assert crc_remainder("110101", "1011") == "111"
    assert "110101111" in data.get_chunk("c0169")["text"]
    # bên nhận: D chia hết cho G
    assert crc_remainder("110101111", "1011") == "000"


def test_crc_errors_and_edge():
    assert crc_remainder("1", "11") == "1"
    for bad in (("", "1011"), ("11a", "1011"), ("110", "0101")):
        with pytest.raises(ValueError):
            crc_remainder(*bad)


def test_crc_detects_single_bit_flip():
    d = "110101111"
    for i in range(len(d)):
        flipped = d[:i] + ("1" if d[i] == "0" else "0") + d[i + 1:]
        assert crc_remainder(flipped, "1011") != "000"


def test_parity_book_example():
    assert parity("1001101") == "10011010"  # c0155, parity chẵn
    book = data.get_chunk("c0155")["text"].replace("<u>", "").replace("</u>", "")
    assert "| Dãy bit gửi đi: | 10011010 |" in book
    assert parity("1001101", even=False) == "10011011"
    assert parity("0") == "00"


BOOK_DATA = ["0100101", "1001000", "1110111", "0101010", "1111011", "0001111", "1100110"]
BOOK_TABLE = ["01001011", "10010000", "11101110", "01010101", "11110110", "00011110", "11001100", "01000100"]


def test_parity_2d_matches_book_table_p71():
    # bảng 7x7 + parity ở c0158 (tr. 71)
    assert parity_2d(BOOK_DATA) == BOOK_TABLE


def test_parity_2d_single_flip_detected_and_located():
    # c0160: đảo bit hàng 3, cột 4 -> hàng 3 và cột 4 đều sai parity (xét vùng dữ liệu 7x7;
    # ô góc cũng đổi theo nên không đưa vào so sánh)
    bad = [r for r in BOOK_TABLE]
    r3 = list(bad[2]); r3[3] = "1" if r3[3] == "0" else "0"; bad[2] = "".join(r3)
    expected = parity_2d([r[:-1] for r in bad[:-1]])
    wrong_rows = [i for i in range(7) if expected[i][-1] != bad[i][-1]]
    wrong_cols = [j for j in range(7) if expected[-1][j] != bad[-1][j]]
    assert wrong_rows == [2] and wrong_cols == [3]


def test_parity_2d_hamming_distance_4():
    # c0164: 4 bit đảo ở góc một hình chữ nhật (hàng 3,5 x cột 4,5) -> không phát hiện được
    bad = [list(r) for r in BOOK_TABLE]
    for r in (2, 4):
        for c in (3, 4):
            bad[r][c] = "1" if bad[r][c] == "0" else "0"
    bad = ["".join(r) for r in bad]
    assert parity_2d([r[:-1] for r in bad[:-1]]) == bad  # vẫn là từ mã hợp lệ
    assert hamming_distance("".join(BOOK_TABLE), "".join(bad)) == 4


def test_bit_stuff():
    assert bit_stuff("0111111") == "01111101"  # c0172 (tr. 75-76)
    assert bit_stuff("0111111110") == "01111101110"  # suy từ quy tắc, không có trong sách
    assert bit_stuff("11111") == "111110"
    assert bit_stuff("1111111111") == "111110111110"
    assert bit_stuff("0101") == "0101"
    assert bit_stuff("111", n=3) == "1110"


def test_hamming():
    assert hamming_distance("10110", "10011") == 2
    assert hamming_distance("1111", "1111") == 0
    with pytest.raises(ValueError):
        hamming_distance("1", "11")


# ---------------------------------------------------------------- python_calc: ví dụ trong sách / tài liệu


def calc(code):
    r = python_calc(code)
    assert r["ok"], r
    return r["value"]


def test_calc_uses_tools():
    assert calc("crc_remainder('110101','1011')") == "111"
    assert calc("parity('1001101')") == "10011010"
    assert calc("bit_stuff('0111111')") == "01111101"
    assert calc("hamming_distance('1010','0110')") == 2
    assert calc("parity_2d(['11','01'])") == ["110", "011", "101"]


@pytest.mark.parametrize("m,n,exp", [(8, 11, 0.72), (8, 24, 0.325), (8, 19, 0.413)])
def test_efficiency_E(m, n, exp):  # c0151-c0153, tr. 69
    v = calc(f"{m}*(1-1e-3)**{n}/{n}")
    assert v == pytest.approx(exp, abs=0.005)


def test_time_formulas():
    assert calc("1/1e6") == pytest.approx(1e-6)  # T_B, 1 Mbit/s (ví dụ tự suy)
    assert calc("1000/200_000_000") == pytest.approx(5e-6)  # T_S = l/200.000.000 (c0041)
    assert calc("2500*10e6/1e8") == pytest.approx(250)  # CSMA/CD: n > l*v/1e8 (c0540)
    assert calc("64*8/10e6") == pytest.approx(51.2e-6)  # khung tối thiểu 64 byte
    assert calc("2*3000*math.log2(4)") == pytest.approx(12000)  # Nyquist (tự suy)
    assert calc("3000*log2(1+1000)") == pytest.approx(29901.7, rel=1e-3)  # Shannon


def test_mtbf():  # c0146: n=100, v=1200, R=1e-6 -> khoảng 1 ngày
    days = calc("100/(1200*1e-6)/86400")
    assert days == pytest.approx(1, abs=0.1)
    assert calc("100/(1200*1e-10)/86400/365") == pytest.approx(26, abs=1)  # 26 năm


@pytest.mark.parametrize("k,ms", [(33, 4.95), (34, 5.1), (43, 6.45)])
def test_asi_cycle(k, ms):  # c0499, tr. 210
    assert calc(f"{k}*25*6e-6*1000") == pytest.approx(ms, rel=1e-9)
    assert f"{ms}".replace(".", ".") in data.get_chunk("c0499")["text"]


def test_beb():  # c0544: 0,5 -> 0,125 -> 0,015625
    code = "p=0.5\nvals=[p]\np=p/4; vals.append(p)\np=p/8; vals.append(p)\nresult=vals"
    assert calc(code) == pytest.approx([0.5, 0.125, 0.015625])


def test_result_variable_and_multiline():
    assert calc("x = 3\ny = x * 2\nresult = y + 1") == 7
    assert calc("total = 0\nfor i in range(5):\n    total += i\ntotal") == 10


def test_error_reporting():
    r = python_calc("1/0")
    assert not r["ok"] and "ZeroDivisionError" in r["error"]
    r = python_calc("1 +")
    assert not r["ok"] and "cú pháp" in r["error"]
    # quên "result =": lấy giá trị của phép gán cuối (model hay viết thiếu)
    assert python_calc("l = 2500; v = 10e6; n = l * v / 1e8") == {"ok": True, "value": 250.0, "error": ""}
    r = python_calc("for i in range(2): pass")
    assert not r["ok"] and "result" in r["error"]
    r = python_calc("undefined_name + 1")
    assert not r["ok"] and "NameError" in r["error"]


# ---------------------------------------------------------------- an toàn

EVIL = [
    "open('/etc/passwd').read()",
    "import os",
    "__import__('os').system('id')",
    "from os import system",
    "().__class__.__bases__[0].__subclasses__()",
    "math.__dict__",
    "(lambda: 1)()",
    "eval('1+1')",
    "exec('x=1')",
    "compile('1','a','eval')",
    "getattr(math, 'sqrt')",
    "'{0.__class__}'.format(math)",
    "f'{math.__class__}'",
    "globals()",
    "vars()",
    "input()",
    "breakpoint()",
    "class A: pass",
    "type(math)",
    "[c for c in ().__class__.__mro__]",
]


@pytest.mark.parametrize("code", EVIL)
def test_sandbox_blocks(code):
    r = python_calc(code)
    assert not r["ok"], f"{code!r} đã chạy được: {r}"


def test_sandbox_infinite_loop_times_out():
    t = time.time()
    r = python_calc("while True:\n    pass")
    assert not r["ok"] and "thời gian" in r["error"]
    assert time.time() - t < 4


def test_sandbox_memory_bomb():
    t = time.time()
    r = python_calc("x = 'a' * (10**10)\nlen(x)")
    assert not r["ok"]
    assert time.time() - t < 4


def test_sandbox_huge_power():
    t = time.time()
    r = python_calc("9**9**9")
    assert not r["ok"]
    assert time.time() - t < 4


def test_sandbox_does_not_touch_files(tmp_path):
    marker = tmp_path / "x"
    r = python_calc(f"open({str(marker)!r}, 'w')")
    assert not r["ok"] and not marker.exists()


def test_sandbox_speed():
    t = time.time()
    for _ in range(5):
        calc("1+1")
    assert (time.time() - t) / 5 < 0.5


def test_crc_encode_and_check_book_example():
    from agent.tools import crc_check, crc_encode
    assert crc_encode("110101", "1011") == "110101111"          # sách tr. 74
    assert crc_check("110101111", "1011") == "000"              # bên nhận, không lỗi
    assert crc_check("110100111", "1011") != "000"              # đảo 1 bit → phát hiện
    assert python_calc("crc_encode('110101','1011')")["value"] == "110101111"


def test_print_is_ignored_in_sandbox():
    assert python_calc("result = bit_stuff('0111111'); print(result)") == \
        {"ok": True, "value": "01111101", "error": ""}


def test_parity_bit_only():
    from agent.tools import parity_bit
    assert parity_bit("1001101") == "0" and parity_bit("1001101", even=False) == "1"
    assert python_calc("parity_bit('1001101')")["value"] == "0"


# ---------------------------------------------------------------- LRC / hex


def test_lrc_modbus_example():
    from agent.tools import byte_sum, lrc
    # b073: 11H 03H 00H 6BH 00H 03H -> tổng 82H, LRC = bù hai = 7EH
    assert byte_sum([0x11, 0x03, 0x00, 0x6B, 0x00, 0x03]) == 0x82
    assert lrc([0x11, 0x03, 0x00, 0x6B, 0x00, 0x03]) == 0x7E
    for s in ("11 03 00 6B 00 03", "11H 03H 00H 6BH 00H 03H", "0x11,0x03,0x00,0x6B,0x00,0x03", "1103006B0003"):
        assert lrc(s) == 0x7E
    assert lrc([0x01, 0x03, 0x00, 0x0A, 0x00, 0x02]) == 0xF0   # mu12
    assert lrc([0xFF, 0x01]) == 0   # tràn bỏ đi
    for bad in ([], [256], [-1], "zz"):
        with pytest.raises(ValueError):
            lrc(bad)


def test_python_calc_hex_builtins_and_lrc():
    assert python_calc("result = lrc('11H 03H 00H 6BH 00H 03H')")["value"] == 126
    assert python_calc("result = (~0x82 + 1) & 0xFF")["value"] == 0x7E
    assert python_calc("result = int('7E', 16)")["value"] == 126
    assert python_calc("result = format(5, '08b')")["value"] == "00000101"
    assert python_calc("result = bin(5)")["value"] == "0b101"
    # chuỗi hex đổi về số để so với phương án "7EH"
    assert python_calc("result = hex(126)")["value"] == 126
    assert python_calc("result = format(126, '02X') + 'H'")["value"] == 126
    # .format (thuộc tính) vẫn bị chặn
    assert not python_calc("result = '{0}'.format(1)")["ok"]
