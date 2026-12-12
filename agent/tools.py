"""Tool tính toán: các hàm xác định (CRC, parity, nhồi bit, Hamming) và sandbox python_calc.

python_calc chạy mã trong một tiến trình con riêng (giới hạn 2 giây, 512 MB bộ nhớ),
sau khi kiểm tra cú pháp bằng AST. Mã chỉ được dùng `math` và các hàm trong module này.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

TIMEOUT_S = 2.0
MEM_LIMIT = 512 * 1024 * 1024

# ---------------------------------------------------------------- hàm có sẵn


def _check_bits(s: str, name: str = "bits") -> None:
    if not s or set(s) - {"0", "1"}:
        raise ValueError(f"{name} phải là chuỗi gồm 0/1, nhận được {s!r}")


def crc_remainder(data: str, generator: str) -> str:
    """Phần dư CRC (n bit, n = bậc của đa thức). VD crc_remainder('110101','1011') -> '111'."""
    _check_bits(data, "data")
    _check_bits(generator, "generator")
    if generator[0] != "1":
        raise ValueError("generator phải bắt đầu bằng 1")
    n = len(generator) - 1
    buf = [int(b) for b in data + "0" * n]
    g = [int(b) for b in generator]
    for i in range(len(data)):
        if buf[i]:
            for j, gb in enumerate(g):
                buf[i + j] ^= gb
    return "".join(map(str, buf[len(data):])) if n else ""


def crc_encode(data: str, generator: str) -> str:
    """Dãy bit gửi đi D = thông tin nguồn + phần dư. VD crc_encode('110101','1011') -> '110101111'."""
    return data + crc_remainder(data, generator)


def crc_check(received: str, generator: str) -> str:
    """Bên nhận: phần dư khi chia dãy nhận được cho G (không thêm bit 0). Khác '0…0' thì chắc chắn lỗi.
    VD crc_check('110101111','1011') -> '000'."""
    _check_bits(received, "received")
    _check_bits(generator, "generator")
    if generator[0] != "1":
        raise ValueError("generator phải bắt đầu bằng 1")
    n = len(generator) - 1
    if n == 0:
        return ""
    if len(received) <= n:
        raise ValueError("dãy nhận được phải dài hơn bậc của đa thức")
    buf = [int(b) for b in received]
    g = [int(b) for b in generator]
    for i in range(len(received) - n):
        if buf[i]:
            for j, gb in enumerate(g):
                buf[i + j] ^= gb
    return "".join(map(str, buf[-n:]))


def parity(bits: str, even: bool = True) -> str:
    """Thêm bit chẵn/lẻ vào cuối. VD parity('1001101') -> '10011010'."""
    _check_bits(bits)
    ones = bits.count("1")
    p = ones % 2 if even else 1 - ones % 2
    return bits + str(p)


def parity_bit(bits: str, even: bool = True) -> str:
    """Chỉ bit chẵn lẻ ('0' hoặc '1'). VD parity_bit('1001101') -> '0'."""
    return parity(bits, even)[-1]


def parity_2d(rows: list[str], even: bool = True) -> list[str]:
    """Bit chẵn lẻ 2 chiều: thêm 1 cột parity cho mỗi hàng rồi 1 hàng parity cho các cột."""
    if not rows or len({len(r) for r in rows}) != 1:
        raise ValueError("các hàng phải cùng độ dài")
    out = [parity(r, even) for r in rows]
    last = "".join(
        str((sum(r[c] == "1" for r in out) + (0 if even else 1)) % 2) for c in range(len(out[0]))
    )
    return out + [last]


def bit_stuff(bits: str, n: int = 5) -> str:
    """Sau n bit 1 liên tiếp chèn một bit 0. VD bit_stuff('0111111') -> '01111101'."""
    _check_bits(bits)
    out, run = [], 0
    for b in bits:
        out.append(b)
        run = run + 1 if b == "1" else 0
        if run == n:
            out.append("0")
            run = 0
    return "".join(out)


def hamming_distance(a: str, b: str) -> int:
    if len(a) != len(b):
        raise ValueError("hai chuỗi phải cùng độ dài")
    return sum(x != y for x, y in zip(a, b))


def _bytes(data) -> list[int]:
    """Danh sách byte từ list số nguyên hoặc chuỗi hex kiểu sách: '11 03 00 6B', '11H 03H', '0x11,0x03', '11036B'."""
    if isinstance(data, str):
        toks = [t for t in data.replace(",", " ").split() if t]
        out = []
        for t in toks:
            t = t[2:] if t[:2].lower() == "0x" else t
            t = t[:-1] if t[-1:] in "hH" else t
            if len(t) % 2:
                t = "0" + t
            out += [int(t[i:i + 2], 16) for i in range(0, len(t), 2)]
        data = out
    data = list(data)
    if not data or any(isinstance(b, bool) or not isinstance(b, int) or not 0 <= b <= 255 for b in data):
        raise ValueError(f"cần danh sách byte 0..255 hoặc chuỗi hex, nhận được {data!r}")
    return data


def lrc(data) -> int:
    """LRC Modbus ASCII: cộng các byte, bỏ tràn (lấy 8 bit thấp), rồi lấy phần bù hai. Trả về số nguyên 0..255.
    VD lrc([0x11, 0x03, 0x00, 0x6B, 0x00, 0x03]) -> 126 (= 7EH); lrc('11 03 00 6B 00 03') cũng vậy."""
    return (-sum(_bytes(data))) & 0xFF


def byte_sum(data) -> int:
    """Tổng các byte, bỏ tràn (8 bit thấp). VD byte_sum('11 03 00 6B 00 03') -> 130 (= 82H)."""
    return sum(_bytes(data)) & 0xFF


TOOL_FUNCS = {
    "lrc": lrc,
    "byte_sum": byte_sum,
    "crc_remainder": crc_remainder,
    "crc_encode": crc_encode,
    "crc_check": crc_check,
    "parity": parity,
    "parity_bit": parity_bit,
    "parity_2d": parity_2d,
    "bit_stuff": bit_stuff,
    "hamming_distance": hamming_distance,
}

# ---------------------------------------------------------------- kiểm tra AST

_FORBIDDEN_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal,
                    ast.AsyncFunctionDef, ast.Await, ast.ClassDef, ast.Lambda,
                    ast.JoinedStr)  # f-string/format có thể lách bằng "{0.__class__}"
_FORBIDDEN_ATTRS = {"format", "format_map", "mro"}


class UnsafeCode(ValueError):
    pass


def validate(code: str) -> ast.Module:
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        raise UnsafeCode(f"lỗi cú pháp: {e.msg} (dòng {e.lineno})") from e
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise UnsafeCode(f"không cho phép {type(node).__name__}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS):
            raise UnsafeCode(f"không cho phép truy cập thuộc tính {node.attr!r}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise UnsafeCode(f"không cho phép tên {node.id!r}")
    return tree


# ---------------------------------------------------------------- sandbox

_RUNNER = Path(__file__).with_name("_sandbox_runner.py")


def python_calc(code: str) -> dict:
    """Chạy mã Python ngắn. Trả về {"ok": bool, "value": ..., "error": str}.

    Giá trị lấy từ biểu thức cuối cùng, hoặc từ biến `result` nếu có.
    """
    try:
        validate(code)
    except UnsafeCode as e:
        return {"ok": False, "value": None, "error": str(e)}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(_RUNNER), str(MEM_LIMIT)],
            input=code, capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "value": None, "error": f"quá thời gian {TIMEOUT_S:g} giây"}
    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"ok": False, "value": None, "error": f"sandbox lỗi: {proc.stderr.strip()[-200:] or 'không có đầu ra'}"}
    # model hay trả hex(x) → '0x7e' hoặc '7EH': đổi về số để so được với phương án "7EH"
    v = res.get("value")
    if res.get("ok") and isinstance(v, str):
        m = _HEX_RESULT.match(v.strip())
        if m:
            res["value"] = int(m.group(1) or m.group(2), 16)
    return res


_HEX_RESULT = re.compile(r"^(?:0[xX]([0-9A-Fa-f]+)|([0-9A-Fa-f]+)[hH])$")
