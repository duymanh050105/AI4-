"""Đọc số + đơn vị kiểu sách Việt ("0,72", "2.500 m", "51,2 µs", "10^-6", "1,5·10⁻³ s") và so khớp
kết quả tính với phương án (bước 9)."""
from __future__ import annotations

import re
import unicodedata

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")

# đơn vị → (hệ số đổi về SI, thứ nguyên)
UNITS: dict[str, tuple[float, str]] = {
    "s": (1, "s"), "giây": (1, "s"), "ms": (1e-3, "s"), "µs": (1e-6, "s"), "us": (1e-6, "s"), "ns": (1e-9, "s"),
    "phút": (60, "s"), "giờ": (3600, "s"), "h": (3600, "s"), "ngày": (86400, "s"), "năm": (31536000, "s"),
    "bit/s": (1, "bps"), "bps": (1, "bps"), "baud": (1, "bps"), "kbit/s": (1e3, "bps"), "kbps": (1e3, "bps"),
    "kb/s": (1e3, "bps"), "mbit/s": (1e6, "bps"), "mbps": (1e6, "bps"), "mb/s": (1e6, "bps"),
    "gbit/s": (1e9, "bps"), "gbps": (1e9, "bps"),
    "bit": (1, "bit"), "bits": (1, "bit"), "byte": (8, "bit"), "bytes": (8, "bit"),
    # lượng dữ liệu theo sách (c0026, tr. 13): 1 kbit = 1024 bit, 1 Mbit = 1024 kbit, 1 Gbit = 1024 Mbit.
    # Tốc độ (kbit/s, Mbit/s) vẫn theo 10³, 10⁶ ở trên.
    "kbit": (1024, "bit"), "mbit": (1024 ** 2, "bit"), "gbit": (1024 ** 3, "bit"),
    "m": (1, "m"), "mét": (1, "m"), "km": (1e3, "m"), "cm": (1e-2, "m"), "mm": (1e-3, "m"),
    "hz": (1, "hz"), "khz": (1e3, "hz"), "mhz": (1e6, "hz"), "ghz": (1e9, "hz"),
    "%": (1e-2, ""), "lần": (1, ""), "bức điện": (1, "msg"), "trạm": (1, "station"),
    "m/s": (1, "m/s"), "km/s": (1e3, "m/s"),
}
_UNIT_RE = "|".join(sorted((re.escape(u) for u in UNITS), key=len, reverse=True))
_NUM = r"[-+−]?\d+(?:(?:[.,]|[  ](?=\d{3}(?!\d)))\d+)*"
_SCI = rf"(?:\s*(?:[x×·*]\s*)?10\s*(?:\^\s*\(?\s*([-+−]?\d+)\s*\)?|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))"
_E = r"(?:[eE]([-+]?\d+))"
_POW = r"10\s*(?:\^\s*\(?\s*([-+−]?\d+)\s*\)?|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
# Lũy thừa đứng riêng (10^-6, 10⁻⁶) phải thử trước số thường, nếu không "10" bị đọc thành số 10.
QTY = re.compile(rf"(?<![\w])(?:{_POW}|({_NUM})(?:{_E}|{_SCI})?)\s*({_UNIT_RE})?(?![\wÀ-ỹ/])", re.I)
BITS = re.compile(r"^[01][01\s]*$")


def parse_number(s: str) -> float | None:
    """'0,72' → 0.72; '2.500' → 2500; '200.000.000' → 2e8; '1.5' → 1.5; '1,234.5' → 1234.5."""
    s = s.strip().replace("−", "-").replace(" ", "").replace(" ", "")
    if not s or not re.search(r"\d", s):
        return None
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):       # 1.234,5 (kiểu Việt)
            s = s.replace(".", "").replace(",", ".")
        else:                                  # 1,234.5 (kiểu Anh)
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".") if s.count(",") == 1 else s.replace(",", "")
    elif s.count(".") > 1 or re.fullmatch(r"[-+]?\d{1,3}\.\d{3}", s) and not s.lstrip("-+").startswith("0"):
        s = s.replace(".", "")                 # 2.500 / 200.000.000 là dấu phân cách nghìn
    try:
        return float(s)
    except ValueError:
        return None


def quantities(text: str) -> list[tuple[float, float, str]]:
    """Mọi đại lượng trong chuỗi → [(giá trị gốc, giá trị SI, thứ nguyên)]. Thứ nguyên '' nếu không có đơn vị."""
    text = unicodedata.normalize("NFC", text).replace("μ", "µ")
    out = []
    for m in QTY.finditer(text):
        pow1, pow2, num, e_exp, sci1, sci2, unit = m.groups()
        if num is not None:
            v = parse_number(num)
            if v is None:
                continue
            exp = e_exp or sci1 or (sci2.translate(_SUP) if sci2 else None)
            if exp is not None:
                v *= 10 ** int(exp.replace("−", "-"))
        else:
            exp = pow1 or pow2.translate(_SUP)
            v = 10.0 ** int(exp.replace("−", "-"))
        f, dim = UNITS.get(unit.lower(), (1, "")) if unit else (1, "")
        out.append((v, v * f, dim))
    return out


def to_si(value: float, unit: str | None) -> tuple[float, str]:
    if not unit:
        return value, ""
    u = unicodedata.normalize("NFC", unit).strip().replace("μ", "µ").lower()
    f, dim = UNITS.get(u, (1, ""))
    return value * f, dim


def match_options(value, unit: str | None, options: dict[str, str], tol: float = 0.02) -> list[tuple[str, float]]:
    """Phương án khớp với kết quả tính → [(chữ cái, sai số tương đối)], tốt nhất trước.

    - Kết quả là dãy bit (str): so khớp nguyên văn (bỏ khoảng trắng).
    - Kết quả là số: so trong hệ SI nếu cả hai có thứ nguyên; nếu phương án không có đơn vị thì so cả
      số thô lẫn số SI.
    """
    hits = []
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, str):
        v = value.replace(" ", "")
        if BITS.match(v):
            for k, t in options.items():
                bits_in = re.findall(r"[01]{2,}", t.replace(" ", ""))
                if bits_in and bits_in[0] == v and len(bits_in) == 1:
                    hits.append((k, 0.0))
            return hits
        try:
            value = float(v.replace(",", "."))
        except ValueError:
            return hits
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return hits
    v_si, dim = to_si(float(value), unit)
    for k, t in options.items():
        best = None
        for raw, si, odim in quantities(t):
            if odim and dim:
                if odim != dim:
                    continue
                # cùng thứ nguyên: so trong SI; thêm cách hiểu "model ghi nhầm đơn vị, số đã ở SI"
                pairs = [(si, v_si), (si, float(value))]
            else:                                  # một bên thiếu đơn vị: thử mọi cách hiểu
                pairs = [(a, b) for a in {raw, si} for b in {float(value), v_si}]
            errs = [abs(a - b) / max(abs(a), abs(b), 1e-300) for a, b in pairs]
            e = min(errs)
            if e <= tol and (best is None or e < best):
                best = e
        if best is not None:
            hits.append((k, best))
    return sorted(hits, key=lambda x: x[1])


def nearest_option(value, unit: str | None, options: dict[str, str], max_ratio: float = 1.25,
                   min_gap: float = 3.0) -> tuple[str, float] | None:
    """So khớp gần đúng cho phương án ước lượng thô ("khoảng 1 ngày", "26 năm").

    Chỉ dùng khi match_options không tìm được gì. Chấp nhận phương án gần nhất (theo tỉ lệ) nếu nó lệch
    ≤ max_ratio lần VÀ phương án gần thứ hai lệch xa hơn ít nhất min_gap lần (đo theo log). Trả về
    (chữ cái, tỉ lệ lệch) hoặc None.
    """
    import math

    if isinstance(value, bool) or not isinstance(value, (int, float)) or value == 0:
        return None
    v_si, dim = to_si(float(value), unit)
    dists = []
    for k, t in options.items():
        best = None
        for raw, si, odim in quantities(t):
            if odim and dim and odim != dim:
                continue
            pairs = [(si, v_si)] if (odim and dim) else [(a, b) for a in {raw, si} for b in {float(value), v_si}]
            for a, b in pairs:
                if a > 0 and b > 0:
                    d = abs(math.log(a / b))
                    best = d if best is None else min(best, d)
        if best is not None:
            dists.append((best, k))
    if not dists:
        return None
    dists.sort()
    d1, k1 = dists[0]
    d2 = dists[1][0] if len(dists) > 1 else float("inf")
    if d1 <= math.log(max_ratio) and d2 >= min_gap * max(d1, math.log(1.05)):
        return k1, math.exp(d1)
    return None
