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
    # bội số đếm ("600 triệu đồng", "2,4 tỷ"): thứ nguyên "x" để "2400 triệu" khớp "2,4 tỷ"
    "nghìn": (1e3, "x"), "ngàn": (1e3, "x"), "triệu": (1e6, "x"), "tỷ": (1e9, "x"), "tỉ": (1e9, "x"),
    "ohm": (1, "ohm"), "kohm": (1e3, "ohm"), "volt": (1, "V"), "ampe": (1, "A"), "watt": (1, "W"),
}

# Đơn vị điện phân biệt hoa/thường ("mA" ≠ "MA", "mΩ" ≠ "MΩ") nên tra riêng, trước bảng UNITS (tra theo chữ thường).
_PREFIX = {"p": 1e-12, "n": 1e-9, "µ": 1e-6, "u": 1e-6, "m": 1e-3, "": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}
CASE_UNITS: dict[str, tuple[float, str]] = {}
for _base, _dim in (("Ω", "ohm"), ("V", "V"), ("A", "A"), ("W", "W"), ("F", "F"), ("VA", "VA")):
    for _p, _f in _PREFIX.items():
        CASE_UNITS[_p + _base] = (_f, _dim)
CASE_UNITS.update({"dB": (1, "dB"), "dBm": (1, "dBm"), "°C": (1, "°C"), "℃": (1, "°C")})


def unit_info(unit: str | None) -> tuple[float, str]:
    """Đơn vị → (hệ số về SI, thứ nguyên). Đơn vị lạ vẫn giữ được: thứ nguyên "?<đơn vị>", hệ số 1, nên số đi kèm
    không bị mất và chỉ so được với cùng đơn vị đó (hoặc với số không đơn vị)."""
    if not unit:
        return 1, ""
    u = unicodedata.normalize("NFC", unit).strip().replace("μ", "µ")
    if u in CASE_UNITS:
        return CASE_UNITS[u]
    if u.lower() in UNITS:
        return UNITS[u.lower()]
    first = u.split()[0] if " " in u else None      # "triệu đồng", "bit dữ liệu": đơn vị là từ đầu
    if first and (first in CASE_UNITS or first.lower() in UNITS):
        return unit_info(first)
    return 1, "?" + u.lower()


_UNIT_RE = "|".join(sorted((re.escape(u) for u in (*UNITS, *CASE_UNITS)), key=len, reverse=True))
# Đơn vị chưa khai báo nhưng viết liền sau số và có ký hiệu ngoài chữ Latin ("27Ω" nếu Ω chưa có trong bảng, "5‰",
# "3ℓ"): vẫn nhận là một đơn vị để con số không bị bỏ qua như một từ. Chuỗi toàn chữ Latin viết liền sau số
# ("2evl", "8N1", "2.0B", "4B5B") là biến số / mã, không phải đơn vị; chữ số mũ (²⁴) cũng không phải đơn vị.
_GENERIC_UNIT = r"(?<=\d)(?=[^\W\d_]*[^\x00-\x7F⁰¹²³⁴⁵⁶⁷⁸⁹])[^\W\d_⁰¹²³⁴⁵⁶⁷⁸⁹]{1,4}(?![\w/]|-\w)"

# Số tham chiếu, không phải số liệu: "Hình 2.32", "Bảng 4.10", "mục 2.5.2", "trang 93", "chương 4", "RS-485",
# "IEC 61158-2", "IEEE 802.3", "802.3u", "10BASE-T". Hình/bảng/mục chỉ tính dạng có dấu chấm (x.y), vì "bảng 256 ký tự"
# là số liệu. Số theo sau là đơn vị ("phần 2 byte") thì không phải tham chiếu (xem mask_refs).
REF = re.compile(
    r"(?<![\wÀ-ỹ])(?:(?:hình|bảng|mục)\s*\d+(?:\.\d+)+[a-z]?"
    r"|(?:phần|chương|trang|tr\.|ví dụ|công thức)\s*\d+(?:\.\d+)*"
    r"|(?:IEEE|AWG|DB|RS|ISO|IEC|EN|DIN|EIA|TIA)[\s-]*\d+(?:[.-]\d+)*[a-z]*)(?!\d)"
    r"|802\.\d+[a-z]*|\d+BASE[-\w]*", re.I)

# Số hex kiểu sách / Modbus: "7EH", "03H", "0x7E" (H viết hoa; "24h" chữ thường vẫn là giờ)
HEX = re.compile(r"(?<![\w.,])(?:0[xX]([0-9A-Fa-f]+)|((?=[0-9A-F]*\d)[0-9A-F]+)H)(?![\wÀ-ỹ])")   # "BCH" không phải hex

# động từ / cụm đánh dấu giá trị được khẳng định trong câu Đúng/Sai hay trong một phương án ("... là 2 µs",
# "... tạo thành tải tổng cộng 54Ω", "Khung lớp 2 dài 106 byte", "31 thời gian bit tương ứng 620 µs")
CLAIM_VERB = re.compile(r"(?<![\wÀ-ỹ])(?:là|bằng|được|cần|có|đạt|mất|ra|tạo thành|tổng cộng|chiếm|chứa|gồm|dài|tương ứng)"
                        r"(?![\wÀ-ỹ])", re.I)


def mask_refs(text: str) -> str:
    """Xóa số tham chiếu (thay bằng khoảng trắng cùng độ dài để giữ nguyên vị trí). Số có đơn vị theo sau là số liệu,
    không xóa ("ví dụ 2 trạm")."""
    return REF.sub(lambda m: m.group(0) if _UNIT_AFTER.match(text, m.end()) else " " * len(m.group(0)), text)

_NUM = r"[-+−]?\d+(?:(?:[.,]|[  ](?=\d{3}(?!\d)))\d+)*"
_SCI = rf"(?:\s*(?:[xX×·*]\s*)?10\s*(?:\^\s*\(?\s*([-+−]?\d+)\s*\)?|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))"
_E = r"(?:[eE]([-+]?\d+))"
_POW = r"10\s*(?:\^\s*\(?\s*([-+−]?\d+)\s*\)?|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
# Lũy thừa đứng riêng (10^-6, 10⁻⁶) phải thử trước số thường, nếu không "10" bị đọc thành số 10.
# (?<!\w[.,]): không bắt đầu số mới ngay sau dấu chấm của một mã ("CAN2.0A" không phải 0 A)
QTY = re.compile(rf"(?<![\w])(?<!\w[.,])(?:{_POW}|({_NUM})(?:{_E}|{_SCI})?)\s*((?i:{_UNIT_RE})(?![\wÀ-ỹ/])|{_GENERIC_UNIT})?"
                 r"(?![\wÀ-ỹ/])")
BITS = re.compile(r"^[01][01\s]*$")
_BIT_TOKEN = re.compile(r"(?<![\w.,^])[01]+(?: [01]+)*(?!\w|[.,]\d|[⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹^])")   # "10⁻²", "10^3" là lũy thừa
_UNIT_AFTER = re.compile(rf"\s*(?i:{_UNIT_RE})(?![\wÀ-ỹ/])")
_BIT_CONTEXT = re.compile(r"dãy|chuỗi|mã|bit|crc|parity|chẵn\s*lẻ|nhồi|đa\s*thức|phần\s*dư|=|:", re.I)


def bit_strings(text: str, lenient: bool = False) -> list[re.Match]:
    """Các dãy bit trong câu ("0111 1101", "R = 101", "dãy 011"), bỏ qua số tham chiếu và số thường chỉ gồm chữ số
    0/1 ("100 m", "10 trạm", chữ số 10 trong 106). Dãy bit: cụm chỉ gồm 0/1 (có thể tách nhóm bằng dấu cách), không
    kèm đơn vị, và dài ≥ 4, hoặc bắt đầu bằng 0, hoặc trong 40 ký tự trước có "dãy/chuỗi/mã/bit/CRC/parity/=…".
    lenient: mọi cụm 0/1 không kèm đơn vị (dùng khi đã biết đang so một dãy bit, vd phương án chỉ ghi "111").
    Vị trí trùng với text gốc."""
    masked = mask_refs(text)
    out = []
    for m in _BIT_TOKEN.finditer(masked):
        b = m.group().replace(" ", "")
        if _UNIT_AFTER.match(masked, m.end()) or (len(b) < 2 and not lenient):
            continue
        if lenient or len(b) >= 4 or b.startswith("0") or _BIT_CONTEXT.search(masked[max(0, m.start() - 40):m.start()]):
            out.append(m)
    return out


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
    text = mask_refs(unicodedata.normalize("NFC", text).replace("μ", "µ"))
    found = []
    for m in HEX.finditer(text):           # "7EH" = 126: đọc trước rồi xóa để QTY không đọc thành "7" + đơn vị lạ
        v = float(int(m.group(1) or m.group(2), 16))
        found.append((m.start(), (v, v, "")))
    text = HEX.sub(lambda m: " " * len(m.group(0)), text)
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
        f, dim = unit_info(unit)
        found.append((m.start(), (v, v * f, dim)))
    return [q for _, q in sorted(found, key=lambda x: x[0])]


def to_si(value: float, unit: str | None) -> tuple[float, str]:
    f, dim = unit_info(unit)
    if dim.startswith("?"):
        # đơn vị model ghi mà bảng không biết ("ohms", "Ohm"…): thử bỏ "s" số nhiều, không được thì coi như không đơn vị
        f, dim = unit_info(unit.strip()[:-1]) if unit.strip().lower().endswith("s") else (1, "")
        dim = "" if dim.startswith("?") else dim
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
                bits_in = [m.group().replace(" ", "") for m in bit_strings(t, lenient=True)]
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
