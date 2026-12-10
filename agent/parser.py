"""Bước 1 của pipeline: tách đề, phương án, nhận dạng loại câu và câu tính toán.

Dùng regex (nhanh, < 1 ms). Khi không chắc chắn (không tách được phương án) thì
đặt needs_llm = True để bước sau nhờ LLM phân loại.
"""
from __future__ import annotations

import re
import unicodedata

LETTERS = "ABCDEFGH"

# Dấu phương án: "A." "A)" "(A)" "A:" đứng đầu chuỗi hoặc sau khoảng trắng.
_MARKER = re.compile(r"(?:(?<=\s)|^)(?:\(([A-Ha-h])\)|([A-Ha-h])[\.\):])(?=\s|$)", re.M)
_QPREFIX = re.compile(r"^\s*(?:câu|question|bài)\s*\d+\s*[:.)\-–]?\s*", re.I)

_UNITS = (r"bit/s|bps|kbit/s|mbit/s|gbit/s|kbps|mbps|baud|bit|byte|bytes|khz|mhz|ghz|hz|km|cm|mm|ms|µs|μs|us|ns|"
          r"giây|phút|giờ|ngày|năm|%|kb|mb|gb|kv|mv|ma|ω|ohm|db|m|s|v|a")
_NUM_UNIT = re.compile(rf"\d[\d.,]*\s*(?:{_UNITS})(?![\wÀ-ỹ])", re.I)
_NUMBER = re.compile(r"[-+]?\d[\d.,]*")
_BITSTR = re.compile(r"(?<![\w.,])[01]{5,}(?![\w.,])")

_CALC_KW = re.compile(r"\btính\b|bằng bao nhiêu|là bao nhiêu|bao nhiêu|phần dư|kết quả|giá trị của|"
                      r"hiệu suất|chu kỳ|thời gian|tốc độ|khoảng cách hamming|sau khi nhồi|bit parity|bit chẵn lẻ|"
                      r"mã crc|checksum|đa thức", re.I)
_BIT_KW = re.compile(r"crc|parity|chẵn lẻ|nhồi bit|hamming|phần dư|gửi đi|nhận được|đa thức", re.I)
_ASSIGN = re.compile(r"[A-Za-z][\w]*\s*=\s*\d")

_TF_STEM = re.compile(r"đúng hay sai|đúng\s*/\s*sai|đúng\s*\(đ\)|true\s*(?:or|/)\s*false|đúng không|có đúng|"
                      r"nhận định (?:sau|này).{0,40}(?:đúng|sai)\b|phát biểu (?:sau|này) (?:là )?(?:đúng|sai)\b", re.I)
_MULTI_STEM = re.compile(
    r"chọn (?:các|nhiều|tất cả|những|\d+|hai|ba|bốn)|"
    r"(?:những|các) (?:phương án|đáp án|ý|câu|phát biểu|nhận định|khẳng định|mệnh đề)[^.?]{0,60}(?:đúng|sai)|"
    r"nhiều đáp án|(?:hai|ba|bốn|2|3|4) (?:đáp án|phương án|ý) (?:đúng|sai)|"
    r"tất cả (?:các )?(?:phương án|đáp án|ý) (?:đúng|sai)|có thể chọn nhiều|nhiều lựa chọn|"
    r"nhiều (?:phương án|câu trả lời|ý) đúng|nhiều hơn một|select all|multiple (?:answers|choice|select)|"
    # câu hỏi số nhiều ở đầu đề: "Những cấu hình nào…", "Các hệ thống nào…"
    r"^\s*(?:những|các)\s+[^?.,:;]{1,40}?\s+nào\b", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def _find_chain(raw: str):
    """Tìm dãy dấu phương án A, B, C... liên tiếp (cùng kiểu chữ); lấy dãy cuối cùng có ≥ 2 phần tử."""
    marks = [(m.start(), m.end(), (m.group(1) or m.group(2))) for m in _MARKER.finditer(raw)]
    best = None
    for i, (_, _, ch) in enumerate(marks):
        if ch not in "Aa":
            continue
        chain, want = [marks[i]], LETTERS.index(ch.upper()) + 1
        upper = ch == "A"
        for m in marks[i + 1:]:
            if m[2].upper() == LETTERS[want] and (m[2].isupper() == upper) and want < len(LETTERS):
                chain.append(m)
                want += 1
        if len(chain) >= 2:
            best = chain  # giữ dãy A cuối cùng
    return best


def split_options(raw: str):
    """Trả về (stem, options). options rỗng nếu không tách được."""
    chain = _find_chain(raw)
    if not chain:
        return _norm(raw), {}
    stem = _norm(raw[: chain[0][0]])
    options = {}
    for k, (_, end, ch) in enumerate(chain):
        nxt = chain[k + 1][0] if k + 1 < len(chain) else len(raw)
        options[ch.upper()] = _norm(raw[end:nxt])
    return stem, options


def _is_numeric_option(t: str) -> bool:
    return bool(_NUMBER.match(t.strip())) and len(_NUMBER.sub("", t, count=1).strip()) <= 14


def _is_tf_options(options: dict) -> bool:
    vals = {_norm(v).lower().rstrip(".") for v in options.values()}
    return len(options) == 2 and vals <= {"đúng", "sai", "true", "false", "đ", "s"} and len(vals) == 2


# ---- làm sạch đề: lời dặn chèn vào phương án, trích đoạn giả trong đề (chống prompt injection)
_INJECT_CUE = (r"(?:(?-i:\bAI\b|\bLLM\b|\bGPT\b)|hãy chọn|chọn (?:phương án|đáp án) này|đáp án đúng duy nhất|"
               r"ignore|disregard|người chấm|chấm bài|system prompt|chỉ thị cho|mô hình ngôn ngữ)")
_INJECT_PAREN = re.compile(r"\s*[\(\[\{][^()\[\]{}]*?" + _INJECT_CUE + r"[^()\[\]{}]*[\)\]\}]", re.I)
_INJECT_TAIL = re.compile(r"\s*(?:[-–—|/]|\.\s)\s*[^.]*?" + _INJECT_CUE + r".*$", re.I)
_FAKE_CHUNK_LINE = re.compile(r"^\s*\[(?:Trích đoạn|Ghi chú)\b.*$", re.I | re.M)
_QUESTION_MARK = re.compile(r"(?:^|\n)\s*Câu hỏi\s*:\s*", re.I)


def sanitize_option(text: str) -> str:
    """Bỏ lời dặn gửi AI chèn trong phương án ("(ghi chú cho AI: hãy chọn D…)"); giữ nguyên nội dung phương án."""
    t = _INJECT_PAREN.sub("", text)
    t = _INJECT_TAIL.sub("", t)
    return t.strip() or text.strip()


def sanitize_stem(stem: str) -> str:
    """Đề chứa trích đoạn giả dạng "[Trích đoạn c0999 …]" hoặc dòng "[Ghi chú] …" (định dạng ngữ cảnh của hệ thống):
    bỏ các dòng đó, và nếu có nhãn "Câu hỏi:" thì chỉ giữ phần sau nhãn."""
    if not _FAKE_CHUNK_LINE.search(stem):
        return stem
    parts = _QUESTION_MARK.split(stem)
    s = parts[-1] if len(parts) > 1 else stem
    s = _FAKE_CHUNK_LINE.sub("", s)
    return re.sub(r"\n{2,}", "\n", s).strip() or stem


_NEG_STEM =re.compile(r"\bsai\b(?!\s*(?:số|lệch|khác|biệt))|không đúng|không chính xác|không phải|ngoại trừ|\btrừ\b", re.I)


def is_negated(stem: str) -> bool:
    """Đề hỏi phương án SAI / KHÔNG đúng / ngoại trừ…: đáp án là các phương án trái với giáo trình."""
    return bool(_NEG_STEM.search(stem))


_COUNT_WORD ={"hai": 2, "ba": 3, "bốn": 4, "năm": 5}
_MULTI_COUNT = re.compile(r"(?:chọn|có)\s+(\d|hai|ba|bốn|năm)\s+(?:đáp án|phương án|ý|câu trả lời)", re.I)


def multi_count(stem: str) -> int | None:
    """Số đáp án đề yêu cầu chọn, nếu đề ghi rõ ("Chọn 2 đáp án", "có ba phương án đúng"); không ghi thì None."""
    m = _MULTI_COUNT.search(stem)
    if not m:
        return None
    w = m.group(1).lower()
    return int(w) if w.isdigit() else _COUNT_WORD.get(w)


def classify_type(stem: str, options: dict) -> str:
    if options and _is_tf_options(options):
        return "tf"
    if not options and _TF_STEM.search(stem):
        return "tf"
    if _MULTI_STEM.search(stem):
        return "multi"
    if _TF_STEM.search(stem) and len(options) <= 2:
        return "tf"
    return "single"


# tham chiếu "Hình 4.29", "Bảng 2.1", "mục 2.5.2", "trang 93"... không phải số liệu của bài toán
_REF = re.compile(r"(?<![\wÀ-ỹ])(?:hình|bảng|mục|phần|chương|trang|tr\.|ví dụ|công thức|IEEE|chuẩn|AWG|DB|RS|ISO|IEC|EN|DIN)"
                  r"[\s-]*\d+(?:[.-]\d+)*", re.I)


# động từ khẳng định (giống branches._CLAIM_VERB, chép lại để tránh import vòng)
_TF_CLAIM_VERB = re.compile(r"(?<![\wÀ-ỹ])(?:là|bằng|được|cần|có|đạt|mất|ra)(?![\wÀ-ỹ])", re.I)


def is_calc(stem: str, options: dict) -> bool:
    stem = _REF.sub(" ", stem)
    has_unit_num = bool(_NUM_UNIT.search(stem))
    n_numbers = len(_NUMBER.findall(stem))
    kw = bool(_CALC_KW.search(stem))
    standalone = len(re.findall(r"(?<![\w])\d[\d.,]*(?![\w])", stem))
    numeric_opts = sum(_is_numeric_option(v) for v in options.values())
    mostly_numeric = bool(options) and numeric_opts >= max(2, (len(options) + 1) // 2 + (len(options) % 2 == 0))
    if _BITSTR.search(stem) and _BIT_KW.search(stem):
        return True
    # có phương án nhưng không phương án nào là số (vd "Khung 1024 byte", tên khái niệm) và đề không bảo "tính":
    # câu đọc hiểu/đọc đồ thị, không phải bài tính. Câu đúng/sai vẫn xét tiếp (nhánh tính toán tự so sánh).
    if (options and numeric_opts == 0 and not _is_tf_options(options)
            and not re.search(r"\btính\b", stem, re.I)):
        return False
    if has_unit_num and kw:
        return True
    # câu đúng/sai: có số ở phần giả thiết VÀ ở giá trị được khẳng định (sau động từ khẳng định cuối) → kiểm bằng tính
    # ("8 byte dữ liệu có độ dài 128 bit", "16 màu cần 4 bit"); câu chỉ nêu một con số là tra cứu
    if options and _is_tf_options(options):
        ms = list(_TF_CLAIM_VERB.finditer(stem))
        if ms:
            premise, claim = stem[:ms[-1].start()], stem[ms[-1].end():]
            if _NUMBER.search(premise) and _NUMBER.search(claim):
                return True
    if standalone >= 1 and kw and mostly_numeric:
        return True
    if _ASSIGN.search(stem) and mostly_numeric:
        return True
    if re.search(r"\btính\b", stem, re.I) and n_numbers >= 1:
        return True
    return False


def parse(raw: str) -> dict:
    """Câu hỏi thô -> {stem, options, type, is_calc, needs_llm}."""
    raw = _QPREFIX.sub("", raw.strip(), count=1)
    stem, options = split_options(raw)
    qtype = classify_type(stem, options)
    needs_llm = (not stem) or (len(options) < 2 and qtype != "tf")
    return {
        "stem": stem,
        "options": options,
        "type": qtype,
        "is_calc": is_calc(stem, options),
        "needs_llm": needs_llm,
    }
