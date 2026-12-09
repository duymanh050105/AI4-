"""Sinh cards/glossary.json (viết tắt -> tên đầy đủ) từ sách.

Nguồn: (1) Danh mục thuật ngữ c0601, c0602; (2) cụm "ABC (Full Name)" / "Full Name (ABC)" trong thân sách;
(3) vài mục bổ sung thủ công có dẫn nguồn (MANUAL). Chạy: python cards/build_glossary.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent import data  # noqa: E402

ABBR = r"[A-Z][A-Za-z0-9/+\-]{1,11}"
INDEX_RE = re.compile(rf"^- ({ABBR}) \(([^)]+)\), ", re.M)
A_FULL = re.compile(rf"(?<![\w/\-])({ABBR})\s*\(\s*\*?(?:\1\s*=\s*)?([A-Z][^()*\n]{{5,90}}?)\*?\s*\)")
FULL_A = re.compile(rf"((?:[A-Z][\w\-]*\s+){{1,6}}[A-Za-z\-]+)\s*\(\s*\*?({ABBR})\*?\s*\)")

# Mục bổ sung thủ công: dẫn nguồn chunk để đội rà lại.
MANUAL = {
    "SDN": ("Send Data with No Acknowledge", "c0343"),
    "SDA": ("Send Data with Acknowledge", "c0343"),
    "SRD": ("Send and Request Data with Reply", "c0343"),
    "CSRD": ("Cyclic Send and Request Data with Reply", "c0343"),
    "LAS": ("Link Active Scheduler", "c0510"),
    "VCR": ("Virtual Communication Relationships", "c0516"),
    "DDLM": ("Direct Data Link Mapper", "c0372"),
    "FCS": ("Frame Check Sequence", "c0084"),
    "SAP": ("Service Access Point", "c0366"),
}


def initials_ok(abbr: str, full: str) -> bool:
    letters = [w[0].upper() for w in re.findall(r"[A-Za-z]+", full)]
    it = iter("".join(letters))
    core = re.sub(r"[^A-Z]", "", abbr.upper())
    return len(core) >= 2 and all(ch in it for ch in core)


def build():
    cs = data.load_chunks()
    g = {}
    for cid in ("c0601", "c0602"):
        for abbr, full in INDEX_RE.findall(cs[cid]["text"]):
            if re.fullmatch(ABBR, abbr) and sum(ch.isupper() for ch in abbr) >= 2:
                g.setdefault(abbr, {"full": full.strip(), "source": cid})
    for c in cs.values():
        if c["id"] in ("c0601", "c0602"):
            continue
        for abbr, full in A_FULL.findall(c["text"]):
            full = full.strip(" *")
            if initials_ok(abbr, full):
                g.setdefault(abbr, {"full": full, "source": c["id"]})
        for full, abbr in FULL_A.findall(c["text"]):
            full = full.strip(" *")
            if initials_ok(abbr, full):
                g.setdefault(abbr, {"full": full, "source": c["id"]})
    for abbr, (full, cid) in MANUAL.items():
        g[abbr] = {"full": full, "source": cid}
    return dict(sorted(g.items()))


if __name__ == "__main__":
    g = build()
    (ROOT / "cards" / "glossary.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(g), "mục")
