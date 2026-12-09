"""Kiểm thử bước 4: knowledge card."""
import ast
import json
import re

import pytest

from agent import data
from agent.config import CARDS_DIR
from agent.tools import python_calc

FORMULAS = (CARDS_DIR / "formulas.md").read_text(encoding="utf-8")
CHECK_RE = re.compile(r"^- @check (.+?) => (.+?)(?: ~([0-9.eE+-]+))?\s*$", re.M)
CHECKS = CHECK_RE.findall(FORMULAS)


def test_every_formula_has_a_check():
    parts = re.split(r"^## F\d\d\. ", FORMULAS, flags=re.M)[1:]
    assert len(parts) >= 12
    for p in parts:
        assert CHECK_RE.search(p), p.splitlines()[0]


@pytest.mark.parametrize("expr,expected,rel", CHECKS, ids=[c[0][:50] for c in CHECKS])
def test_formula_example_recomputed(expr, expected, rel):
    r = python_calc(expr)
    assert r["ok"], r
    exp = ast.literal_eval(expected)
    if isinstance(exp, (int, float)):
        assert r["value"] == pytest.approx(exp, rel=float(rel) if rel else 1e-6)
    else:
        assert r["value"] == exp


def sections():
    parts = re.split(r"^## (F\d\d)\. (.+)$", FORMULAS, flags=re.M)
    return [(parts[i], parts[i + 1], parts[i + 2]) for i in range(1, len(parts), 3)]


def test_twelve_plus_formulas_with_required_fields():
    secs = sections()
    assert len(secs) >= 12
    ids = [s[0] for s in secs]
    assert ids == sorted(set(ids))
    for fid, title, body in secs:
        assert "- Nguồn:" in body, fid
        assert "- Từ khóa:" in body, fid
        assert re.search(r"- (Công thức|Quy tắc|Điều kiện|Các bước)", body), fid


def test_formula_source_chunks_exist():
    cs = data.load_chunks()
    cited = set(re.findall(r"\bc\d{4}\b", FORMULAS))
    assert len(cited) >= 15
    assert not [c for c in cited if c not in cs]


def test_formula_source_chunks_actually_contain_formula():
    cs = data.load_chunks()
    must = {"c0040": "T_B", "c0041": "T_S", "c0136": "lv < 100.000.000n", "c0140": "lv < 100.000.000",
            "c0146": "T_{MTBF}", "c0149": "(1-p)^n", "c0168": "110101", "c0172": "01111101",
            "c0245": "log_2", "c0499": "4.95", "c0543": "2evl/cn", "c0544": "0,015625",
            "c0026": "1 kbit = 1024 bit", "c0039": "v = f*n", "c0148": "HD = *k*+1",
            "c0197": "V_{CM} = V_{OS} + V_{NOISE} + V_{GPD}", "c0262": "\\arctan", "c0264": "\\sin\\varphi",
            "c0402": "X^{15} + X^{14} + X^{10}", "c0541": "x^{32}+x^{26}", "c0540": "46 byte"}
    for cid, needle in must.items():
        text = cs[cid]["text"].replace("<u>", "").replace("</u>", "")
        assert needle in text, (cid, needle)


# ---------------------------------------------------------------- glossary


@pytest.fixture(scope="module")
def glossary():
    return json.loads((CARDS_DIR / "glossary.json").read_text(encoding="utf-8"))


def test_glossary_key_terms(glossary):
    expect = {"FDL": "Fieldbus Data Link", "LAS": "Link Active Scheduler", "VCR": "Virtual Communication",
              "DDLM": "Direct Data Link Mapper", "CRC": "Cyclic Redundancy Check", "MTBF": "Mean Time Between Failures",
              "CSMA/CD": "Collision Detection", "CSMA/CA": "Collision Avoidance", "TDMA": "Time Division",
              "FMS": "Fieldbus Message Specification", "OPC": "OLE for Process Control", "UART": "Universal Asynchronous",
              "AS-i": "Actuator Sensor Interface", "CAN": "Controller Area Network", "MMS": "Message Specification"}
    for k, frag in expect.items():
        assert k in glossary, k
        assert frag in glossary[k]["full"], (k, glossary[k])


def test_glossary_integrity(glossary):
    cs = data.load_chunks()
    assert len(glossary) >= 80
    for k, v in glossary.items():
        assert sum(ch.isupper() for ch in k) >= 2, f"{k!r} không phải viết tắt"
        assert v["full"].strip() and v["source"] in cs, k


def test_glossary_sources_mention_abbreviation(glossary):
    cs = data.load_chunks()
    for k, v in glossary.items():
        assert k in cs[v["source"]]["text"], (k, v["source"])


# ---------------------------------------------------------------- tables


@pytest.fixture(scope="module")
def tables():
    return json.loads((CARDS_DIR / "tables.json").read_text(encoding="utf-8"))


WANTED = ["2.2", "2.3", "2.4", "2.5", "2.6", "2.7", "3.1", "3.2", "4.1", "4.2", "4.5", "4.8", "4.9", "4.10", "4.11"]


def test_tables_cover_wanted(tables):
    assert [t["id"] for t in tables] == WANTED


def test_tables_point_to_real_chunks(tables):
    cs = data.load_chunks()
    for t in tables:
        c = cs[t["chunk_id"]]
        assert t["id"] in c["table_ids"], t
        assert f"Bảng {t['id']}:" in c["text"], t
        assert t["title"] and t["keywords"], t
        assert t["page_print"] == c["page_print"][0]


def test_tables_titles_match_book(tables):
    by = {t["id"]: t for t in tables}
    assert "RS-485" in by["2.4"]["title"]
    assert "Modbus" in by["4.8"]["title"]
    assert "FDL" in by["4.2"]["title"]


def test_table_keywords_are_unique_per_table_for_rs_standards(tables):
    by = {t["id"]: t["keywords"] for t in tables}
    assert "RS-232" in by["2.2"] and "RS-232" not in by["2.3"] and "RS-232" not in by["2.4"]
