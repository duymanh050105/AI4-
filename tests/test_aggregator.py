"""Bước 10: aggregator + watchdog, dùng nhánh giả (không cần vLLM). Mốc thời gian được thu nhỏ để test nhanh:
WATCHDOG 70 s → 2 s, HARD_LIMIT 85 s → 3 s; "treo 100 s" → treo 10 s."""
import time

import pytest

from agent import aggregator, config, pipeline

OPTS = {"A": "token", "B": "csma", "C": "tdma", "D": "polling"}
RET = {"context": "phương pháp csma/cd phát hiện xung đột", "context_ids": []}


@pytest.fixture(autouse=True)
def fast_clock(monkeypatch):
    monkeypatch.setattr(config, "WATCHDOG_S", 2.0)
    monkeypatch.setattr(config, "HARD_LIMIT_S", 3.0)


def fake(answer_main, answer_fb, main_delay=0.0, fb_delay=0.0, main_exc=None, fb_exc=None):
    def fn(stem, options, retrieval, *, thinking=False, n=1, seed=None, timeout=None, **kw):
        is_fb = n == 1 and not thinking and seed == 0
        time.sleep(fb_delay if is_fb else main_delay)
        exc = fb_exc if is_fb else main_exc
        if exc:
            raise exc
        return {"answer": answer_fb if is_fb else answer_main, "confidence": 0.9}
    return fn


def run(monkeypatch, fn, branch="lookup"):
    monkeypatch.setitem(aggregator.BRANCH_FUNCS, branch, fn)
    t0 = time.time()
    r = aggregator.solve("đề", OPTS, RET, t_start=t0, main_cfg={"thinking": False, "n": 3})
    return r, time.time() - t0


def test_main_wins_and_agreement_bonus(monkeypatch):
    r, dt = run(monkeypatch, fake(["B"], ["B"]))
    assert r["answer"] == ["B"] and r["source"] == "main" and dt < 1.5
    assert r["confidence"] == 1.0          # 0,9 + 0,1 khi hai luồng đồng ý


def test_hung_main_returns_fallback_before_watchdog_plus_margin(monkeypatch):
    r, dt = run(monkeypatch, fake(["B"], ["C"], main_delay=10))
    assert r["source"] == "fallback" and r["answer"] == ["C"]
    assert 1.9 < dt < 2.6, dt              # trả ngay sau watchdog, không chờ luồng chính
    assert r["confidence"] == pytest.approx(0.72)


def test_both_hung_returns_heuristic_by_hard_limit(monkeypatch):
    r, dt = run(monkeypatch, fake(["B"], ["C"], main_delay=10, fb_delay=10))
    assert r["source"] == "heuristic" and r["answer"] == ["B"]   # "csma" có trong ngữ cảnh
    assert dt < 3.6, dt


def test_main_crash_uses_fallback(monkeypatch):
    r, _ = run(monkeypatch, fake(["B"], ["D"], main_exc=RuntimeError("JSON hỏng")))
    assert r["source"] == "fallback" and r["answer"] == ["D"] and r["errors"]


def test_everything_crashes_still_answers(monkeypatch):
    r, _ = run(monkeypatch, fake(["B"], ["D"], main_exc=ValueError("x"), fb_exc=ValueError("y")))
    assert r["source"] == "heuristic" and r["answer"] in (["A"], ["B"], ["C"], ["D"])


def test_empty_answer_treated_as_failure(monkeypatch):
    r, _ = run(monkeypatch, fake([], ["A"]))
    assert r["source"] == "fallback" and r["answer"] == ["A"]


def test_single_question_truncated_to_one_letter(monkeypatch):
    r, _ = run(monkeypatch, fake(["B", "C"], ["B"]))
    assert r["answer"] == ["B"]


def test_multi_keeps_all_letters(monkeypatch):
    monkeypatch.setitem(aggregator.BRANCH_FUNCS, "judge", fake(["A", "C"], ["A"]))
    r = aggregator.solve("Chọn các phương án đúng", OPTS, RET, qtype="multi", main_cfg={"n": 3})
    assert r["branch"] == "judge" and r["answer"] == ["A", "C"]


def test_choose_branch():
    assert aggregator.choose_branch("single", True) == "calc"
    assert aggregator.choose_branch("multi", False) == "judge"
    assert aggregator.choose_branch("multi", True) == "judge"
    assert aggregator.choose_branch("tf", False) == "lookup"


# ---------------------------------------------------------------- chuẩn hoá đầu vào của pipeline
def test_normalize_item_variants():
    a = pipeline.normalize_item({"id": 1, "question": "CAN dùng truy nhập nào?", "options": ["CSMA/CD", "CSMA/CA"]})
    assert a["options"] == {"A": "CSMA/CD", "B": "CSMA/CA"} and a["stem"] == "CAN dùng truy nhập nào?"
    b = pipeline.normalize_item("CAN dùng truy nhập nào? A. CSMA/CD B. CSMA/CA C. TDMA")
    assert b["options"] == {"A": "CSMA/CD", "B": "CSMA/CA", "C": "TDMA"}
    c = pipeline.normalize_item({"question": "Phát biểu sau đúng hay sai: CAN dùng CSMA/CA."})
    assert c["type"] == "tf" and c["options"] == {"A": "Đúng", "B": "Sai"}
    d = pipeline.normalize_item({"question": "Chọn?", "options": {"a": "x", "b": "y"}, "type": "multi"})
    assert d["type"] == "multi" and list(d["options"]) == ["A", "B"]
