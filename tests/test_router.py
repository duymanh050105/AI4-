"""Router tính toán / tra cứu: ngưỡng, dự phòng ambiguous, chọn nhánh và trọng tài vùng mập mờ (không cần GPU/vLLM)."""
import time

import numpy as np
import pytest

from agent import aggregator, config, router

OPTS = {"A": "0,83 ms", "B": "1,04 ms", "C": "8,3 ms", "D": "10,4 ms"}
RET = {"context": "thời gian truyền một bit T_B = 1/v", "context_ids": []}


@pytest.fixture(autouse=True)
def fast_clock(monkeypatch):
    monkeypatch.setattr(config, "WATCHDOG_S", 2.0)
    monkeypatch.setattr(config, "HARD_LIMIT_S", 3.0)


@pytest.fixture(autouse=True)
def fresh_router_state(monkeypatch):
    monkeypatch.setattr(router, "_warned", set())
    monkeypatch.setattr(router, "_load_error", None)


def test_route_thresholds():
    assert router.route_of(0.95, 0.3, 0.7) == "calc"
    assert router.route_of(0.7, 0.3, 0.7) == "calc"
    assert router.route_of(0.5, 0.3, 0.7) == "ambiguous"
    assert router.route_of(0.3, 0.3, 0.7) == "lookup"
    assert router.route_of(0.05, 0.3, 0.7) == "lookup"


def test_disabled_falls_back_to_ambiguous(monkeypatch):
    monkeypatch.setenv("AI4I_ROUTER", "0")
    assert router.predict("Tính thời gian truyền 1 byte ở tốc độ 9600 bit/s.", OPTS) == router.FALLBACK


def test_missing_weights_falls_back_to_ambiguous(monkeypatch, caplog):
    monkeypatch.setattr(router, "_weights", lambda: None)
    assert router.predict("CSMA/CD là phương pháp gì?", {"A": "truy nhập ngẫu nhiên", "B": "token"}) == router.FALLBACK
    assert "router.npz" in caplog.text            # không còn im lặng


def test_encoder_error_falls_back_to_ambiguous(monkeypatch, caplog):
    monkeypatch.setattr(router, "_weights", lambda: (np.zeros(4, np.float32), 0.0))
    monkeypatch.setattr(router, "encode", lambda texts: (_ for _ in ()).throw(RuntimeError("hết VRAM")))
    assert router.predict("Tính 1/9600 s", OPTS) == router.FALLBACK
    assert "hết VRAM" in caplog.text
    # chấm từng phương án: mọi phương án ở đúng ngưỡng kiểm bằng mã
    assert router.p_calc_options("Tính 1/9600 s", OPTS) == {k: config.OPT_CALC_MIN for k in OPTS}


def test_probability_from_weights(monkeypatch):
    monkeypatch.setattr(router, "_weights", lambda: (np.array([2.0, 0.0], np.float32), 0.0))
    monkeypatch.setattr(router, "encode", lambda texts: np.array([[1.0, 0.0]]))
    r = router.predict("đề", OPTS)
    assert r["source"] == "router" and r["p_calc"] == pytest.approx(1 / (1 + np.exp(-2)), abs=1e-4)
    assert r["route"] == "calc"


def test_choose_branch_with_route():
    cb = aggregator.choose_branch
    assert cb("single", True, "Tính thời gian", "ambiguous") == "ambiguous"
    assert cb("multi", True, "Những kết quả nào đúng?", "ambiguous") == "judge"
    assert cb("tf", True, "8 byte có độ dài 64 bit", "ambiguous") == "calc"        # trọng tài đúng/sai sẵn có
    assert cb("single", True, "Phát biểu nào sau đây KHÔNG đúng?", "ambiguous") == "judge"
    assert cb("single", True, "Tính thời gian", "calc") == "calc"
    assert cb("single", False, "CSMA/CD là gì", "lookup") == "lookup"
    assert cb("single", True, "Tính thời gian") == "calc"                            # không có route: như cũ


def _fakes(monkeypatch, calc_res, lk_main, lk_fb, calc_delay=0.0):
    def calc(stem, options, retrieval, *, thinking=False, n=1, seed=None, timeout=None, **kw):
        time.sleep(calc_delay)
        return dict(calc_res)

    def lookup(stem, options, retrieval, *, thinking=False, n=1, seed=None, timeout=None, **kw):
        return {"answer": lk_fb if seed == 0 else lk_main, "confidence": 0.9}

    monkeypatch.setitem(aggregator.BRANCH_FUNCS, "calc", calc)
    monkeypatch.setattr(aggregator.branches, "lookup", lookup)


def _solve():
    return aggregator.solve("Truyền 1 byte ở 9600 bit/s mất bao lâu?", OPTS, RET, qtype="single", is_calc=True,
                            route="ambiguous", t_start=time.time())


def test_ambiguous_calc_wins_when_it_matches_one_option(monkeypatch):
    _fakes(monkeypatch, {"answer": ["A"], "matched": True, "approx": False, "confidence": 1.0}, ["C"], ["C"])
    r = _solve()
    assert r["branch"] == "ambiguous" and r["answer"] == ["A"] and r["main"]["arbitrated"] == "calc"


def test_ambiguous_lookup_wins_when_calc_did_not_match(monkeypatch):
    # nhánh tính không khớp phương án nào và phải nhờ tra cứu chọn hộ: theo nhánh tra cứu
    _fakes(monkeypatch, {"answer": ["D"], "matched": False, "fallback": {"answer": ["D"]}, "confidence": 0.4},
           ["C"], ["C"])
    r = _solve()
    assert r["answer"] == ["C"] and r["main"]["arbitrated"] == "lookup"


def test_ambiguous_lookup_wins_on_low_agreement_or_approx(monkeypatch):
    _fakes(monkeypatch, {"answer": ["A"], "matched": True, "approx": True, "confidence": 0.8}, ["B"], ["B"])
    assert _solve()["answer"] == ["B"]
    _fakes(monkeypatch, {"answer": ["A"], "matched": True, "approx": False, "confidence": 0.4}, ["B"], ["B"])
    assert _solve()["answer"] == ["B"]


def test_ambiguous_agree(monkeypatch):
    _fakes(monkeypatch, {"answer": ["A"], "matched": True, "approx": False, "confidence": 0.4}, ["A"], ["A"])
    r = _solve()
    assert r["answer"] == ["A"] and r["main"]["arbitrated"] == "agree"


def test_ambiguous_hung_calc_uses_lookup(monkeypatch):
    # nhánh tính treo quá watchdog: trọng tài chỉ còn nhánh tra cứu
    _fakes(monkeypatch, {"answer": ["A"], "matched": True, "confidence": 1.0}, ["C"], ["C"], calc_delay=10)
    t0 = time.time()
    r = _solve()
    assert r["answer"] == ["C"] and time.time() - t0 < 2.6
