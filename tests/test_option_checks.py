"""Câu nhiều đáp án / hỏi phát biểu sai (nhánh judge): kiểm từng phương án có phép tính bằng mã Python, ghép với
phiếu của judge. Không cần vLLM: reasoner.chat và router được thay bằng bản giả."""
import time

import pytest

from agent import aggregator, branches as B, config

RET = {"context": "tài liệu", "context_ids": []}


# ---------------------------------------------------------------- tách phần khẳng định của một phương án
@pytest.mark.parametrize("opt,claim_has,question", [
    ("Khung lớp 2 dài 106 byte", "106 byte", "Khung lớp 2 dài bao nhiêu byte?"),
    ("Tổng số bit trên đường truyền ở lớp 1 là 1378 bit", "1378 bit", "Tổng số bit trên đường truyền ở lớp 1 là bao nhiêu bit?"),
    ("Một lời gọi của trạm chủ (14 bit) chiếm thời gian 84 µs.", "84 µs", "Một lời gọi của trạm chủ (14 bit) chiếm thời gian bao nhiêu µs?"),
    ("31 thời gian bit tương ứng 620 µs.", "620 µs", "31 thời gian bit tương ứng bao nhiêu µs?"),
    # giá trị nhắc lại hai lần vẫn là một giá trị; "ra" trong "kênh ra số" không phải động từ khẳng định
    ("Trạm chủ quản lý được 96 kênh vào số và 96 kênh ra số.", "96 kênh vào số và 96", None),
    # dãy bit: giá trị khẳng định là dãy CUỐI, không phải dãy nguồn
    ("Nhồi bit với n = 5 biến dãy nguồn 0111110111110 thành 011111001111100.", "011111001111100",
     "Nhồi bit với n = 5 biến dãy nguồn 0111110111110 thành dãy bit nào?"),
])
def test_option_claim_and_question(opt, claim_has, question):
    assert claim_has in B.claim_text(opt)
    if question:
        assert B.tf_question(opt) == question


@pytest.mark.parametrize("opt", [
    "AS-i chỉ có một trạm chủ duy nhất.",                                        # lý thuyết, không có số
    "PROFIBUS: các trạm nhận địa chỉ từ 0 đến 126, địa chỉ 127 dành cho gửi đồng loạt.",   # khoảng + nhiều số
    "Khung dài 106 byte nên phải dùng CRC 16 bit.",                             # vừa số vừa lý thuyết: 2 giá trị
])
def test_option_without_single_value_is_left_to_judge(opt):
    assert B.claim_text(opt) is None


def test_candidates_need_router_and_single_value(monkeypatch):
    opts = {"A": "Khung lớp 2 dài 106 byte", "B": "AS-i chỉ có một trạm chủ.", "C": "CAN giới hạn 64 trạm."}
    p = {"A": 0.9, "B": 0.9, "C": 0.1}          # C có số nhưng router cho là tra cứu
    c = B.option_candidates("đề", opts, p)
    assert list(c) == ["A"]
    assert list(B.option_candidates("đề", opts, {"A": None, "B": None, "C": None})) == []


# ---------------------------------------------------------------- mã có thực sự tính không
@pytest.mark.parametrize("code,ok", [
    ("result = 2 + 100 + 2 + 2", True), ("result = crc_encode('111001', '1011')", True),
    ("x = 24\nx *= 4\nresult = x", True), ("result = 64", False), ("x = 96\nresult = x", False),
    ("result = round(96)", False), ("lỗi cú pháp (", False),
])
def test_computes(code, ok):
    assert B.computes(code) is ok


# ---------------------------------------------------------------- so giá trị: số nguyên phải bằng đúng
@pytest.mark.parametrize("v,u,claim,ok", [
    (106, "byte", " 104 byte", False), (106, "byte", " 106 byte", True), (848, "bit", " 106 byte", True),
    (1404, "bit", " 1378 bit", False), (2000, "µs", " 2 ms", True),
    (83.8, "µs", " 84 µs", True), (96.45, "ngày", " khoảng 96 ngày", True),     # số thực: vẫn sai số 2%
])
def test_tf_verdict_integer_counts_exact(v, u, claim, ok):
    assert B.tf_verdict(v, u, claim) is ok


# ---------------------------------------------------------------- bỏ phiếu của một phương án
def _fake_chat(values_codes):
    def chat(msgs, *, schema=None, thinking=False, max_tokens=None, n=1, seed=None, timeout=None):
        return {"choices": [{"parsed": {"cong_thuc": "", "ma_python": code, "don_vi": unit}, "content": "{}"}
                            for code, unit in values_codes[:n]], "latency": 0.0, "usage": {}}
    return chat


def _check(monkeypatch, codes, claim=" 106 byte"):
    monkeypatch.setattr(B.reasoner, "chat", _fake_chat(codes))
    return B.check_option("đề", "Khung dài bao nhiêu byte?", claim, RET, n=len(codes))


def test_check_option_strong_agreement(monkeypatch):
    r = _check(monkeypatch, [("result = 100 + 6", "byte")] * 4 + [("result = 100 + 4", "byte")])
    assert r["verdict"] is True                         # 4/5 đồng thuận


def test_check_option_weak_agreement_defers_to_judge(monkeypatch):
    r = _check(monkeypatch, [("result = 100 + 6", "byte")] * 3 + [("result = 100 + 4", "byte")] * 2)
    assert r["verdict"] is None                         # 3/5 < 80%


def test_check_option_constants_and_errors_are_blank_votes(monkeypatch):
    r = _check(monkeypatch, [("result = 106", "byte")] * 3 + [("result = 1/0", "byte")] + [("result = 100 + 6", "byte")])
    assert r["verdict"] is None                         # chỉ 1 mẫu thực sự tính


def test_check_option_tool_calls_agreeing(monkeypatch):
    r = _check(monkeypatch, [("result = crc_encode('111001', '1011')", "")] * 5, claim=" D = 111001101.")
    assert r["verdict"] is True


def test_check_option_single_tool_call_is_not_enough(monkeypatch):
    # gọi hàm có sẵn cho kết quả tất định NHƯNG tham số do model truyền có thể sai (h03: hamming_distance(x, x))
    r = _check(monkeypatch, [("result = crc_encode('111001', '1011')", "")] + [("result = 111001101", "")] * 4,
               claim=" D = 111001101.")
    assert r["verdict"] is None


def test_check_option_agreement_is_on_value_not_on_verdict(monkeypatch):
    # h13: năm mẫu ra năm giá trị khác nhau, đều khác phát biểu → không phải đồng thuận "sai"
    codes = [(f"result = 100 + {i}", "byte") for i in range(1, 6)]
    assert _check(monkeypatch, codes)["verdict"] is None


def test_check_option_agreeing_on_wrong_value_gives_false(monkeypatch):
    r = _check(monkeypatch, [("result = 100 + 4", "byte")] * 5)
    assert r["verdict"] is False                        # 5/5 cùng ra 104 ≠ 106 (số nguyên phải bằng đúng)


@pytest.mark.parametrize("opt", [
    "Thời gian một bit là 1 µs, tương ứng tốc độ truyền 1 Mbit/s.",           # khẳng định kép
    "Phần dư CRC là R = 011, nên dãy bit gửi đi là D = 1101011.",             # khẳng định kép
    "Nếu chắc chắn phát hiện được k bit lỗi thì khoảng cách Hamming bằng k+1.",  # giá trị ký hiệu
    "Với m = 8 bit dữ liệu, n = 11 bit và p = 10⁻², hiệu suất E ≈ 0,65.",     # 10⁻² không phải dãy bit "10"
])
def test_compound_symbolic_and_power_claims_left_to_judge(opt):
    assert B.claim_text(opt) is None


def test_premise_with_co_is_not_compound():
    assert B.claim_text("Mã có HD = 4 phát hiện chắc chắn được 4 bit lỗi.") == " 4 bit lỗi."


def test_scale_words():
    assert B.tf_verdict(2400, "triệu đồng", " khoảng 2,4 tỷ đồng.") is True
    assert B.tf_verdict(2400, "triệu đồng", " khoảng 480 triệu đồng.") is False


# ---------------------------------------------------------------- ghép với judge
JUDGE = {"answer": ["B", "C"], "judgements": {"A": 0.2, "B": 0.6, "C": 1.0, "D": 0.0}, "asks_false": False,
         "confidence": 0.7}
OPTS = {"A": "a", "B": "b", "C": "c", "D": "d"}


def test_apply_overrides_only_verified_options():
    r = B.apply_option_checks(JUDGE, {"A": {"verdict": True}, "B": {"verdict": None}, "D": {"verdict": False}},
                              OPTS, "Những phát biểu nào đúng?")
    assert r["answer"] == ["A", "B", "C"]               # A sửa theo mã; B (mã không chắc) giữ phiếu judge
    assert r["judge_answer"] == ["B", "C"] and r["option_overrides"] == {"A": True, "D": False}


def test_apply_inverts_when_question_asks_false_statements():
    j = dict(JUDGE, asks_false=True)                    # judgements đã là "được chọn" (= phát biểu sai)
    r = B.apply_option_checks(j, {"C": {"verdict": True}}, OPTS, "Những phát biểu nào KHÔNG đúng?")
    assert "C" not in r["answer"]                       # C đúng theo mã → không phải phát biểu sai


def test_apply_respects_count_for_single_negated():
    j = dict(JUDGE, asks_false=True, answer=["C"])
    r = B.apply_option_checks(j, {"C": {"verdict": True}}, OPTS, "Phát biểu nào sai?", count=1)
    assert r["answer"] == ["B"]                         # chọn đúng 1 phương án nhiều phiếu nhất còn lại


def test_apply_without_verdicts_keeps_judge():
    assert B.apply_option_checks(JUDGE, {"A": {"verdict": None}}, OPTS, "đề") is JUDGE
    assert B.apply_option_checks(JUDGE, {}, OPTS, "đề") is JUDGE
    assert B.apply_option_checks(None, {"A": {"verdict": True}}, OPTS, "đề") is None


# ---------------------------------------------------------------- trong aggregator: song song, không làm chậm/hỏng
@pytest.fixture
def fast_clock(monkeypatch):
    monkeypatch.setattr(config, "WATCHDOG_S", 2.0)
    monkeypatch.setattr(config, "HARD_LIMIT_S", 3.0)


def _judge(stem, options, retrieval, **kw):
    return dict(JUDGE)


def _solve(monkeypatch, checks_fn):
    monkeypatch.setitem(aggregator.BRANCH_FUNCS, "judge", _judge)
    monkeypatch.setattr(B, "option_checks", checks_fn)
    t0 = time.time()
    r = aggregator.solve("Những phát biểu nào đúng?", OPTS, RET, qtype="multi", t_start=t0,
                         main_cfg={"thinking": False, "n": 3})
    return r, time.time() - t0


def test_aggregator_merges_option_checks(monkeypatch, fast_clock):
    r, _ = _solve(monkeypatch, lambda *a, **k: {"A": {"verdict": True}})
    assert r["branch"] == "judge" and r["answer"] == ["A", "B", "C"]


def test_aggregator_option_checks_crash_keeps_judge(monkeypatch, fast_clock):
    def boom(*a, **k):
        raise RuntimeError("vLLM lỗi")
    r, _ = _solve(monkeypatch, boom)
    assert r["answer"] == ["B", "C"] and r["source"] == "main"


def test_aggregator_hung_option_checks_keeps_judge_by_watchdog(monkeypatch, fast_clock):
    def slow(*a, **k):
        time.sleep(10)
        return {"A": {"verdict": True}}
    r, dt = _solve(monkeypatch, slow)
    assert r["answer"] == ["B", "C"] and dt < 2.6, dt


def test_aggregator_disabled(monkeypatch, fast_clock):
    monkeypatch.setattr(config, "OPT_CALC", False)
    r, _ = _solve(monkeypatch, lambda *a, **k: {"A": {"verdict": True}})
    assert r["answer"] == ["B", "C"]


@pytest.mark.parametrize("value", [[1, 2, 3], {"a": 1}, [], None, True, "abc"])
def test_tf_verdict_odd_values_never_crash(value):
    assert B.tf_verdict(value, "", " 14 bit kiểm lỗi.") is None


def test_tf_verdict_single_element_list():
    assert B.tf_verdict([15], "bit", " 15 bit kiểm lỗi.") is True


def test_instrumental_bang_in_earlier_sentence_is_not_compound():
    # "bảo toàn BẰNG CRC" (= dùng CRC) ở câu trước là giả thiết, không phải khẳng định thứ hai (cv_TC_03)
    s = ("Thông tin nguồn I = 101101 được bảo toàn bằng CRC với đa thức phát G = 1011 (tức x³ + x + 1). "
         "Dãy bit được gửi đi là D = 101101011.")
    assert B.claim_text(s) == " D = 101101011."
