"""Các sửa lỗi gốc: câu đúng/sai có số, ý đề phủ định, đề chép lại phương án."""
from agent import aggregator, branches, parser, pipeline


def test_claim_text_skips_range_and_multi_value():
    assert branches.claim_text("Mạng DeviceNet tối đa 126 trạm, mỗi trạm có MAC-ID trong khoảng 0-125.") is None
    assert branches.claim_text("Địa chỉ trạm có giá trị từ 0 đến 63.") is None
    assert branches.claim_text("Với tốc độ truyền 500 kbit/s, thời gian bit là 2 µs.").strip() == "2 µs."
    assert branches.claim_text("Phần dư CRC của 110101 với đa thức 1011 là 111.") is not None


def test_tf_arbitrate():
    calc = {"answer": ["A"], "confidence": 0.6, "tf_compare": True}
    lk = {"answer": ["B"], "confidence": 1.0}
    assert aggregator._tf_arbitrate(calc, lk)["answer"] == ["B"]                     # tính chưa chắc → tra cứu
    assert aggregator._tf_arbitrate(dict(calc, confidence=1.0), lk)["answer"] == ["A"]  # tính đồng thuận cao
    assert aggregator._tf_arbitrate({"answer": ["A"], "confidence": 1.0}, lk)["answer"] == ["B"]  # không so được
    assert aggregator._tf_arbitrate(calc, dict(lk, answer=["A"]))["arbitrated"] == "agree"
    assert aggregator._tf_arbitrate(None, lk)["answer"] == ["B"]
    assert aggregator._tf_arbitrate(calc, None)["answer"] == ["A"]


def test_negated_trailing_predicate():
    for s in ["Những phát biểu nào sau đây về CSMA/CA là sai?",
              "Phát biểu nào sau đây về bit chẵn lẻ hai chiều là không đúng? (Có thể có nhiều đáp án)",
              "Những phát biểu nào sau đây về PROFIBUS-DP không đúng?",
              "Các nhận định sau đều chính xác, ngoại trừ:"]:
        assert parser.is_negated(s), s
    for s in ["Phương pháp nào sau đây phát hiện được bit sai?",
              "Những phương pháp nào chắc chắn phát hiện được mọi lỗi 1 bit sai trong một bức điện?",
              "Phát biểu nào sau đây đúng về các trạm không phải trạm chủ?"]:
        assert not parser.is_negated(s), s


def test_negated_single_goes_to_judge():
    assert aggregator.choose_branch("single", False, "Phát biểu nào sau đây KHÔNG đúng về RS-485?") == "judge"
    assert aggregator.choose_branch("single", False, "Phát biểu nào sau đây đúng về RS-485?") == "lookup"
    assert aggregator.choose_branch("single", True, "Kết quả nào sau đây KHÔNG đúng?") == "calc"
    assert aggregator.choose_branch("tf", False, "Phát biểu sau là SAI.") == "lookup"


def test_stem_same_whether_options_given_or_not():
    raw = "Câu 1. (Chọn 1 đáp án) Phát biểu nào đúng?\nA. Một\nB. Hai\nC. Ba\nD. Bốn"
    a = pipeline.normalize_item({"question": raw, "options": {"A": "Một", "B": "Hai", "C": "Ba", "D": "Bốn"}})
    b = pipeline.normalize_item({"question": raw})
    assert a["stem"] == b["stem"] and "Bốn" not in a["stem"]
    c = pipeline.normalize_item({"question": raw, "options": {"A": "X", "B": "Y"}})   # không khớp: giữ nguyên đề
    assert "Bốn" in c["stem"] and c["options"] == {"A": "X", "B": "Y"}



def test_judge_negated_hides_negation_and_inverts_in_code(monkeypatch):
    """Đề hỏi phương án SAI: mô hình chỉ thấy đề trung tính, chấm đúng/sai từng phương án; mã chọn các phương án sai."""
    from agent import branches, reasoner
    seen = {}

    def fake_chat(msgs, **kw):
        seen["user"] = msgs[-1]["content"]
        p = {"de_hoi": "phat_bieu_dung", "A": {"bang_chung": "", "dung": True}, "B": {"bang_chung": "", "dung": False},
             "C": {"bang_chung": "", "dung": True}, "D": {"bang_chung": "", "dung": False}}
        return {"choices": [{"parsed": p}] * 3, "latency": 0.0, "usage": {}}

    monkeypatch.setattr(reasoner, "chat", fake_chat)
    opts = {"A": "a", "B": "b", "C": "c", "D": "d"}
    r = branches.judge("(Chọn 2 phương án) Những nhận định nào sau đây SAI?", opts, {"context": ""})
    assert "SAI" not in seen["user"] and "nào sau đây đúng?" in seen["user"]
    assert "Chọn 2" not in seen["user"] and "có đúng 2" not in seen["user"]
    assert r["asks_false"] is True and r["answer"] == ["B", "D"]
