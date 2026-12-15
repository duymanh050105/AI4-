"""Bước 8: nhánh tra cứu. Phần logic không cần server; phần gọi model tự bỏ qua nếu vLLM chưa chạy."""
import pytest

from agent import branches, data, prompts, reasoner

L = ["A", "B", "C", "D"]


# ---------------------------------------------------------------- schema / prompt
def test_lookup_schema_order_and_enums():
    s = branches.lookup_schema(L, ["c0128", "c0129"], multi=False)
    assert list(s["properties"]) == ["ma_trich_doan", "bang_chung", "giai_thich", "dap_an"]
    assert s["properties"]["ma_trich_doan"]["enum"] == ["c0128", "c0129", "khong_co"]
    assert s["properties"]["dap_an"]["enum"] == L
    m = branches.lookup_schema(L, ["c0128"], multi=True)
    assert m["properties"]["dap_an"]["type"] == "array"


def test_prompt_mentions_errata_rule_and_kind():
    assert "[Ghi chú]" in prompts.SYSTEM_LOOKUP and "ưu tiên cách ghi trong sách" in prompts.SYSTEM_LOOKUP
    u = prompts.lookup_user("CTX", "Hỏi?", {"A": "x", "B": "y"}, multi=True)
    assert u.index("CTX") < u.index("Hỏi?") < u.index("A. x") and "NHIỀU" in u


# ---------------------------------------------------------------- bằng chứng
def test_evidence_verbatim_and_normalized():
    text = data.prompt_field(data.get_chunk("c0128"))
    quote = "Token là một bức điện ngắn không mang dữ liệu"
    assert quote in text
    assert branches.evidence_score(quote, "c0128", ["c0128"]) == 1.0
    # khác hoa thường, khoảng trắng, dấu nháy vẫn khớp
    assert branches.evidence_score("  TOKEN là một  bức điện ngắn \"không mang dữ liệu\". ", "c0128", ["c0128"]) == 1.0


def test_evidence_found_in_other_context_chunk():
    quote = "Token là một bức điện ngắn không mang dữ liệu"
    assert branches.evidence_score(quote, "c0001", ["c0001", "c0128"]) == 1.0


def test_evidence_fabricated_scores_low():
    s = branches.evidence_score("Token Ring luôn dùng cáp quang tốc độ 100 Gbit/s cho mọi trạm", "c0128", ["c0128"])
    assert s < branches.EVIDENCE_MIN_MATCH


def test_evidence_too_short():
    assert branches.evidence_score("có", "c0128", ["c0128"]) == 0.0


# ---------------------------------------------------------------- bỏ phiếu
def test_vote_single():
    assert branches.vote([["B"], ["B"], ["C"]], L, multi=False) == (["B"], 2 / 3)
    assert branches.vote([[], ["C"]], L, multi=False) == (["C"], 1.0)
    assert branches.vote([[], []], L, multi=False) == ([], 0.0)


def test_vote_multi_per_option():
    ans, agree = branches.vote([["A", "B"], ["A", "B"], ["A"], ["A", "B", "D"]], L, multi=True)
    assert ans == ["A", "B"] and agree == 0.5


def test_vote_multi_never_empty():
    ans, _ = branches.vote([["A"], ["B"], ["C"]], L, multi=True)
    assert len(ans) == 1


# ---------------------------------------------------------------- gọi model thật
server = pytest.mark.skipif(not reasoner.server_ready(), reason="vLLM chưa chạy")


@server
def test_lookup_end_to_end_token_passing():
    from agent.retrieval import get_retriever

    stem = "Trong phương pháp Token Passing, token là gì?"
    opts = {"A": "Một bức điện ngắn không mang dữ liệu, dùng như chìa khóa truy nhập bus",
            "B": "Mã căn cước của thông báo", "C": "Một khe thời gian cố định", "D": "Tín hiệu báo xung đột"}
    r = branches.lookup(stem, opts, get_retriever().retrieve(stem, opts), n=1, seed=0)
    assert r["answer"] == ["A"]
    assert r["grounded"] and r["confidence"] > 0.9
    assert r["samples"][0]["chunk"].startswith("c")


def test_weighted_vote_prefers_tool_calls():
    hand = {"answer": ["A"], "approx": [], "code": "d='1001101'; p='0' if d.count('1')%2 else '1'; r=d+p"}
    tool = {"answer": ["B"], "approx": [], "code": "result = parity('1001101', even=True)"}
    assert branches._weighted_vote([hand, tool], "answer")[0] == ["B"]
    assert branches._weighted_vote([tool, hand], "answer")[0] == ["B"]          # không phụ thuộc thứ tự
    assert branches._weighted_vote([hand, hand, tool], "answer")[0] == ["A"]    # 2 phiếu > 1,5
    assert branches._weighted_vote([{"answer": [], "approx": [], "code": ""}], "answer") == ([], 0.0)


# ---------------------------------------------------------------- câu đúng/sai có tính toán

def test_tf_letters():
    assert branches.tf_letters({"A": "Đúng", "B": "Sai"}) == ("A", "B")
    assert branches.tf_letters({"A": "Sai", "B": "Đúng."}) == ("B", "A")
    assert branches.tf_letters({"A": "2 V", "B": "4 V"}) is None


@pytest.mark.parametrize("stem,value,unit,expected", [
    ("Tần số nhịp 1 MHz, mỗi nhịp 2 bit thì tốc độ bit là 2 Mbit/s.", 2e6, "bit/s", True),   # đổi đơn vị
    ("Với tốc độ 500 kbit/s, thời gian bit là 20 µs.", 2e-6, "s", False),
    ("Mã có HD = 4 phát hiện chắc chắn được 4 bit lỗi.", 3, "bit", False),   # số 4 ở đầu vào không bị lấy nhầm
    ("Dãy 1001101 thêm parity chẵn thì chuỗi gửi đi là 10011011.", "10011010", "", False),
    ("Phần dư CRC của 110101 với đa thức phát 1011 là 111.", "111", "", True),
    ("Để phân biệt 16 màu cần 4 bit.", 4.0, "bit", True),
])
def test_tf_verdict(stem, value, unit, expected):
    claim = branches.claim_text(stem)
    assert claim is not None
    assert branches.tf_verdict(value, unit, claim) is expected


def test_tf_verdict_ignores_non_numeric_results():
    assert branches.claim_text("CAN là giao thức đa chủ.") is None
    assert branches.tf_verdict("A", "", " 2 Mbit/s.") is None     # mã tự trả chữ cái: bỏ qua


def test_tf_calc_vote():
    s = lambda v, u="bit/s", ok=True: {"ok": ok, "value": v, "unit": u, "code": "result = x"}
    stem = "Tần số nhịp 1 MHz, mỗi nhịp 2 bit thì tốc độ bit là 2 Mbit/s."
    ans, conf, n = branches.tf_calc_vote(stem, [s(2e6), s(2e6), s(2.0, "Mbit/s"), s("A", ""), s(None, ok=False)],
                                         ("A", "B"))
    assert ans == ["A"] and n == 3 and conf == pytest.approx(3 / 5)
    assert branches.tf_calc_vote(stem, [s(4e6), s(4e6), s(2e6)], ("A", "B"))[0] == ["B"]
    assert branches.tf_calc_vote("CAN là giao thức đa chủ.", [s(1)], ("A", "B")) is None


def test_tf_calc_vote_prefers_tool_samples():
    """t11: 3 mẫu tự viết mã nhồi bit sai, 2 mẫu gọi bit_stuff đúng → chỉ tính phiếu mẫu dùng hàm."""
    stem = "Chuỗi 0111111 sau khi nhồi bit (chèn 0 sau năm bit 1 liên tiếp) là 01111101."
    hand = {"ok": True, "value": "00111111", "unit": "", "code": "result = '0' + '0111111'"}
    tool = {"ok": True, "value": "01111101", "unit": "", "code": "result = bit_stuff('0111111', 5)"}
    ans, conf, n = branches.tf_calc_vote(stem, [hand, hand, hand, tool, tool], ("A", "B"))
    assert ans == ["A"] and n == 2


@pytest.mark.parametrize("stem,expected", [
    ("Với tần số nhịp 1 MHz và mỗi nhịp truyền 2 bit thì tốc độ bit là 2 Mbit/s.",
     "Với tần số nhịp 1 MHz và mỗi nhịp truyền 2 bit thì tốc độ bit là bao nhiêu Mbit/s?"),
    ("Mã có HD = 4 phát hiện chắc chắn được 4 bit lỗi.", "Mã có HD = 4 phát hiện chắc chắn được bao nhiêu bit lỗi?"),
    ("Chuỗi 0111111 sau khi nhồi bit là 01111101.", "Chuỗi 0111111 sau khi nhồi bit là dãy bit nào?"),
    ("CAN là giao thức đa chủ.", None),
])
def test_tf_question_hides_claimed_value(stem, expected):
    assert branches.tf_question(stem) == expected


@pytest.mark.parametrize("text,ans,expected", [
    ("Trích đoạn c0310 nêu vai trò bộ lặp. Các phương án khác mô tả router, gateway.", ["B"],
     "Trích đoạn c0310 nêu vai trò bộ lặp."),
    ("CAN dùng CSMA/CA. Phương án A (CSMA/CD) dùng cho Ethernet.", ["B"], "CAN dùng CSMA/CA."),
    ("Phương án B đúng theo c0408. Phương án A sai.", ["B"], "Phương án B đúng theo c0408."),
    ("Các phương án khác sai.", ["A"], "Các phương án khác sai."),
    ("Xung đột ở gần trạm C.} }<|end_of_text|> {tag}<|start_header_id|>assistant", ["B"], "Xung đột ở gần trạm C."),
])
def test_trim_explain(text, ans, expected):
    assert branches.trim_explain(text, ans) == expected


def test_ground_sample_drops_fabricated_quote_and_fixes_evidence():
    cs = branches.data.load_chunks()
    real = "Bit 1 được mã hóa bằng sườn lên, bit 0 bằng sườn xuống của xung ở giữa chu kỳ bit T"
    cid = next(c for c, v in cs.items() if real.lower() in branches._norm(branches.data.prompt_field(v)))
    fake = real.replace("sườn lên", "sườn @").replace("sườn xuống", "sườn lên").replace("sườn @", "sườn xuống")
    s = {"answer": ["B"], "chunk": cid, "evidence": fake + ".", "evidence_score": 0.5,
         "explain": f"Trích đoạn {cid} khẳng định: '{fake}'. Vậy chọn B."}
    branches.ground_sample(s, {"B": "sườn lên của xung ở giữa chu kỳ bit"}, [cid])
    assert "sườn lên, bit 0 bằng sườn xuống" in s["evidence"]
    assert fake not in s["explain"] and s["explain"].startswith(f"Theo trích đoạn {cid}:")
    # bằng chứng đúng nguyên văn nhưng giải thích trích sai → chỉ bỏ câu trích sai
    s = {"answer": ["B"], "chunk": cid, "evidence": real, "evidence_score": 1.0,
         "explain": f"Trích đoạn {cid} khẳng định: '{fake}'. Vậy chọn B."}
    branches.ground_sample(s, {"B": "sườn lên"}, [cid])
    assert s["explain"] == "Vậy chọn B."


# --- mẫu tính phải dùng đúng số liệu đề cho (pi15: đề 10 Mbit/s, 3/5 mẫu viết v = 1e6)
def test_given_quantities_rate_length_only():
    from agent import branches
    g = branches.given_quantities("Khe thời gian (512 thời gian bit) của Ethernet 10 Mbit/s là bao nhiêu?")
    assert g == [(10.0, 1e7)]                     # 512 bit là số đếm, không kiểm
    g = branches.given_quantities("Cáp dài 2,5 km, tốc độ lan truyền 2·10⁸ m/s, tốc độ 9600 bit/s?")
    assert (2.5, 2500.0) in g and (9600.0, 9600.0) in g


def test_uses_givens():
    from agent import branches
    g = [(10.0, 1e7)]
    assert branches.uses_givens("v = 10e6; result = 512 / v", g)
    assert branches.uses_givens("v = 10 * 1e6; result = 512 / v", g)
    assert branches.uses_givens("v = 10_000_000\nresult = 512 / v", g)
    assert not branches.uses_givens("v = 1e6; t = 1 / v; result = 512 * t", g)
    assert branches.uses_givens("không phải mã python (", g)   # không phân tích được: không loại


def test_calc_drops_samples_with_wrong_givens(monkeypatch):
    from agent import branches
    opts = {"A": "6,4 µs", "B": "51,2 µs", "C": "5,12 µs", "D": "512 µs"}
    codes = ["v = 10e6\nresult = 512 / v * 1e6", "v = 10e6\nresult = 512 / v * 1e6",
             "v = 1e6\nresult = 512 / v * 1e6", "v = 1e6\nresult = 512 / v * 1e6", "v = 1e6\nresult = 512 / v * 1e6"]
    choices = [{"parsed": {"cong_thuc": "", "ma_python": c, "don_vi": "µs"}, "content": "{}"} for c in codes]
    monkeypatch.setattr(branches.reasoner, "chat", lambda *a, **k: {"choices": choices})
    stem = "Khe thời gian (512 thời gian bit) của Ethernet 10 Mbit/s là bao nhiêu?"
    r = branches.calc(stem, opts, {"context": ""}, n=5)
    assert r["answer"] == ["B"] and r["givens_dropped"] == 3
    assert r["confidence"] == 0.4    # 2/5 mẫu: độ tin cậy vẫn phản ánh việc nhiều mẫu sai


def test_calc_keeps_all_when_no_sample_uses_givens(monkeypatch):
    from agent import branches
    opts = {"A": "6,4 µs", "B": "51,2 µs", "C": "5,12 µs", "D": "512 µs"}
    choices = [{"parsed": {"cong_thuc": "", "ma_python": "v = 1e6\nresult = 512 / v * 1e6", "don_vi": "µs"},
                "content": "{}"}] * 3
    monkeypatch.setattr(branches.reasoner, "chat", lambda *a, **k: {"choices": choices})
    r = branches.calc("Khe thời gian (512 thời gian bit) của Ethernet 10 Mbit/s là bao nhiêu?", opts, {"context": ""}, n=3)
    assert r["answer"] == ["D"] and r["givens_dropped"] == 0
