"""Bước 7: client vLLM. Các test gọi model tự bỏ qua nếu server chưa chạy (serve/start_vllm.sh)."""
import pytest

from agent import reasoner

LETTERS = ["A", "B", "C", "D"]
MCQ = [
    {"role": "system", "content": "Bạn là trợ lý trả lời câu hỏi trắc nghiệm về mạng truyền thông công nghiệp. "
                                  "Trả lời bằng JSON."},
    {"role": "user", "content": "Câu hỏi: Mã CRC dùng để làm gì?\n"
                                "A. Mã hoá dữ liệu để bảo mật\nB. Phát hiện lỗi truyền dẫn\n"
                                "C. Nén dữ liệu\nD. Định tuyến gói tin"},
]


# ---------- không cần server
def test_schema_single():
    s = reasoner.answer_schema(LETTERS)
    assert s["properties"]["dap_an"]["enum"] == LETTERS
    assert s["required"] == ["giai_thich", "dap_an"]


def test_schema_multi():
    s = reasoner.answer_schema(LETTERS, multi=True)
    a = s["properties"]["dap_an"]
    assert a["type"] == "array" and a["items"]["enum"] == LETTERS and a["maxItems"] == 4


def test_normalize_answer():
    assert reasoner.normalize_answer(["C", "A", "C", "Z"], LETTERS) == ["A", "C"]
    assert reasoner.normalize_answer("B", LETTERS) == ["B"]
    assert reasoner.normalize_answer(None, LETTERS) == []


def test_sampling_presets():
    assert reasoner.SAMPLING["thinking"]["temperature"] == 1.0
    assert reasoner.SAMPLING["instruct"]["top_p"] == 0.8


# ---------- cần server
server = pytest.mark.skipif(not reasoner.server_ready(), reason="vLLM chưa chạy")


@server
def test_json_single_no_thinking():
    r = reasoner.chat(MCQ, schema=reasoner.answer_schema(LETTERS), max_tokens=300, seed=0)
    ch = r["choices"][0]
    assert ch["parsed"] is not None, ch["content"]
    assert ch["parsed"]["dap_an"] in LETTERS
    assert ch["parsed"]["dap_an"] == "B"
    assert ch["reasoning"] == ""


@server
def test_json_multi_n_samples():
    r = reasoner.chat(MCQ, schema=reasoner.answer_schema(LETTERS, multi=True), max_tokens=300, n=5, seed=1)
    assert len(r["choices"]) == 5
    for ch in r["choices"]:
        assert ch["parsed"] is not None, ch["content"]
        assert set(ch["parsed"]["dap_an"]) <= set(LETTERS)


@server
def test_truncated_thinking_is_rescued():
    # 200 token không đủ để nghĩ xong → mẫu nào bị cắt phải được cứu thành JSON hợp lệ
    r = reasoner.chat(MCQ, schema=reasoner.answer_schema(LETTERS), thinking=True, max_tokens=200, n=2, seed=0)
    for ch in r["choices"]:
        assert ch["parsed"] is not None, ch
        assert ch["parsed"]["dap_an"] in LETTERS
    assert any(ch["rescued"] for ch in r["choices"])


@server
def test_thinking_then_json():
    r = reasoner.chat(MCQ, schema=reasoner.answer_schema(LETTERS), thinking=True, max_tokens=2500, seed=0)
    ch = r["choices"][0]
    assert ch["reasoning"], "không thấy phần thinking"
    if ch["finish"] == "stop":
        assert ch["parsed"] is not None and ch["parsed"]["dap_an"] in LETTERS
