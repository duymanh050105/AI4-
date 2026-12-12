"""Đường dẫn và tham số dùng chung."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AI_DIR = ROOT.parent

DATA_DIR = ROOT / "data"
CARDS_DIR = ROOT / "cards"
INDEX_DIR = ROOT / "index"

LLM_PATH = Path(os.getenv("AI4I_LLM_PATH", str(AI_DIR / "Qwen3.5-4B")))
EMBED_PATH = Path(os.getenv("AI4I_EMBED_PATH", str(AI_DIR / "bge-m3")))
EMBED_ALT_PATH = Path(os.getenv("AI4I_EMBED_ALT_PATH", str(AI_DIR / "Qwen3-Embedding-0.6B")))
RERANK_PATH = Path(os.getenv("AI4I_RERANK_PATH", str(AI_DIR / "bge-reranker-v2-m3")))

VLLM_URL = os.getenv("AI4I_VLLM_URL", "http://localhost:8000/v1")
VLLM_MODEL = os.getenv("AI4I_VLLM_MODEL", "qwen")
INFER_BACKEND = os.getenv("INFER_BACKEND", "auto").strip().lower()

# ---- truy xuất (bước 6)
DENSE_MODEL = os.getenv("AI4I_DENSE_MODEL", "qwen3")      # "qwen3" hoặc "bge-m3" (cả hai đều đã dựng index)
BM25_K = 30
DENSE_K = 30
RRF_K = 60
RERANK_N = 20              # số ứng viên đưa vào reranker
TOP_K = 8                  # số chunk giữ lại sau rerank
OPT_CAND_K = 5             # câu chấm từng phương án: thêm k ứng viên tìm riêng bằng chữ của mỗi phương án
# Đề không liên quan tới giáo trình: điểm reranker cao nhất (thân câu hỏi so với mọi đoạn) dưới ngưỡng này thì
# hạ độ tin cậy và không trích bằng chứng. Đo trên 291 câu: câu ngoài phạm vi/tấn công 0,00–0,05; câu thật một đáp
# án không tính toán đều > 0,25. Câu tính toán và câu nhiều đáp án không áp dụng (điểm có thể thấp dù vẫn trong sách).
OOS_SCORE = 0.1
OOS_MAX_CONF = 0.3

# ---- router tính toán / tra cứu (agent/router.py). p = xác suất cần tính toán.
# p ≥ ROUTER_HI → nhánh tính; p ≤ ROUTER_LO → nhánh tra cứu; ở giữa → chạy cả hai rồi đối chiếu phương án.
ROUTER_LO = float(os.getenv("AI4I_ROUTER_LO", "0.3"))
ROUTER_HI = float(os.getenv("AI4I_ROUTER_HI", "0.7"))
# vùng mập mờ: kết quả tính chỉ thắng nhánh tra cứu khi khớp đúng một phương án (sai số 2%) với độ đồng thuận này
AMB_CALC_TRUST = 0.6
# câu nhiều đáp án / hỏi phát biểu sai (nhánh judge): phương án nào có phép tính thì kiểm thêm bằng Python
# (branches.option_checks) và kết quả đó thay phiếu của judge ở phương án ấy. Tắt bằng AI4I_OPT_CALC=0.
OPT_CALC = os.getenv("AI4I_OPT_CALC", "1").strip() not in ("0", "false", "off", "")
OPT_CALC_MIN = 0.7   # router chấm (đề + phương án): p(cần tính) tối thiểu (= ROUTER_HI) để kiểm phương án bằng Python
OPT_CALC_N = 5       # số mẫu mã cho mỗi phương án
OPT_CALC_TRUST = 0.8  # kết luận của mã chỉ thay judge khi ≥ 80% số mẫu (4/5) tính ra cùng một giá trị
MAX_FIGS = 2               # tối đa chunk hình trong top K
PARENT_MAX_WORDS = 1500    # chunk cha ≤ ngưỡng này thì mở rộng cả chunk cha
CONTEXT_WORD_BUDGET = 3500 # tổng số từ tối đa của ngữ cảnh đưa cho model
RERANK_MAX_LEN = 1024
# chọn thẻ công thức = điểm reranker(câu hỏi, thẻ) + FORMULA_KW_BONUS·min(điểm từ khóa, 1), lọc theo ngưỡng.
# Câu tra cứu trong dev_seed có điểm reranker ≈ 0; thẻ đúng của câu tính toán ≥ 0,98 (đo ngày 08/12/2026).
FORMULA_KW_BONUS = 0.2
FORMULA_MIN_CALC = 0.05
FORMULA_MIN_LOOKUP = 0.5

# ---- tổng hợp (bước 10). Thời gian tính từ lúc nhận câu hỏi; giới hạn của BTC là 90 s.
WATCHDOG_S = 70            # quá mốc này mà luồng chính chưa xong thì trả đáp án dự phòng
HARD_LIMIT_S = 85          # quá mốc này thì trả đáp án heuristic, không chờ thêm
# Cấu hình luồng chính theo nhánh (luồng dự phòng luôn là 1 mẫu không thinking).
MAIN = {
    "lookup": {"thinking": False, "n": 5},
    "calc": {"thinking": False, "n": 5},
    "judge": {"thinking": False, "n": 5},
}
