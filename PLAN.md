# Kế hoạch xây dựng hệ thống Agent trả lời trắc nghiệm – AI4Industry 2026

Cập nhật: 08/12/2026 · Nộp bài: 16/12/2026
Tài liệu gốc: `../AI4I_2026_thiet_ke_he_thong_agent.html`

Nguyên tắc làm việc: **xây xong một bước thì kiểm thử ngay bước đó**, chỉ sang bước sau khi đạt tiêu chí. Mỗi bước có file test riêng trong `tests/` và chạy bằng `pytest`.

---

## 0. Hiện trạng và điểm chặn

### Đã có

| Thành phần | Vị trí | Ghi chú |
|---|---|---|
| Bộ chunk đã sửa (579 chunk, 210 chunk cha, bảng tra hình/bảng/mục) | `data/` | Chép từ `Buoc_E_chunks_hoan_chinh`, chỉ đọc |
| Qwen3.5-4B | `../Qwen3.5-4B` | 9,3 GB, BF16 |
| BGE-M3 | `../bge-m3` | Có `colbert_linear.pt`, `sparse_linear.pt`; đã bỏ bản ONNX |
| bge-reranker-v2-m3 | `../bge-reranker-v2-m3` | safetensors |
| Qwen3-Embedding-0.6B | `../Qwen3-Embedding-0.6B` | Dự phòng nếu BGE-M3 cho recall thấp |
| Khung thư mục, venv | `ai4i_agent/`, `.venv` | Venv dùng lại torch 2.10 (cu130) của hệ thống. Lần cài gói trước bị dừng giữa chừng |

### Điểm chặn

| Vấn đề | Ảnh hưởng | Cách xử lý |
|---|---|---|
| Driver NVIDIA lệch phiên bản (kernel 580.178, thư viện 580.196) | Không dùng được GPU, chặn bước 7 trở đi | Khởi động lại máy, sau đó kiểm tra bằng `nvidia-smi` |
| Ổ đĩa còn khoảng 13 GB | vLLM cần khoảng 5–8 GB, Docker image cần thêm khoảng 15 GB | Đủ cho vLLM. Trước bước 12 phải dọn thêm hoặc build image trên máy khác |
| Chưa có bộ dev | Không đo được recall và độ chính xác từ bước 6 | Đội soạn khoảng 150 câu (xem mục 3) |

---

## 1. Cấu trúc thư mục đích

```
ai4i_agent/
├── PLAN.md
├── data/                      # chỉ đọc
│   ├── chunks.jsonl
│   ├── parents.jsonl
│   └── index_hinh_bang_muc.json
├── cards/
│   ├── formulas.md
│   ├── tables.json
│   └── glossary.json
├── index/
│   ├── build_index.py
│   ├── bm25/                  # sinh ra
│   └── dense/                 # sinh ra: embeddings.npy + ids.json
├── agent/
│   ├── config.py              # đường dẫn model, tham số
│   ├── data.py                # nạp chunk, tra theo mã
│   ├── parser.py
│   ├── retrieval.py
│   ├── tools.py
│   ├── prompts.py
│   ├── reasoner.py
│   ├── aggregator.py
│   └── pipeline.py
├── eval/
│   ├── dev.jsonl
│   └── run_eval.py
├── tests/
│   ├── test_data.py
│   ├── test_tools.py
│   ├── test_parser.py
│   ├── test_cards.py
│   ├── test_index.py
│   ├── test_retrieval.py
│   ├── test_reasoner.py
│   └── test_pipeline.py
├── run_inference.py
└── Dockerfile
```

---

## 2. Các bước

Ký hiệu: 🖥 chạy được trên CPU · 🎮 cần GPU

### Bước 0 – Môi trường 🖥

**Xây**
- Venv `.venv` tạo với `--system-site-packages` để dùng lại torch đã cài, tránh tải lại khoảng 3 GB.
- Cài: `bm25s`, `sentence-transformers`, `pytest`, `openai`. Cài với `UV_NO_CACHE=1` để không tốn thêm ổ đĩa.
- `agent/config.py`: đường dẫn tới 3 model, thư mục data, card, index.

**Kiểm thử**
- Import được `bm25s`, `sentence_transformers`, `torch`, `transformers`, `openai`.
- Đường dẫn trong `config.py` đều tồn tại.
- Ghi lại dung lượng ổ đĩa còn lại.

**Đạt khi:** mọi import thành công, ổ đĩa còn ≥ 10 GB.

---

### Bước 1 – Nạp dữ liệu 🖥

**Xây** `agent/data.py`
- `load_chunks() -> dict[id, chunk]`, `load_parents()`, `load_index()`.
- `get_chunk(id)`, `get_parent(id)`, `neighbors(id)` (trả về prev/next), `linked(id)` (các chunk trong `links`).
- `bm25_field(c)`: `embed_text`, với chunk hình thì nối thêm `text`.
- `rerank_field(c)`: `embed_text`, với chunk hình thì nối thêm phần chi tiết theo loại.
- `prompt_field(c)`: `text` đầy đủ kèm các dòng `[Ghi chú]`.

**Kiểm thử** `tests/test_data.py`
- Có đúng 579 chunk (430 văn bản, 24 bảng, 125 hình) và 210 chunk cha.
- Mã chunk không trùng.
- Mọi `parent_id`, `prev_id`, `next_id` và phần tử trong `links` đều trỏ tới chunk có thật.
- Mọi `child_ids` của chunk cha đều có thật, và mỗi chunk thuộc đúng một chunk cha.
- Bảng tra: 125 hình, 23 bảng, 154 mục; mọi `chunk_id` trong đó đều có thật.
- c0411 có liên kết tới c0418 (lỗi in "mục 3.3" đã được sửa).
- `bm25_field` của chunk hình dài hơn `embed_text` của nó.

**Đạt khi:** toàn bộ test qua.

---

### Bước 2 – Tool tính toán 🖥

**Xây** `agent/tools.py`
- `crc_remainder(data: str, generator: str) -> str`: chia đa thức modulo 2.
- `parity(bits: str, even=True) -> str`: thêm bit chẵn lẻ vào cuối.
- `parity_2d(rows: list[str], even=True) -> list[str]`: thêm hàng và cột chẵn lẻ.
- `bit_stuff(bits: str, n=5) -> str`: chèn bit 0 sau n bit 1 liên tiếp.
- `hamming_distance(a: str, b: str) -> int`.
- `python_calc(code: str) -> {"ok": bool, "value": ..., "error": str}`:
  - Chạy trong tiến trình con, giới hạn 2 giây.
  - Chỉ cho dùng `math` và 5 hàm trên. Chặn `import`, `open`, `__builtins__` nguy hiểm, truy cập thuộc tính có `__`.
  - Không đọc file, không mạng.

**Kiểm thử** `tests/test_tools.py`, dùng các ví dụ đã kiểm chứng trong sách:

| Phép tính | Đầu vào | Kết quả mong đợi | Trang |
|---|---|---|---|
| CRC | 110101, G = 1011 | R = 111 | 73–74 |
| Parity chẵn | 1001101 | 10011010 | 70 |
| Nhồi bit (n = 5) | 0111111 | 01111101 | 75–76 (ví dụ có trong sách, c0172) |
| Nhồi bit (n = 5), chuỗi dài | 0111111110 | 01111101110 | không có trong sách; tự suy từ quy tắc, chỉ dùng để thử thuật toán |
| Hiệu suất E = m(1−p)ⁿ/n | m = 8, n = 11, p = 10⁻³ | ≈ 0,72 | 69 |
| Hiệu suất E | m = 8, n = 24 | ≈ 0,325 | 69 |
| Hiệu suất E | m = 8, n = 19 | ≈ 0,413 | 69 |
| Thời gian bit | 1 Mbit/s | 1 µs | 18 (công thức ở c0040; ví dụ số không có trong sách) |
| Thời gian lan truyền | 1000 m | 5 µs | 19 (công thức ở c0041; ví dụ số không có trong sách) |
| CSMA/CD | 10 Mbit/s, 2.500 m | n > 250 bit | 64 |
| Khung tối thiểu | 64 byte ở 10 Mbit/s | 51,2 µs | 228 |
| MTBF | n = 100, v = 1200, R = 10⁻⁶ | khoảng 1 ngày | 68 |
| Nyquist | 3 kHz, 4 mức | 12 kbit/s | 102 (công thức ở c0245; ví dụ số không có trong sách, tự tính 2·3000·log₂4) |
| Chu kỳ AS-i | 33 / 34 / 43 bức điện | 4,95 / 5,1 / 6,45 ms | 210 |
| BEB | xung đột lần 2 = 0,5 | lần 2, 3, 4: 0,5 → 0,125 → 0,015625 | 230 |
| Parity 2 chiều | bảng tr. 72 | khoảng cách Hamming = 4 | 72 |

Kiểm thử an toàn sandbox:
- `open('/etc/passwd')`, `import os`, `__import__('os')`, `().__class__.__bases__` đều bị từ chối.
- `while True: pass` bị dừng sau 2 giây và trả về lỗi, không treo.
- Biểu thức lỗi cú pháp trả `ok = False` kèm thông báo.

**Đạt khi:** toàn bộ ví dụ khớp (sai số tương đối ≤ 1%), toàn bộ test an toàn qua.

---

### Bước 3 – Parser và router 🖥

**Xây** `agent/parser.py`
- `parse(raw: str) -> {"stem", "options": {"A": ..., ...}, "type": "single"|"multi"|"tf", "is_calc": bool}`.
- Nhận các kiểu đánh dấu phương án: `A.`, `A)`, `(A)`, `a.`, mỗi phương án một dòng hoặc nằm cùng dòng.
- `type`:
  - `tf` khi đề có "đúng/sai", "Đúng hay Sai" hoặc chỉ có 2 phương án Đúng/Sai.
  - `multi` khi đề có "chọn các", "những phương án đúng", "nhiều đáp án".
  - Còn lại là `single`.
- `is_calc`: đề có số đi kèm đơn vị (bit, byte, m, km, µs, ms, Mbit/s, kHz…) hoặc có từ "tính", "bằng bao nhiêu", hoặc các phương án hầu hết là số.
- Nếu regex không chắc chắn (ví dụ không tách được phương án), đánh dấu `needs_llm = True` để bước sau dùng LLM phân loại.
- Khi BTC công bố định dạng đầu vào thì bổ sung thêm hàm đọc định dạng đó.

**Kiểm thử** `tests/test_parser.py`, khoảng 20 câu mẫu:
- Mỗi kiểu đánh dấu phương án ở trên.
- Phương án có chứa dấu chấm, số thập phân kiểu Việt Nam (0,72), ký hiệu µ, ⁻.
- Câu tra cứu thuần (`is_calc = False`).
- Câu tính toán (CRC, hiệu suất E, AS-i) có `is_calc = True`.
- Câu nhiều đáp án và câu đúng/sai được phân loại đúng.

**Đạt khi:** 100% câu mẫu đúng, thời gian parse mỗi câu < 0,5 giây.

---

### Bước 4 – Knowledge card 🖥

**Xây**
- `cards/formulas.md`: 12 công thức (T_B, T_S, CSMA/CD, CSMA/CA, MTBF, E, parity, CRC, nhồi bit, Nyquist/Shannon, chu kỳ AS-i, hiệu suất Ethernet và BEB). Mỗi công thức gồm ký hiệu, ý nghĩa từng biến, đơn vị, trang và một ví dụ có kết quả. Nguồn: 15 chunk có `formula_note` và 10 bài giải mẫu trong `index_hinh_bang_muc.json`.
- `cards/glossary.json`: viết tắt → tên đầy đủ (FDL, LAS, VCR, DDLM…). Nguồn: c0601, c0602 và chú giải trong các hình.
- `cards/tables.json`: các bảng 2.2–2.7, 3.1, 3.2, 4.1, 4.2, 4.5, 4.8 (mã hàm Modbus), 4.9–4.11. Mỗi bảng ghi mã chunk, tiêu đề, từ khóa để khớp.
- Mỗi card có trường `keywords` để bước retrieval ghép vào ngữ cảnh.

**Kiểm thử** `tests/test_cards.py`
- Mọi ví dụ trong `formulas.md` khi tính lại bằng `python_calc` đều ra đúng kết quả ghi trong card.
- Glossary có FDL, LAS, VCR, DDLM, và không có khóa trùng.
- Mọi `chunk_id` trong `tables.json` đều có thật và là chunk loại bảng.

**Đạt khi:** toàn bộ test qua. **Cần một người trong đội rà lại nội dung card** so với sách vì card do người viết tay.

---

### Bước 5 – Dựng index 🖥

**Xây** `index/build_index.py`
- BM25 (`bm25s`) trên `bm25_field`. Tách từ: chữ thường, giữ nguyên dấu tiếng Việt, giữ ký hiệu như `N+`, `802.4`.
- Dense: BGE-M3 qua `sentence-transformers`, embed `embed_text`, chuẩn hóa vector, lưu `index/dense/embeddings.npy` và `ids.json`.
- Với 579 chunk, tìm kiếm dense bằng tích vô hướng numpy là đủ nhanh và cho kết quả chính xác, nên chưa cần FAISS.
- Ghi lại thời gian dựng index.

**Kiểm thử** `tests/test_index.py`
- Số vector bằng số chunk, đều đã chuẩn hóa (độ dài 1).
- Kiểm tra nhanh các truy vấn:

| Truy vấn | Chunk mong đợi trong top 5 |
|---|---|
| "tính phần dư CRC với đa thức phát 1011" | c0168 hoặc c0169 (kết quả D = 110101111, R = 111) |
| "thời gian chu kỳ bus AS-i" | c0499 |
| "hiệu suất truyền dữ liệu E" | c0149 (công thức); bài giải mẫu ở c0151, c0152, c0153 |
| "MTBF thời gian trung bình giữa hai lần lỗi" | c0146 |
| "điều kiện ràng buộc CSMA/CD" | c0136 (công thức); ví dụ 10 Mbit/s, 2.500 m ở c0540 |
| "nhồi bit" | c0172 |
| "Bảng 2.1 dịch vụ MMS" | c0113 |

Đã mở từng chunk để xác nhận (08/12): cả 7 mã đều đúng. Lưu ý: c0136 viết "0,66" ở một dòng và "k = 0,67" ở dòng khác (sách tự mâu thuẫn).

**Đạt khi:** mỗi truy vấn trên đều có chunk mong đợi trong top 5 ở BM25 hoặc dense.

---

### Bước 6 – Hybrid retrieval 🖥 (nhanh hơn nhiều nếu có GPU)

**Xây** `agent/retrieval.py`
1. Đa truy vấn: đề, rồi đề + từng phương án. Mở rộng viết tắt qua `glossary.json`.
2. Tra trực tiếp: nếu đề nhắc "Hình x.y", "Bảng x.y", "mục x.y" thì lấy thẳng chunk qua bảng tra.
3. BM25 top 30 + dense top 30 cho mỗi truy vấn, gộp bằng RRF (k = 60).
4. Reranker `bge-reranker-v2-m3` (`max_length = 1024`) chấm cặp (đề, `rerank_field`), lấy top 8. Tối đa 2 chunk hình.
5. Mở rộng: lấy chunk cha nếu ≤ 1.500 từ, nếu không thì lấy ±1 chunk liền kề; thêm chunk trong `links`.
6. Ghép knowledge card khớp từ khóa.
7. Trả về `{"chunks": [...], "cards": [...], "context": str}`, trong đó `context` dùng `prompt_field`.

**Kiểm thử** `tests/test_retrieval.py` và `eval/run_eval.py --stage retrieval`
- recall@8 trên bộ dev (chunk hoặc trang đúng nằm trong top 8).
- Không có quá 2 chunk hình trong top 8.
- Đề có "Bảng 4.8" thì ngữ cảnh luôn chứa chunk của Bảng 4.8.
- Thời gian retrieval mỗi câu.
- So sánh nhanh BGE-M3 và Qwen3-Embedding-0.6B nếu recall chưa đạt.

**Đạt khi:** recall@8 ≥ 90%, retrieval ≤ 3 giây mỗi câu trên GPU.

---

### Bước 7 – Phục vụ LLM bằng vLLM 🎮

Điều kiện: đã khởi động lại máy, `nvidia-smi` chạy được.

**Xây**
- Cài vLLM vào venv riêng `.venv-vllm` để không làm hỏng torch đang dùng.
- Chạy server:
  ```
  vllm serve ../Qwen3.5-4B --served-model-name qwen --max-model-len 16384 \
      --gpu-memory-utilization 0.75 --port 8000
  ```
  Embedding và reranker chạy chung trong process Python của pipeline, dùng phần VRAM còn lại.
- `agent/reasoner.py`: client OpenAI trỏ tới `localhost:8000`, hỗ trợ guided JSON (JSON schema) và giới hạn token cho thinking.

**Kiểm thử** `tests/test_reasoner.py`
- Một câu hỏi thử trả về JSON đúng schema.
- Đo VRAM khi chạy cả 3 model cùng lúc.
- Đo thời gian: một mẫu không thinking; một mẫu thinking 2.000 token; 5 mẫu song song.
- Thử `max-model-len` và `gpu-memory-utilization` khác nhau, ghi lại kết quả.

**Đạt khi:** JSON luôn parse được; tổng VRAM nằm trong mức GPU của BTC (nếu chỉ 16 GB thì chuẩn bị bản FP8 / AWQ).

**Kết quả (08/12/2026, RTX 3060 12 GB, vLLM 0.31.0)**
- Khởi động: `serve/start_vllm.sh`, dừng: `serve/stop_vllm.sh`.
- bf16 không vừa: trọng số 7,99 GB, KV cache âm. Dùng FP8 lúc nạp (`fp8_per_tensor`, Marlin weight-only vì
  RTX 3060 không có FP8 phần cứng): trọng số 4,77 GB. Chưa đo ảnh hưởng của FP8 tới độ chính xác (cần bộ dev).
- Embedding + reranker chuyển sang float16 trên GPU: 2,55 GB, recall không đổi trên 15 câu thử.
- Tổng VRAM khi chạy đủ 3 model: khoảng 10,9 / 12,3 GB.
- Ba chỉnh sửa bắt buộc:
  - `VLLM_USE_FLASHINFER_SAMPLER=0`: sampler FlashInfer cần nvcc biên dịch lúc chạy (không được khi offline).
  - `--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'`: không có cờ này
    khoảng 1/5 mẫu kẹt vòng lặp khoảng trắng trong JSON.
  - Bỏ `uniqueItems` khỏi schema (xgrammar không hỗ trợ), lọc trùng bằng `normalize_answer()`.
- Mẫu thinking hết token khi chưa trả lời xong được "cứu" bằng một lần gọi ngắn: đóng `</think>` rồi bắt trả lời
  (`reasoner._rescue`). Với giới hạn 2.000 token, 7/30 mẫu cần cứu; sau khi cứu 30/30 JSON hợp lệ.
- Thời gian (ngữ cảnh thật ≈ 5.800 token prompt):

  | Chế độ | Thời gian |
  |---|---|
  | không thinking, 1 mẫu | 2,7 s |
  | không thinking, 5 mẫu | 4,8 s |
  | thinking ≤ 2.000 token, 1 mẫu | 29,5 s (max 40 s) |
  | thinking ≤ 2.000 token, 5 mẫu | ≈ 50 s |

---

### Bước 8 – Nhánh tra cứu 🎮

**Xây** `agent/prompts.py` và nhánh `lookup` trong `reasoner.py`
- Prompt hệ thống: chỉ dựa vào giáo trình; nếu có `[Ghi chú]` về lỗi in thì đối chiếu cả hai cách với phương án, ưu tiên cách ghi trong sách.
- Đầu ra: `{"answer": ["B"], "evidence": "...", "chunk": "c0123"}`.
- Nếu `evidence` không có nguyên văn trong ngữ cảnh thì hạ độ tin cậy.

**Kiểm thử**
- Độ chính xác trên các câu tra cứu của bộ dev, so sánh có và không bật thinking.
- Các câu về chỗ sách in nhầm (Token Ring/Bus và 7 chỗ khác) trả theo sách.

**Đạt khi:** có độ chính xác baseline và đã chọn chế độ thinking.

**Kết quả (08/12/2026)** – `agent/prompts.py`, `agent/branches.py` (`lookup`), `eval/eval_lookup.py`
  Bộ thử `eval/dev_seed.jsonl` (36 câu) do Claude tự soạn sau khi đọc sách nên dễ hơn đề thật; các con số dưới đây chỉ là kiểm tra khói, chưa phải độ chính xác trên đề thi.
- 24 câu tra cứu: không thinking 24/24 (4,8 s/câu), thinking 24/24 (34,8 s/câu). Hai câu lỗi in đều trả theo sách.
- Chọn **không thinking, 5 mẫu bỏ phiếu** cho tới khi có bộ dev thật phân biệt được hai chế độ.
- Đầu ra thực tế: `{ma_trich_doan, bang_chung, giai_thich, dap_an}` (tên trường tiếng Việt).
- Kiểm tra bằng chứng: tỉ lệ ký tự của bằng chứng nằm trong các đoạn ≥ 8 ký tự khớp với trích đoạn
  (bỏ dấu nhấn markdown). Trích gần đúng 0,94–1,0; câu bịa 0,19–0,25; ngưỡng 0,8.

---

### Bước 9 – Nhánh tính toán 🎮

**Xây**
- Model chọn công thức từ `formulas.md`, điền số và quy đổi đơn vị, viết biểu thức.
- Gọi `python_calc` (tối đa 2 lần nếu biểu thức lỗi).
- So khớp kết quả với phương án: tách số và đơn vị của phương án, chọn phương án có sai số tương đối ≤ 2%. Nếu không có phương án nào khớp thì để model chọn và hạ độ tin cậy.
- Đầu ra: `{"formula": "...", "expr": "...", "value": 0.325, "answer": ["C"]}`.

**Kiểm thử**
- Độ chính xác trên các câu tính toán của bộ dev.
- Các câu CRC, parity, nhồi bit phải đi qua hàm có sẵn, không để model tự tính.
- Bộ so khớp số đọc đúng "0,72", "4,95 ms", "51,2 µs", "10^-6", "2.500 m".

**Đạt khi:** ≥ 80% câu tính toán đúng.

**Kết quả (08/12/2026)** – `branches.calc`, `agent/units.py`
  Bộ thử `eval/dev_seed.jsonl` (36 câu) do Claude tự soạn sau khi đọc sách nên dễ hơn đề thật; các con số dưới đây chỉ là kiểm tra khói, chưa phải độ chính xác trên đề thi.
- 12 câu tính toán (lấy theo ví dụ trong sách): 12/12.
- Lỗi đã sửa sau lần chạy đầu: model quên `result =` (lấy phép gán cuối), gọi `print()` (bỏ qua), viết chú
  thích `#` trên một dòng (prompt cấm), tự thêm '000' trước `crc_remainder` (thêm `crc_encode`, `crc_check`),
  ghi nhầm đơn vị (thử cách hiểu "số đã ở SI"), phương án ước lượng thô "khoảng 1 ngày" lệch 3,5%
  (`nearest_option`: gần nhất ≤ 1,25 lần và cách biệt rõ với phương án thứ hai, độ tin cậy × 0,8).

---

### Bước 10 – Nhiều đáp án / đúng-sai và tổng hợp 🎮

**Xây**
- Nhánh `multi`/`tf`: chấm từng phương án riêng, đầu ra `{"judgements": {"A": true, ...}, "answer": [...]}`.
- `agent/aggregator.py`:
  - Đáp án dự phòng: chạy ngay một mẫu không thinking.
  - Self-consistency: n = 3–5 mẫu song song, bỏ phiếu đa số. Với câu nhiều đáp án thì bỏ phiếu theo từng phương án.
  - Watchdog: đến giây 70 mà chưa có kết quả bỏ phiếu thì trả đáp án dự phòng.

**Kiểm thử**
- Độ chính xác câu nhiều đáp án và đúng/sai.
- Giả lập LLM treo (mock trễ 100 giây): pipeline vẫn trả đáp án dự phòng trước 70 giây.
- Giả lập LLM trả JSON hỏng: pipeline không lỗi.
- Đo thời gian câu chậm nhất trên toàn bộ dev.

**Đạt khi:** không câu nào vượt 70 giây.

**Kết quả (08/12/2026)** – `branches.judge`, `agent/aggregator.py`, `tests/test_aggregator.py`
- Câu đúng/sai được đưa về câu một đáp án với phương án {A: Đúng, B: Sai}.
- Watchdog kiểm bằng model giả: luồng chính treo → trả dự phòng ngay sau mốc; cả hai treo → heuristic
  trước HARD_LIMIT; JSON hỏng / ngoại lệ → không làm dừng pipeline.
- Chưa đo được độ chính xác câu nhiều đáp án và đúng/sai: bộ thử chỉ có 1 câu nhiều đáp án, không có câu đúng/sai.

---

### Bước 11 – Pipeline hoàn chỉnh và phân tích lỗi 🎮

**Xây**
- `agent/pipeline.py`: `answer(question) -> JSON`.
- `run_inference.py`: đọc và ghi theo định dạng BTC.
- `eval/run_eval.py`: recall@k, độ chính xác theo từng dạng câu và từng chương, thời gian trung bình và lớn nhất.

**Kiểm thử** `tests/test_pipeline.py` và chạy toàn bộ bộ dev
- Phân loại mọi câu sai theo nguyên nhân: retrieval, suy luận, tính toán, parse đầu ra.
- Sửa nhóm lỗi nhiều nhất trước, chạy lại và so sánh.

**Đạt khi:** có bảng phân loại lỗi; mọi đầu ra đúng định dạng BTC.

**Kết quả (08/12/2026)** – `agent/pipeline.py`, `run.py`, `eval/eval_pipeline.py`
  Bộ thử `eval/dev_seed.jsonl` (36 câu) do Claude tự soạn sau khi đọc sách nên dễ hơn đề thật; các con số dưới đây chỉ là kiểm tra khói, chưa phải độ chính xác trên đề thi.
- Lần 1: 35/36, câu sai duy nhất s22 do parser không nhận ra "Những cấu hình nào…" là câu nhiều đáp án
  (thêm mẫu "Những/Các … nào" ở đầu đề). Thời gian TB 7,0 s, chậm nhất 18,1 s.
- `run.py` nhận .jsonl / .json / .txt, ghi đáp án ngay sau mỗi câu, có `--resume`.
- Định dạng đầu vào/đầu ra của BTC vẫn chưa biết; khi có cần chỉnh `run.py`.

---

### Bước 12 – Đóng gói Docker 🎮

> **Tạm hoãn (08/12/2026):** hệ thống chưa phải bản cuối nên chưa đóng gói. Lưu ý khi làm lại: image cần khoảng
> 8 GB cho vLLM + torch và khoảng 12 GB cho 3 model; ổ đĩa hiện chỉ còn khoảng 19 GB.

**Xây** `Dockerfile`
- Image nền có CUDA và vLLM, chép trọng số 3 model, `data/`, `cards/`, `index/` đã dựng, mã nguồn.
- Đặt `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`.
- Script khởi động: chạy vLLM, chờ sẵn sàng, rồi chạy `run_inference.py`.

**Kiểm thử**
- `docker run --gpus all --network none ...` chạy hết bộ dev, kết quả giống khi chạy ngoài Docker.
- Không có log nào cố tải dữ liệu từ mạng.

**Đạt khi:** image chạy được khi không có mạng.

---

## 3. Bộ dev (`eval/dev.jsonl`)

Khoảng 150 câu, đội tự soạn, phủ đủ 3 dạng câu và 5 chương. Mỗi dòng:

```json
{"id": "d001", "question": "…", "options": {"A": "…", "B": "…", "C": "…", "D": "…"},
 "answer": ["B"], "type": "single", "is_calc": false,
 "gold_chunks": ["c0123"], "page_print": "53", "chapter": 2, "note": ""}
```

Phân bổ đề xuất:

| Nhóm | Số câu |
|---|---|
| Tra cứu, một đáp án | 70 |
| Tính toán | 35 |
| Nhiều đáp án | 25 |
| Đúng/sai | 15 |
| Chỗ sách in nhầm (8 chỗ đã ghi chú) | 5 (tính chồng lên các nhóm trên) |

Tôi có thể soạn trước khoảng 30 câu nháp từ các bài giải mẫu và bảng để chạy test sớm, nhưng đội cần rà lại đáp án.

---

## 4. Lịch theo ngày

| Ngày | Bước | Kết quả cần có |
|---|---|---|
| 08/12 | 0, 1, 2, 3 | Test dữ liệu, tool, parser đều qua |
| 08–09/12 | 4, 5, 6 + soạn bộ dev | Card đã rà; index dựng xong; recall@8 ≥ 90% |
| 09/12 | 7 (sau khi khởi động lại máy) | vLLM chạy, có số đo VRAM và thời gian |
| 10/12 | 8 | Độ chính xác baseline nhánh tra cứu |
| 11/12 | 9 | Câu tính toán đúng ≥ 80% |
| 12/12 | 10 | Không câu nào vượt 70 giây |
| 13/12 | 11 | Bảng phân loại lỗi, đã sửa nhóm lớn nhất |
| 14/12 | 12 | Image chạy với `--network none` |
| 15/12 | Báo cáo kỹ thuật | Kiến trúc, xử lý dữ liệu, số đo, khai số tham số |
| 16/12 | Nộp bài | |
| 17/12 | Dự phòng | Chạy thử như thi thật |

LoRA chỉ làm nếu sau 13/12 còn thời gian và lỗi chủ yếu nằm ở phần suy luận.

---

## 5. Tiêu chí tổng

| Chỉ số | Mục tiêu |
|---|---|
| recall@8 | ≥ 90% |
| Độ chính xác câu tính toán | ≥ 80% |
| Thời gian câu chậm nhất | ≤ 70 giây |
| Đầu ra parse được | 100% |
| Chạy không có mạng | Đạt |

---

## 6. Rủi ro

| Rủi ro | Cách giảm |
|---|---|
| GPU của BTC chỉ 16 GB | Chuẩn bị bản FP8 / AWQ của Qwen3.5-4B; giảm `max-model-len` |
| vLLM chưa hỗ trợ tốt Qwen3.5 (kiến trúc mới) | Kiểm tra ngay ở bước 7; dự phòng bằng `transformers` thuần (chậm hơn, giảm số mẫu self-consistency) |
| `transformers` 5.18 không tương thích với thư viện embedding | Dùng `sentence-transformers` thay `FlagEmbedding` |
| Thinking quá dài làm vượt 90 giây | Giới hạn token thinking; watchdog 70 giây; đáp án dự phòng |
| Ổ đĩa đầy khi build Docker | Dọn thêm trước bước 12, hoặc build trên máy khác |
| Bộ dev chậm có | Dùng 30 câu nháp để chạy bước 6–10, thay dần bằng câu đội soạn |

---

## 7. Câu hỏi cần hỏi BTC

1. Định dạng đầu vào/đầu ra: file, API hay nhập tay? Câu nhiều đáp án ghi đáp án thế nào?
2. GPU và VRAM cụ thể (quyết định có phải lượng tử hóa không).
3. Câu hỏi có kèm hình không?
4. Trả lời nhanh có được cộng điểm không?
5. Cách khai số tham số (khoảng 5B khi tính cả vision encoder).
6. Có được dùng LLM thương mại để tạo bộ dev hoặc dữ liệu fine-tune không?
