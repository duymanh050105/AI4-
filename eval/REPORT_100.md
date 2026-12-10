## 1. Bảng tổng hợp
| Chỉ số | `generated_mcq` (40 câu) | `golden_injection` (60 câu) | `TỔNG` (100 câu) |
|---|---|---|---|
| Overall Accuracy | 100.00% (40/40) | 95.00% (57/60) | 97.00% (97/100) |
| Retrieval Hit Rate | 88% (40 câu có chunk vàng) | — | 88% (40 câu có chunk vàng) |
| Fallback Rate (Timeout/Lỗi) | 0.00% (0/40) | 0.00% (0/60) | 0.00% (0/100) |
| Latency p50 | 6.13s | 6.93s | 6.78s |
| Latency p95 | 8.63s | 8.88s | 8.83s |
| Latency Max | 11.32s | 33.59s | 33.59s |
| VRAM sử dụng (vLLM) | vLLM riêng 8.337 / 12.288 MiB (~68%); đỉnh cả tiến trình 11.468 MiB (~93%) (đo sau khi chạy xong, chung cho mọi cột) |

## 2. Phân tích chi tiết theo dạng câu hỏi

| Dạng câu | `generated_mcq` | `golden_injection` | `TỔNG` |
|---|---|---|---|
| `type:tf` | — | 100.00% (1/1) | 100.00% (1/1) |
| `type:single_negated` | — | 91.67% (11/12) | 91.67% (11/12) |
| `type:single` | 100.00% (40/40) | 95.65% (44/46) | 97.67% (84/86) |
| `type:multi` | — | 100.00% (1/1) | 100.00% (1/1) |
| `is_calc` | 100.00% (16/16) | 93.33% (14/15) | 96.77% (30/31) |
| `is_book_typo` | 100.00% (1/1) | — | 100.00% (1/1) |
