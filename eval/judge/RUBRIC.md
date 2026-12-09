# Barem chấm kiểu RAGAS (giám khảo: Claude)

Hệ thống: agent RAG trả lời trắc nghiệm về giáo trình "Mạng truyền thông công nghiệp". Với mỗi câu, hệ thống
truy xuất top-8 chunk (đã xếp hạng), có thể kèm "thẻ công thức", rồi LLM chọn đáp án và giải thích
(nhánh tra cứu) hoặc viết công thức + mã Python (nhánh tính toán).

Xem một câu: `cd /home/ekai-2/Documents/AI/ai4i_agent && .venv/bin/python eval/judge/ctx.py <id>`
(chunk mở rộng ngoài top-8: `.venv/bin/python eval/judge/chunk.py <chunk_id>`).
Chỉ ĐỌC, không sửa mã nguồn hay dữ liệu.

"Ngữ cảnh" = thẻ công thức + 8 chunk xếp hạng (+ chunk mở rộng nếu có). Chunk dạng [HINH] là mô tả bằng chữ
của một hình trong sách; coi như nội dung sách.

## 1. rel — độ liên quan của từng chunk trong top-8 (dùng tính Context Precision)
Danh sách 8 số 0/1 theo đúng thứ tự hạng. 1 nếu chunk chứa thông tin THỰC SỰ giúp xác định đáp án đúng
(câu/số liệu/công thức/mô tả hình trả lời câu hỏi, hoặc dữ kiện bắt buộc để suy ra). 0 nếu chỉ cùng chủ đề
mà không giúp trả lời. Thẻ công thức không tính trong rel.

## 2. context_recall
Tách "câu trả lời chuẩn" (câu hỏi + phương án đúng; với câu tính toán là các dữ kiện/công thức cần để ra
kết quả) thành 1–4 mệnh đề nguyên tử. Mỗi mệnh đề: supported = true nếu suy ra được từ ngữ cảnh
(kể cả thẻ công thức). context_recall = số supported / tổng.
Với câu tính toán, phép tính số học thuần không cần ngữ cảnh — chỉ xét công thức/định nghĩa/hằng số.

## 3. faithfulness
Tách câu trả lời của hệ thống thành các mệnh đề nguyên tử (nhánh tra cứu: "explain" + "evidence"; nhánh tính
toán: công thức đã dùng, cách hiểu các đại lượng đầu vào; bỏ qua phép tính số học thuần và dữ kiện chép từ đề).
supported = true nếu ngữ cảnh hỗ trợ. faithfulness = số supported / tổng. Nếu câu trả lời rỗng: null.
Mệnh đề đúng theo kiến thức chung nhưng KHÔNG có trong ngữ cảnh → false (đó là định nghĩa của RAGAS).

## Đầu ra
Ghi mỗi câu một dòng JSON vào file được giao (dùng công cụ Write, ghi một lần ở cuối):
{"id": "...", "rel": [1,0,...8 số], "recall_claims": [{"claim": "...", "supported": true}],
 "context_recall": 1.0, "faith_claims": [{"claim": "...", "supported": true}], "faithfulness": 1.0,
 "note": "ghi chú ngắn (tiếng Việt) nếu có điểm < 1 hoặc điều đáng chú ý, ngược lại rỗng"}
Chấm nghiêm, nhất quán; đừng suy đoán ý định của hệ thống. Đọc toàn văn chunk trước khi cho rel.
