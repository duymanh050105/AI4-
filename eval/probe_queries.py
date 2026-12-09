"""Bộ truy vấn thử cho bước 5. Chunk mong đợi đã được mở ra đối chiếu nội dung (08/12/2026).

CORE: 7 truy vấn trong kế hoạch. EXTRA: truy vấn diễn đạt tự nhiên hơn, chỉ để so sánh model.
"""
CORE = [
    ("tính phần dư CRC với đa thức phát 1011", {"c0168", "c0169"}),
    ("thời gian chu kỳ bus AS-i", {"c0499"}),
    ("hiệu suất truyền dữ liệu E", {"c0149", "c0151", "c0152", "c0153"}),
    ("MTBF thời gian trung bình giữa hai lần lỗi", {"c0146"}),
    ("điều kiện ràng buộc CSMA/CD", {"c0136", "c0540"}),
    ("nhồi bit", {"c0172"}),
    ("Bảng 2.1 dịch vụ MMS", {"c0113"}),
]

EXTRA = [
    ("Mạng Ethernet 10 Mbit/s dài 2.500 m thì bức điện tối thiểu phải dài bao nhiêu bit?", {"c0540", "c0136"}),
    ("DDLM là gì?", {"c0372"}),
    ("Trong Foundation Fieldbus trạm nào phân chia quyền truy nhập bus cho toàn mạng?", {"c0510"}),
    ("Theo sách, Token Ring là chuẩn IEEE nào?", {"c0128", "c0129"}),
    ("Phương pháp nào dùng thêm một bit để kiểm tra số bit 1 là chẵn hay lẻ?", {"c0155"}),
    ("Tín hiệu trong cáp truyền mất bao lâu để đi từ đầu dây này tới đầu dây kia?", {"c0041"}),
    ("Tốc độ bit lớn nhất của kênh không nhiễu theo Nyquist", {"c0245"}),
    ("Chiều dài cáp tối đa của PROFIBUS theo tốc độ truyền", {"c0335"}),
]
