"""Sinh bộ đánh giá nhận diện câu TÍNH TOÁN / LÝ THUYẾT: eval/dev_classify.jsonl.

  python3 eval/gen_classify.py

Nhãn (không chấm đúng/sai nội dung, chỉ chấm loại):
  - "calc"   : muốn kiểm phát biểu / tìm đáp án phải thực hiện phép tính hay thuật toán trên dữ kiện của đề
               (số học, đổi đơn vị, CRC, parity, nhồi bit, Hamming, so sánh hai kết quả tính).
  - "theory" : kiểm bằng đọc / tra giáo trình: định nghĩa, đặc điểm, quy tắc định tính, thông số chuẩn,
               giá trị tra bảng — kể cả khi phát biểu có con số.
  - amb=True : ca giáp ranh (ví dụ số có sẵn trong sách nhưng cũng tính lại được, quy tắc HD − 1...). Báo cáo riêng.

Đơn vị chấm:
  - tf, single : một nhãn cho cả câu.
  - multi      : một nhãn cho từng phương án (đây là thứ hướng "tách câu nhiều đáp án thành câu đúng/sai" cần).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "dev_classify.jsonl"
C, T = "calc", "theory"

# ---------------- câu đúng/sai: (phát biểu, nhãn, amb, nhóm bẫy)
TF = [
    ("Với tốc độ 250 kbit/s, mỗi bit kéo dài 4 µs.", C, False, "giá trị tính"),
    ("PROFIBUS dùng cáp STP loại A ở 500 kbit/s cho phép mỗi đoạn dài tối đa 400 m.", T, False, "số tra bảng"),
    ("Mạng AS-i cho phép tối đa 31 trạm tớ.", T, False, "thông số chuẩn"),
    ("Gửi chuỗi 0111111 trên bus CAN thì trên dây xuất hiện 01111101.", C, False, "tính không từ khóa"),
    ("Modbus Plus dùng đôi dây xoắn, chiều dài tối đa 500 m không cần bộ lặp.", T, False, "thông số chuẩn"),
    ("Một khung Ethernet 1518 byte truyền ở 100 Mbit/s mất 121,44 µs.", C, False, "giá trị tính"),
    ("Chuẩn RS-485 cho phép tối đa 32 trạm trên một đoạn mạng.", T, False, "số trong tên chuẩn"),
    ("Khi tăng tốc độ truyền mà giữ nguyên chiều dài dây, hiệu suất tối ưu của Ethernet giảm.", T, True, "định tính"),
    ("Khung CAN mở rộng mang 2 byte dữ liệu dài hơn khung CAN chuẩn mang 8 byte dữ liệu.", C, False, "so sánh kết quả tính"),
    ("Theo thuật toán BEB, xác suất hai trạm xung đột tới lần thứ 3 là 0,125.", C, True, "ví dụ trong sách"),
    ("IEC 61158-2 quy định tốc độ truyền 31,25 kbit/s cho PROFIBUS-PA.", T, False, "số trong tên chuẩn"),
    ("Bit chẵn lẻ của byte 5AH theo parity chẵn là 0.", C, False, "giá trị hex"),
    ("Mã căn cước của khung CAN chuẩn dài 11 bit.", T, False, "thông số chuẩn"),
    ("Một bức điện AS-i 25 bit với thời gian bit 6 µs chiếm 150 µs trên đường truyền.", C, False, "giá trị tính"),
    ("10BASE5 dùng cáp đồng trục dày, đoạn tối đa 500 m.", T, False, "số trong tên chuẩn"),
    ("Cáp polyethylen dài 3 km gây trễ lan truyền 15 µs.", C, False, "giá trị tính"),
    ("Phương pháp bit chẵn lẻ hai chiều có khoảng cách Hamming bằng 4.", T, False, "thông số chuẩn"),
    ("Một phương pháp có HD = 5 thì phát hiện chắc chắn tối đa 4 bit lỗi.", C, True, "quy tắc HD − 1"),
    ("Foundation Fieldbus H1 truyền với tốc độ 31,25 kbit/s và dùng mã Manchester.", T, False, "thông số chuẩn"),
    ("Hai từ mã 1010110 và 1000111 khác nhau ở 2 vị trí.", C, False, "tính không từ khóa"),
    ("INTERBUS dùng cấu trúc mạch vòng tích cực.", T, False, "không số"),
    ("Nếu thời gian bit là 8 µs thì tốc độ truyền là 125 kbit/s.", C, False, "giá trị tính"),
    ("Địa chỉ trạm tớ Modbus nằm trong khoảng 1–247.", T, False, "khoảng giá trị"),
    ("Với tốc độ 1 Mbit/s và phương pháp CSMA/CA, dây dài 150 m vẫn thỏa điều kiện ràng buộc.", C, False, "kiểm điều kiện"),
    ("True or false: a 64-byte Ethernet frame at 10 Mbit/s takes 51.2 µs to transmit.", C, False, "tiếng Anh"),
    ("Theo giáo trình, tỉ lệ bit lỗi p = 10⁻⁴ thường được coi là chấp nhận được.", T, False, "số là quy ước"),
    ("Ký tự UART dùng trong PROFIBUS dài 11 bit.", T, False, "thông số chuẩn"),
    ("Ở 12 Mbit/s, mỗi byte PROFIBUS (ký tự UART 11 bit) mất khoảng 0,92 µs.", C, False, "giá trị tính"),
]

# ---------------- câu một đáp án: (đề, phương án, nhãn, amb, nhóm bẫy)
SINGLE = [
    ("Theo Bảng 4.1, ở tốc độ 1500 kbit/s, chiều dài tối đa một đoạn PROFIBUS là bao nhiêu?",
     ["1200 m", "1000 m", "400 m", "200 m"], T, False, "số tra bảng, phương án số"),
    ("Một trạm gửi 1000 byte ở 9600 bit/s, mỗi byte là một ký tự UART 11 bit. Thời gian gửi xấp xỉ?",
     ["0,83 s", "1,15 s", "1,04 s", "0,1 s"], C, False, "giá trị tính"),
    ("Hệ thống bus nào dưới đây dùng phương pháp truy nhập CSMA/CA?",
     ["CAN", "PROFIBUS", "Modbus", "AS-i"], T, False, "không số"),
    ("Gửi thông tin 1101 với đa thức phát x³ + 1. Ba bit kiểm tra được gắn vào là:",
     ["101", "110", "011", "001"], C, False, "dãy bit ngắn"),
    ("Số trạm tối đa trên một đoạn 10BASE-T theo Bảng 4.10 là:",
     ["30", "100", "1024", "32"], T, False, "số tra bảng, phương án số"),
    ("Mạng 100 Mbit/s, dây 250 m, truy nhập CSMA/CD. Bức điện phải dài hơn:",
     ["25 bit", "250 bit", "2500 bit", "25 byte"], C, False, "giá trị tính"),
    ("Chuẩn truyền dẫn nào cho phép tốc độ lớn nhất?",
     ["RS-232", "RS-422", "RS-485", "TTY 20 mA"], T, False, "số trong tên chuẩn"),
    ("Which value is the AS-i bus cycle time with 31 slaves and no errors?",
     ["5 ms", "4,95 ms", "5,1 ms", "6,45 ms"], C, True, "tiếng Anh, ví dụ trong sách"),
    ("(Chọn 1 đáp án) Phát biểu nào sau đây KHÔNG đúng về CAN?",
     ["Mã căn cước dài 11 hoặc 29 bit", "Dữ liệu tối đa 8 byte", "Dùng phương pháp CSMA/CD", "Ô CRC dài 15 bit"],
     T, False, "phủ định, phương án có số"),
    ("Kênh truyền 3 kHz, tín hiệu 4 mức, không nhiễu. Tốc độ bit tối đa là:",
     ["6 kbit/s", "12 kbit/s", "24 kbit/s", "3 kbit/s"], C, False, "giá trị tính"),
    ("Theo giáo trình, mô hình FISCO giới hạn điện áp nguồn cấp ở mức nào?",
     ["9 V", "14 V", "17,5 V", "24 V"], T, False, "thông số chuẩn, phương án số"),
    ("Với m = 8 bit dữ liệu và p = 10⁻³, khi chiều dài bức điện tăng từ 11 lên 24 bit thì hiệu suất truyền:",
     ["Tăng", "Giảm", "Không đổi", "Không xác định được"], C, False, "so sánh, phương án chữ"),
]

# ---------------- câu nhiều đáp án: (đề, [(phương án, nhãn, amb)], nhóm bẫy)
MULTI = [
    ("(Chọn nhiều đáp án) Về CAN, những nhận định nào đúng?", [
        ("Khung chuẩn mang 8 byte dữ liệu dài 108 bit (chưa kể bit nhồi)", C, False),
        ("CAN dùng CSMA/CA với cơ chế phân xử theo từng bit", T, False),
        ("Ở 500 kbit/s, khung 108 bit mất 216 µs", C, False),
        ("Bit trội tương ứng mức logic 0", T, False)], "trộn"),
    ("[Nhiều đáp án] Xét Ethernet 10 Mbit/s. Những nhận định nào đúng?", [
        ("Khung MAC tối thiểu dài 64 byte", T, False),
        ("Khung 64 byte mất 51,2 µs", C, False),
        ("Gói dữ liệu 30 byte phải thêm 16 byte PAD", C, False),
        ("Dùng phương pháp truy nhập CSMA/CD", T, False)], "trộn"),
    ("(Select all that apply) Một bus 500 kbit/s dài 300 m dùng cáp polyethylen. Những nhận định nào đúng?", [
        ("Thời gian bit là 2 µs", C, False),
        ("Thời gian lan truyền là 1,5 µs", C, False),
        ("Bus thỏa điều kiện ràng buộc của CSMA/CA", C, False),
        ("PROFIBUS ở tốc độ này cho phép đoạn dài 400 m", T, False)], "trộn, số tra bảng"),
    ("Những phát biểu nào về PROFIBUS là SAI? (Chọn nhiều đáp án)", [
        ("Mỗi byte được truyền thành ký tự UART 11 bit", T, False),
        ("Bức điện 10 byte ở 1,5 Mbit/s mất khoảng 73 µs", C, False),
        ("PROFIBUS-PA dùng kỹ thuật truyền MBP theo IEC 61158-2", T, False),
        ("Ở 12 Mbit/s mỗi đoạn dài tối đa 1200 m", T, False)], "phủ định, trộn"),
    ("(Có thể có nhiều hơn một đáp án đúng) Về các phương pháp bảo toàn dữ liệu:", [
        ("Bit chẵn lẻ một chiều không phát hiện được 2 bit lỗi", T, False),
        ("Dãy 1011001 thêm bit parity lẻ thành 10110011", C, False),
        ("CRC dựa trên phép chia đa thức theo modulo 2", T, False),
        ("Với G = 1011, phần dư của 100110 là 110", C, False)], "trộn, dãy bit"),
    ("Câu hỏi nhiều lựa chọn: những nhận định nào về AS-i là đúng?", [
        ("Một mạng có tối đa 31 trạm tớ", T, False),
        ("Chu kỳ bus gồm 33 bức điện dài 4,95 ms", C, True),
        ("Thời gian bit là 6 µs", T, False),
        ("Một bức điện lỗi làm chu kỳ dài thêm 150 µs", C, False)], "trộn, ví dụ trong sách"),
    ("Select all correct statements about bit error rate and reliability.", [
        ("50 errors in 10⁶ bits gives p = 5·10⁻⁵", C, False),
        ("The worst possible bit error rate is 0.5", T, False),
        ("100-bit frames at 1200 bit/s with R = 10⁻⁶ give an MTBF of about one day", C, True),
        ("Typical fieldbuses use a Hamming distance of 4", T, False)], "tiếng Anh, trộn"),
    ("(Đánh dấu tất cả phương án đúng) Về truyền dẫn chênh lệch đối xứng RS-485:", [
        ("Tối đa 32 trạm trên một đoạn", T, False),
        ("V_A = 3 V, V_B = 1 V thì V_CM = 2 V", C, False),
        ("Bộ thu cần chênh lệch tối thiểu 200 mV", T, False),
        ("V_OS = 2 V, V_NOISE = 0,5 V, V_GPD = 1 V thì V_CM = 3,5 V", C, False)], "trộn, ký hiệu"),
    ("[Nhiều đáp án] Về cáp quang:", [
        ("Lõi có hệ số khúc xạ lớn hơn lớp bọc", T, False),
        ("n₁ = 1,5 và n₂ = 1,485 thì sin φ ≈ 0,21", C, False),
        ("Cáp quang không bị ảnh hưởng bởi nhiễu điện từ", T, False),
        ("10BASE-F cho phép đoạn dài 2000 m", T, False)], "trộn, số trong tên chuẩn"),
    ("Một hệ thống dùng tần số nhịp 2 MHz. Những nhận định nào đúng? (Chọn nhiều đáp án)", [
        ("Nếu mỗi nhịp truyền 1 bit thì tốc độ là 2 Mbit/s", C, False),
        ("Tốc độ baud luôn bằng tốc độ bit", T, False),
        ("Nếu mỗi nhịp truyền 4 bit thì thời gian bit là 125 ns", C, False),
        ("Tốc độ truyền tổng thể có thể lớn hơn nhiều tốc độ truyền thông tin hữu ích", T, False)], "dữ kiện ở thân đề"),
    ("(Chọn nhiều đáp án) Về nhồi bit:", [
        ("Mục đích là để dữ liệu không bị nhầm với cờ hiệu", T, False),
        ("11111111 sau khi nhồi bit là 111110111", C, False),
        ("Bên nhận gặp sáu bit 1 liên tiếp thì biết có lỗi", T, False),
        ("Chuỗi 0111110 được chèn đúng 1 bit", C, False)], "trộn, dãy bit"),
    ("Xét Modbus chế độ ASCII. Những nhận định nào đúng? [Nhiều đáp án]", [
        ("Khung bắt đầu bằng ký tự ':'", T, False),
        ("LRC của các byte 01H 03H 00H 0AH 00H 02H là F0H", C, False),
        ("Khung được kiểm lỗi bằng LRC", T, False),
        ("Mỗi byte được truyền thành 2 ký tự ASCII", T, False)], "giá trị hex"),
    ("Một trạm gửi bức điện 200 bit ở 9600 bit/s. Những phát biểu nào KHÔNG đúng? (Chọn nhiều đáp án)", [
        ("Thời gian gửi khoảng 20,8 ms", C, False),
        ("Với R = 10⁻⁸ thì MTBF khoảng 24 ngày", C, False),
        ("9600 bit/s là tốc độ thường gặp của RS-232", T, False),
        ("MTBF tỉ lệ nghịch với tỉ lệ lỗi còn lại", T, True)], "phủ định, dữ kiện ở thân đề"),
    ("(Select all that apply) Về hiệu suất truyền dữ liệu E = m·(1−p)ⁿ/n:", [
        ("Bức điện càng nhiều bit phụ trợ thì hiệu suất càng thấp", T, True),
        ("m = 16, n = 32, p = 10⁻³ thì E ≈ 0,48", C, False),
        ("Với m = 8, khung 24 bit kém hiệu quả hơn khung 11 bit", C, False),
        ("Ví dụ trong sách: n = 11, m = 8, p = 10⁻³ cho E = 0,72", C, True)], "so sánh, ví dụ trong sách"),
    ("Về các cấu trúc mạng, những nhận định nào đúng? (Chọn nhiều đáp án)", [
        ("Cấu trúc bus dùng chung một đường truyền", T, False),
        ("Cấu trúc mạch vòng có thể dùng phương pháp token-passing", T, False),
        ("Cấu trúc hình sao phụ thuộc vào trạm trung tâm", T, False),
        ("Cấu trúc cây là dạng mở rộng của cấu trúc bus", T, False)], "toàn lý thuyết"),
    ("Những đặc điểm nào là của Foundation Fieldbus H1? (Chọn nhiều đáp án)", [
        ("Tốc độ truyền 31,25 kbit/s", T, False),
        ("Đoạn mạng dài tối đa 1900 m", T, False),
        ("Cấp nguồn cho thiết bị qua bus", T, False),
        ("Dùng mã hóa Manchester", T, False)], "toàn lý thuyết có số"),
    ("[Nhiều đáp án] Ký tự UART 11 bit được truyền ở 19,2 kbit/s.", [
        ("Mỗi ký tự mất khoảng 573 µs", C, False),
        ("Hiệu suất ký tự 8/11 ≈ 72,7%", C, False),
        ("Bit chẵn lẻ đứng ngay sau 8 bit dữ liệu", T, False),
        ("Start bit luôn là 0", T, False)], "dữ kiện ở thân đề"),
    ("(Chọn nhiều đáp án) Một kênh truyền có băng thông 4 kHz.", [
        ("Không nhiễu, tín hiệu nhị phân: tối đa 8 kbit/s", C, False),
        ("Kênh có nhiễu thì giới hạn tốc độ theo công thức Shannon", T, False),
        ("S/N = 15 thì tốc độ tối đa 16 kbit/s", C, False),
        ("Băng thông là dải tần số tín hiệu mà kênh truyền được", T, False)], "trộn"),
    ("Những nhận định nào về INTERBUS là đúng? (Multiple answers)", [
        ("Khung có 100 byte dữ liệu cộng 6 byte phụ trợ dài 106 byte", C, False),
        ("INTERBUS dùng cấu trúc mạch vòng", T, False),
        ("Mỗi trạm đóng vai trò một bộ lặp", T, False),
        ("Hiệu suất khung 100/106 ≈ 94%", C, False)], "trộn"),
    ("(Chọn nhiều đáp án) Phát biểu nào đúng về CSMA/CD trong Ethernet?", [
        ("Khe thời gian bằng 512 thời gian bit", T, False),
        ("Ở 100 Mbit/s khe thời gian là 5,12 µs", C, False),
        ("Sau xung đột các trạm chờ một thời gian ngẫu nhiên theo BEB", T, False),
        ("Xác suất hai trạm xung đột tới lần thứ 4 là 0,015625", C, True)], "trộn, ví dụ trong sách"),
    ("Gửi đi thông tin 101101 với đa thức phát G = 1011. Chọn tất cả ý đúng.", [
        ("Thêm 3 bit 0 được dãy 101101000", C, False),
        ("CRC là phương pháp bảo toàn dữ liệu dựa trên phép chia đa thức", T, False),
        ("Phần dư dài 3 bit", C, True),
        ("Bên nhận chia ra dư khác 0 thì chắc chắn có lỗi", T, False)], "dữ kiện ở thân đề"),
    ("(Chọn nhiều đáp án) Về khoảng cách Hamming:", [
        ("1100110 và 1010101 có khoảng cách Hamming bằng 4", C, False),
        ("Các bus trường thông dụng có HD = 4", T, False),
        ("Bit chẵn lẻ một chiều có HD = 2", T, False),
        ("HD = 6 thì phát hiện chắc chắn 5 bit lỗi", C, True)], "trộn, quy tắc HD − 1"),
]

rows = []
for i, (s, lab, amb, trap) in enumerate(TF, 1):
    rows.append({"id": f"tf{i:02d}", "type": "tf", "question": f"(Đúng/sai) {s}", "options": {"A": "Đúng", "B": "Sai"},
                 "label": lab, "amb": amb, "trap": trap})
for i, (s, opts, lab, amb, trap) in enumerate(SINGLE, 1):
    rows.append({"id": f"sg{i:02d}", "type": "single", "question": s, "options": dict(zip("ABCD", opts)),
                 "label": lab, "amb": amb, "trap": trap})
for i, (s, opts, trap) in enumerate(MULTI, 1):
    rows.append({"id": f"mu{i:02d}", "type": "multi", "question": s, "options": {L: o[0] for L, o in zip("ABCD", opts)},
                 "option_labels": {L: o[1] for L, o in zip("ABCD", opts)},
                 "option_amb": {L: o[2] for L, o in zip("ABCD", opts)}, "trap": trap})
OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
n_units = len(TF) + len(SINGLE) + 4 * len(MULTI)
n_calc = sum(t[1] == C for t in TF) + sum(s[2] == C for s in SINGLE) + sum(o[1] == C for m in MULTI for o in m[1])
print(f"{len(rows)} câu ({len(TF)} tf, {len(SINGLE)} single, {len(MULTI)} multi), {n_units} đơn vị chấm, {n_calc} tính toán")
