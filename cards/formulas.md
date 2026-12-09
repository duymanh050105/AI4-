# Công thức trong giáo trình "Mạng truyền thông công nghiệp" (Hoàng Minh Sơn)

Knowledge card viết tay, dùng cho nhánh tính toán. Mọi công thức, trang và chunk đều lấy từ sách.
Dòng `@check BIỂU_THỨC => KẾT_QUẢ [~SAI_SỐ_TƯƠNG_ĐỐI]` được `tests/test_cards.py` tự tính lại bằng `python_calc`.
Ví dụ ghi "sách" là số liệu có trong sách; ví dụ ghi "tự suy" là phép tính áp công thức, sách không có số này.
Đã đối chiếu với bản in (PDF scan) ngày 08/12/2026: F01–F19 (trừ phần Shannon của F11). F14–F19 thêm sau khi rà các chỗ có công thức mà F01–F13 chưa có.

## Quy ước đổi đơn vị
- 1 byte = 8 bit. 1 µs = 10⁻⁶ s. 1 ms = 10⁻³ s. 1 kbit/s = 10³ bit/s. 1 Mbit/s = 10⁶ bit/s.
- Lượng dữ liệu theo sách (tr. 13): 1 kbit = 1024 bit, 1 Mbit = 1024 kbit, 1 Gbit = 1024 Mbit.
- Sách viết số thập phân bằng dấu phẩy (0,72) và dấu chấm phân cách nghìn (2.500 m, 200.000.000).
- 1 ngày = 86 400 s. Tốc độ ánh sáng trong chân không c = 300.000.000 m/s.

## F01. Thời gian bit (chu kỳ bit)
- Công thức: T_B = 1/v (v là tốc độ truyền bit/s); T_B = 1/f khi n = 1.
- Nguồn: c0040, tr. 18.
- Từ khóa: thời gian bit, chu kỳ bit, tốc độ truyền, nghịch đảo tốc độ, một bit kéo dài, bit kéo dài, độ dài một bit.
- Ví dụ (tự suy): v = 1 Mbit/s thì T_B = 1 µs.
- @check 1/1e6 => 1e-6 ~1e-9

## F02. Thời gian lan truyền tín hiệu
- Công thức: T_S = l/(k·c); k = 1/√ε (ε là hằng số điện môi lớp cách ly).
- Với cáp bọc polyethylen (ε = 2,3) sách lấy k ≈ 0,67 (cáp quang cũng dùng hệ số này), nên T_S (giây) = l (mét)/200.000.000.
- Nguồn: c0041, tr. 19. Lưu ý: 1/√2,3 = 0,659; sách ghi k ≈ 0,67 ở c0041 và c0140 nhưng viết 0,66 ở một dòng của c0136.
- Từ khóa: thời gian lan truyền, tốc độ lan truyền, hệ số vận tốc, hằng số điện môi.
- Ví dụ (tự suy): l = 1000 m thì T_S = 5 µs.
- @check 1000/200_000_000 => 5e-6 ~1e-9
- @check 1/sqrt(2.3) => 0.659 ~0.01

## F03. Điều kiện ràng buộc của CSMA/CD
- Điều kiện: thời gian gửi bức điện phải lớn hơn hai lần thời gian lan truyền: n/v > 2·T_S, tức l·v < 100.000.000·n (l: m, v: bit/s, n: bit).
- Suy ra chiều dài bức điện tối thiểu: n > l·v / 10⁸. Hiệu suất truyền thông rất thấp nếu dữ liệu cần trao đổi nhỏ.
- Nguồn: c0136 (tr. 64), c0540 (tr. 228–229, Ethernet).
- Từ khóa: CSMA/CD, điều kiện ràng buộc, chiều dài tối thiểu bức điện, xung đột, Ethernet, khung tối thiểu.
- Ví dụ (sách): Fast Ethernet 100 Mbit/s, dây 100 m thì bức điện không thể ngắn hơn 100 bit.
- Ví dụ (sách): 10 Mbit/s, 2.500 m thì bức điện phải dài hơn 250 bit (hay 32 byte); chuẩn 802.3 quy định khung tối thiểu 64 byte (51,2 µs).
- @check 100e6*100/1e8 => 100 ~1e-9
- @check 10e6*2500/1e8 => 250 ~1e-9
- @check 64*8/10e6 => 51.2e-6 ~1e-9

## F04. Điều kiện ràng buộc của CSMA/CA
- Điều kiện: thời gian bit lớn hơn hai lần thời gian lan truyền: 1/v > 2·T_S, tức l·v < 100.000.000. Không liên quan tới chiều dài tối thiểu bức điện.
- Nguồn: c0140, tr. 65.
- Từ khóa: CSMA/CA, điều kiện ràng buộc, chiều dài dây dẫn, tốc độ truyền, tránh xung đột, chiều dài tối đa, chiều dài bus.
- Ví dụ (sách): v = 1 Mbit/s thì dây dẫn phải ngắn hơn 100 m.
- @check 1e8/1e6 => 100 ~1e-9

## F05. Thời gian trung bình giữa hai lần lỗi (MTBF)
- Công thức: T_MTBF = n/(v·R); n: chiều dài bức điện (bit), v: tốc độ truyền (bit/s), R: tỉ lệ lỗi còn lại.
- Nguồn: c0146, tr. 68.
- Từ khóa: MTBF, thời gian trung bình giữa hai lần lỗi, tỉ lệ lỗi còn lại, tỉ lệ bit lỗi.
- Ví dụ (sách): n = 100 bit, v = 1200 bit/s: R = 10⁻⁶ thì khoảng 1 ngày; R = 10⁻¹⁰ thì 26 năm; R = 10⁻¹⁴ thì 260 000 năm.
- @check 100/(1200*1e-6)/86400 => 1 ~0.1
- @check 100/(1200*1e-10)/86400/365 => 26 ~0.05
- @check 100/(1200*1e-14)/86400/365 => 260000 ~0.05

## F06. Hiệu suất truyền dữ liệu
- Công thức: E = m·(1−p)ⁿ/n; m: số bit dữ liệu trong bức điện, n: chiều dài bức điện (bit), p: tỉ lệ bit lỗi.
- Nguồn: c0149 (công thức), c0151, c0152, c0153 (bài giải mẫu 1–3), tr. 69.
- Từ khóa: hiệu suất truyền dữ liệu, E, bit dữ liệu, bức điện, tỉ lệ bit lỗi, hiệu suất truyền.
- Ví dụ (sách, p = 10⁻³, m = 8): n = 11 cho E = 0,72; n = 24 cho E = 0,325; n = 19 cho E = 0,413.
- @check 8*(1-1e-3)**11/11 => 0.72 ~0.01
- @check 8*(1-1e-3)**24/24 => 0.325 ~0.01
- @check 8*(1-1e-3)**19/19 => 0.413 ~0.01

## F07. Bit chẵn lẻ (parity) một chiều
- Quy tắc: thêm 1 bit p sao cho tổng số bit 1 (kể cả p) là chẵn (parity chẵn) hoặc lẻ (parity lẻ).
- Khoảng cách Hamming luôn bằng 2: phát hiện chắc chắn 1 bit lỗi; 2 bit lỗi không phát hiện được.
- Nguồn: c0155 (tr. 70), c0157. Dùng hàm `parity(bits, even=True)`.
- Từ khóa: parity, bit chẵn lẻ, parity chẵn, parity lẻ, khoảng cách Hamming, chẵn lẻ một chiều, kiểm tra chẵn lẻ.
- Ví dụ (sách): 1001101 với parity chẵn gửi đi 10011010.
- @check parity('1001101') => '10011010'
- @check parity('1001101', even=False) => '10011011'

## F08. Bit chẵn lẻ hai chiều (bảo toàn khối)
- Quy tắc: sắp thông tin thành khối (sách chọn 7 hàng × 7 cột), thêm parity cho từng hàng và từng cột; ô góc tính theo hàng hoặc cột đều như nhau.
- Khoảng cách Hamming = 4. Một bit lỗi phát hiện được và định vị được (giao của hàng sai và cột sai) nên sửa được. Bốn bit lỗi nằm ở bốn góc của một hình chữ nhật không bị phát hiện.
- Nguồn: c0158 (bảng không lỗi), c0160 (1 bit lỗi), c0164 (4 bit lỗi), tr. 71–72. Dùng hàm `parity_2d(rows, even=True)`.
- Từ khóa: parity hai chiều, bit chẵn lẻ 2 chiều, bảo toàn khối, khoảng cách Hamming, định vị lỗi.
- Ví dụ (sách): hàng 1 của bảng là 0100101 thêm parity thành 01001011; hàng parity cột đầu tiên là 0.
- @check parity_2d(['0100101','1001000','1110111','0101010','1111011','0001111','1100110'])[0] => '01001011'
- @check parity_2d(['0100101','1001000','1110111','0101010','1111011','0001111','1100110'])[7] => '01000100'

## F09. CRC (Cyclic Redundancy Check)
- Các bước: (1) viết đa thức phát G bậc n thành dãy bit (x³+x+1 là 1011); (2) thêm n bit 0 vào thông tin nguồn I để được P; (3) chia P cho G bằng phép trừ không nhớ (XOR); (4) phần dư R (n bit) thay vào n bit 0, được D = P + R gửi đi; (5) bên nhận chia D' cho G, dư khác 0 thì chắc chắn lỗi.
- Nguồn: c0168 (tr. 73), c0169 (tr. 74). Dùng hàm `crc_remainder(data, generator)`.
- Từ khóa: CRC, phần dư, đa thức phát, đa thức G, checksum, chia nhị phân, đa thức sinh, G(x).
- Ví dụ (sách): I = 110101, G = 1011 thì P = 110101000, R = 111, D = 110101111; bên nhận chia D' cho G dư 000.
- @check crc_remainder('110101','1011') => '111'
- @check crc_remainder('110101111','1011') => '000'

## F10. Nhồi bit (bit stuffing)
- Quy tắc (n = 5 như CAN-Bus): bên gửi cứ gặp n bit 1 liên tiếp thì chèn một bit 0 ngay sau; bên nhận gặp n bit 1 rồi bit 0 thì bỏ bit 0 đó, nếu bit tiếp theo là 1 thì chắc chắn lỗi.
- Nguồn: c0172, tr. 75–76. Dùng hàm `bit_stuff(bits, n=5)`.
- Từ khóa: nhồi bit, bit stuffing, cờ hiệu, chuỗi bit 1 liên tiếp, CAN-Bus.
- Ví dụ (sách): I = 0111111 thì gửi đi D = 01111101 (bit 0 được chèn sau năm bit 1).
- Ví dụ (tự suy theo quy tắc): 0111111110 thì 01111101110.
- @check bit_stuff('0111111') => '01111101'
- @check bit_stuff('0111111110') => '01111101110'

## F11. Tốc độ bit tối đa của kênh truyền (Nyquist, Shannon)
- Công thức, kênh không nhiễu (Nyquist): tốc độ bit tối đa = 2H·log₂X (bit/s); H: băng thông (Hz), X: số mức trạng thái tín hiệu. Tín hiệu nhị phân X = 2 thì tốc độ không vượt quá 2H.
- Công thức, kênh có nhiễu (Shannon): tốc độ bit tối đa = H·log₂(1 + S/N), S/N là tỉ lệ tín hiệu-nhiễu (không phải dB).
- Nguồn: c0245, tr. 102.
- Từ khóa: Nyquist, Shannon, băng thông, tốc độ bit tối đa, tỉ lệ tín hiệu nhiễu, kênh truyền, mức tín hiệu, tốc độ truyền tối đa, dung lượng kênh.
- Ví dụ (tự suy): H = 3 kHz, X = 4 thì 12 kbit/s. H = 3 kHz, S/N = 1000 thì khoảng 29,9 kbit/s.
- @check 2*3000*log2(4) => 12000 ~1e-9
- @check 3000*log2(1+1000) => 29901.7 ~0.001

## F12. Thời gian chu kỳ bus AS-i
- Công thức: chu kỳ bus = (số bức điện trong chu kỳ) × 25 bit × 6 µs/bit. Với 31 trạm tớ không lỗi có 33 bức điện (kể cả 2 bức điện thông báo tham số).
- Mỗi bức điện lỗi phải gửi lại làm tăng thêm một bức điện trong chu kỳ.
- Nguồn: c0499, tr. 210–211.
- Từ khóa: AS-i, chu kỳ bus, bức điện, 25 bit, 6 µs, gửi lại.
- Ví dụ (sách): 33 bức điện thì 4,95 ms; 34 bức điện (một bức điện lỗi) thì 5,1 ms; 43 bức điện (mười bức điện lỗi) thì 6,45 ms.
- @check 33*25*6e-6*1000 => 4.95 ~1e-6
- @check 34*25*6e-6*1000 => 5.1 ~1e-6
- @check 43*25*6e-6*1000 => 6.45 ~1e-6

## F13. Hiệu suất Ethernet và thuật toán BEB
- Công thức: hiệu suất tối ưu = 1/(1 + 2·e·v·l/(c·n)); e: số khe thời gian tranh chấp tối ưu trên một khung, v: tốc độ truyền, l: chiều dài dây, c: tốc độ lan truyền tín hiệu, n: chiều dài khung trung bình (bit). Tăng tốc độ hoặc khoảng cách đều làm giảm hiệu suất tối ưu.
- Công thức BEB, hai trạm xung đột: xác suất xung đột tới lần thứ 2 là 0,5; với i > 2 thì p(i) = p(i−1)/2^(i−1): lần 3 là 0,125, lần 4 là 0,015625.
- Nguồn: c0543, c0544, tr. 230–231.
- Từ khóa: Ethernet, hiệu suất tối ưu, BEB, xung đột, xác suất xung đột, khe thời gian.
- @check 0.5/2**2 => 0.125 ~1e-9
- @check 0.5/2**2/2**3 => 0.015625 ~1e-9

## F14. Lượng thông tin và đơn vị dữ liệu
- Công thức: phân biệt một giá trị trong N giá trị cần log₂N bit (làm tròn lên); một ký tự trong bảng 256 ký tự cần 8 bit, nên thông báo k ký tự cần 8·k bit.
- Theo sách: 1 kbit = 1024 bit, 1 Mbit = 1024 kbit, 1 Gbit = 1024 Mbit (đơn vị LƯỢNG DỮ LIỆU). Sách không nói rõ quy ước cho tốc độ truyền; với kbit/s, Mbit/s dự án dùng 10³, 10⁶.
- Nguồn: c0026, tr. 12–13.
- Từ khóa: lượng thông tin, số bit cần, cần bao nhiêu bit, kbit, 1024 bit, phân biệt màu, trạng thái khác nhau, cần mấy bit, biểu diễn.
- Ví dụ (sách): đúng/sai cần 1 bit; 16 màu cần 4 bit; 256 màu cần 8 bit; "Hello" (5 ký tự) cần 40 bit.
- @check math.ceil(log2(16)) => 4
- @check math.ceil(log2(256)) => 8
- @check 5*8 => 40
- @check 1024*1024 => 1048576

## F15. Tốc độ truyền (tốc độ bit) và tốc độ baud
- Công thức: v = f·n; f: tần số nhịp (Hz), n: số bit truyền trong một nhịp. Mỗi nhịp một bit thì v = f.
- Tốc độ baud = số lần tín hiệu thay đổi giá trị tham số thông tin trong một giây (đơn vị Baud). Chỉ khi mã hóa dùng hai trạng thái tín hiệu và trạng thái thay đổi luân phiên sau mỗi nhịp thì tốc độ bit mới bằng tốc độ baud (1 Baud tương đương 1 bit/s).
- Phân biệt tốc độ truyền thông tin hữu ích và tốc độ truyền tổng thể (có thông tin phụ trợ, overhead): tổng thể có thể lớn hơn rất nhiều.
- Nguồn: c0039, tr. 18.
- Từ khóa: tốc độ baud, baud, tốc độ bit, tần số nhịp, bit trong một nhịp, overhead.
- Ví dụ (tự suy): f = 1 MHz, n = 2 bit/nhịp thì v = 2 Mbit/s.
- @check 1e6*2 => 2e6 ~1e-9

## F16. Khoảng cách Hamming và tỉ lệ bit lỗi
- Quy tắc: nếu phát hiện chắc chắn được k bit lỗi trong một bức điện thì HD = k + 1, tức phát hiện chắc chắn HD − 1 bit lỗi. HD là số bit lỗi tối thiểu mà KHÔNG đảm bảo chắc chắn phát hiện được.
- Giá trị trong sách: parity 1 chiều HD = 2 (giá trị tối thiểu một phương pháp truyền đòi hỏi); bus trường thông dụng HD = 4; hệ thống độ tin cậy rất cao HD = 6. Số bit lỗi chắc chắn phát hiện được không bao giờ lớn hơn lượng thông tin phụ trợ dùng để kiểm lỗi.
- Tỉ lệ bit lỗi p = số bit lỗi / tổng số bit truyền (xác suất một bit bị lỗi). p xấu nhất là 0,5 (không phải 1); p = 10⁻⁴ là giá trị thường chấp nhận được.
- Khoảng cách Hamming giữa hai từ mã: dùng hàm `hamming_distance(a, b)`.
- Nguồn: c0148 (tr. 68–69), c0144 (tr. 67–68).
- Từ khóa: khoảng cách Hamming, HD, số bit lỗi phát hiện được, số bit lỗi, phát hiện một cách chắc chắn, phát hiện chắc chắn, tỉ lệ bit lỗi, độ bền vững mã.
- Ví dụ (sách): phát hiện chắc chắn 1 lỗi (parity 1 chiều) thì HD = 2. Ví dụ (tự suy): HD = 4 thì phát hiện chắc chắn 3 bit lỗi.
- @check 1+1 => 2
- @check 4-1 => 3
- @check hamming_distance('1011101','1001001') => 2

## F17. Điện áp trong truyền dẫn chênh lệch đối xứng
- Công thức: V_CM = V_OS + V_NOISE + V_GPD; V_CM (điện áp chế độ chung) cũng bằng giá trị trung bình điện áp hai dây, (V_A + V_B)/2.
- V_OD: điện áp chênh lệch đầu ra (điện áp đầu cuối V_T), tối thiểu 1,5 V tại đầu ra bộ kích thích; bộ thu chỉ cần 200 mV để xác định trạng thái logic. V_OS: điện áp dịch của bộ kích thích (= V_OC). V_GPD: chênh lệch điện áp đất giữa các trạm.
- Nguồn: c0197, tr. 84–85.
- Từ khóa: điện áp chế độ chung, V_CM, V_OS, V_OD, V_GPD, nhiễu, chênh lệch điện áp đất, truyền dẫn chênh lệch.
- Ví dụ (tự suy): V_OS = 2,5 V, V_NOISE = 0,5 V, V_GPD = 1 V thì V_CM = 4 V.
- @check 2.5+0.5+1 => 4
- @check (3+1)/2 => 2

## F18. Cáp quang: điều kiện phản xạ toàn phần và góc lệch
- Công thức (theo sách): α ≥ arctan(n₁/n₂), α là góc lệch của tia tới so với đường trực giao; n₁ (lõi) thường lớn hơn n₂ khoảng 1%. Góc lệch φ của tia sáng so với chiều dọc cáp: sin φ = √(n₁² − n₂²).
- Cảnh báo: theo vật lý, điều kiện phản xạ toàn phần là sin α ≥ n₂/n₁ (arcsin, không phải arctan). Với n₁ = 1,01·n₂ sách cho α ≥ 45,3°, còn vật lý cho khoảng 81,9°. Câu hỏi bám sách thì dùng công thức của sách.
- Nguồn: c0262 (tr. 107–108), c0264 (tr. 108).
- Từ khóa: cáp quang, phản xạ toàn phần, hệ số khúc xạ, góc lệch, arctan, sin φ.
- Ví dụ (tự suy): n₁ = 1,5, n₂ = 1,485 thì α ≥ 45,29°; sin φ = 0,2116, φ ≈ 12,2°.
- @check math.degrees(math.atan(1.5/1.485)) => 45.29 ~0.001
- @check sqrt(1.5**2-1.485**2) => 0.2116 ~0.001

## F19. Khung CAN và khung Ethernet: độ dài, đa thức CRC
- Công thức (khung dữ liệu CAN, Hình 4.11): khởi đầu 1 bit + phân xử 12 bit (chuẩn) hoặc 32 bit (mở rộng) + điều khiển 6 bit + dữ liệu 0–64 bit (0–8 byte) + CRC 15 bit + 1 bit phân cách + ACK 2 bit + kết thúc 7 bit. Tổng (tự suy, chưa kể bit nhồi và khoảng cách khung): 44 + 8·d bit (chuẩn), 64 + 8·d bit (mở rộng), d là số byte dữ liệu.
- Đa thức CRC của CAN: G = X¹⁵ + X¹⁴ + X¹⁰ + X⁸ + X⁷ + X⁴ + X³ + 1, dãy bit '1100010110011001'.
- Khung MAC Ethernet (Hình 4.43), độ dài khung tính từ địa chỉ đích đến FCS: địa chỉ đích 6 (hoặc 2) + địa chỉ nguồn 6 (hoặc 2) + độ dài/kiểu gói 2 + dữ liệu 46–1500 (thiếu thì thêm PAD) + FCS 4 = 64–1518 byte. Khung tối thiểu 64 byte (51,2 µs ở 10 Mbit/s) nên ô dữ liệu tối thiểu = 64 − (6 + 6 + 2 + 4) = 46 byte. Đứng trước khung còn mở đầu 7 byte (55H) và SFD 1 byte (D5H, 10101011), hai phần này KHÔNG tính vào độ dài khung, đừng trừ chúng.
- Mở đầu 56 bit ở 10 Mbit/s mất 5,6 µs. Khe thời gian (2,5 km, bốn bộ lặp) là 512 thời gian bit = 51,2 µs. Địa chỉ 46 bit cho khoảng 7·10¹³ địa chỉ.
- Đa thức CRC-32 của Ethernet: x³² + x²⁶ + x²³ + x²² + x¹⁶ + x¹² + x¹¹ + x¹⁰ + x⁸ + x⁷ + x⁵ + x⁴ + x² + x + 1, dãy bit '100000100110000010001110110110111'. Dùng `crc_remainder(data, G)` với dãy bit này.
- Nguồn: c0401, c0402 (tr. 165–166, CAN); c0539, c0540, c0541 (tr. 228–229, Ethernet).
- Từ khóa: khung CAN, khung dữ liệu CAN, độ dài khung, CRC 15, CRC 32, khung MAC, khung Ethernet, PAD, SFD, ô dữ liệu tối thiểu, khe thời gian, CAN, đa thức CRC, CRC-15, CRC-32.
- Ví dụ (sách): khung tối thiểu 64 byte = 6 + 6 + 2 + 46 + 4; mở đầu 56 bit = 5,6 µs; 512 bit = 51,2 µs.
- Ví dụ (tự suy): khung CAN chuẩn 8 byte dữ liệu dài 108 bit.
- @check 6+6+2+46+4 => 64
- @check 56/10e6 => 5.6e-6 ~1e-9
- @check 512/10e6 => 51.2e-6 ~1e-9
- @check 2**46 => 7e13 ~0.01
- @check 1+12+6+8*8+15+1+2+7 => 108
- @check len('1100010110011001')-1 => 15
- @check len('100000100110000010001110110110111')-1 => 32
