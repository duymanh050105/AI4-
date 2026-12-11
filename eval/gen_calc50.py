"""Sinh bộ 50 câu nhiều đáp án, nặng phần tính toán: eval/dev_calc50.jsonl.

  python3 eval/gen_calc50.py

Mọi giá trị số đều được tính bằng code bên dưới (cài độc lập, không gọi agent.tools),
mỗi phương án mang cờ đúng/sai do chính phép tính quyết định, nên đáp án chuẩn không phụ thuộc vào tay người soạn.
Công thức theo cards/formulas.md (F01–F19) và giáo trình Hoàng Minh Sơn.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "dev_calc50.jsonl"


# ---------- tiện ích ----------
def vn(x, nd=None):
    """Số kiểu Việt Nam: dấu phẩy thập phân, dấu chấm hàng nghìn."""
    if nd is None:
        s = f"{x:,.10f}".rstrip("0").rstrip(".") if isinstance(x, float) else f"{x:,}"
    else:
        s = f"{x:,.{nd}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def parity(bits, even=True):
    ones = bits.count("1")
    p = ones % 2 if even else 1 - ones % 2
    return bits + str(p)


def crc_rem(data, gen):
    n = len(gen) - 1
    a = list(data + "0" * n)
    for i in range(len(data)):
        if a[i] == "1":
            for j, g in enumerate(gen):
                a[i + j] = str(int(a[i + j]) ^ int(g))
    return "".join(a[-n:])


def crc_check(frame, gen):
    n = len(gen) - 1
    a = list(frame)
    for i in range(len(frame) - n):
        if a[i] == "1":
            for j, g in enumerate(gen):
                a[i + j] = str(int(a[i + j]) ^ int(g))
    return "".join(a[-n:])


def stuff(bits, n=5):
    out, run = [], 0
    for b in bits:
        out.append(b)
        run = run + 1 if b == "1" else 0
        if run == n:
            out.append("0")
            run = 0
    return "".join(out)


def hd(a, b):
    return sum(x != y for x, y in zip(a, b))


def eff(m, n, p):
    return m * (1 - p) ** n / n


ANN = ["(Chọn nhiều đáp án)", "(Select all that apply)", "[Nhiều đáp án]",
       "(Có thể có nhiều hơn một đáp án đúng)", "(Đánh dấu tất cả phương án đúng)"]
Q = []


def add(stem, opts, kind="calc", asks_false=False, note=""):
    """opts: list[(text, truth)]. asks_false: đề hỏi phương án SAI, đáp án là các phương án có truth=False."""
    letters = "ABCDE"[: len(opts)]
    ans = [L for L, (_, t) in zip(letters, opts) if (not t if asks_false else t)]
    assert ans, stem
    i = len(Q) + 1
    ann = ANN[i % len(ANN)]
    q = f"Câu {i}. {ann} {stem}\n" + "\n".join(f"{L}. {t}" for L, (t, _) in zip(letters, opts))
    Q.append({"id": f"c50_{i:02d}", "question": q, "options": {L: t for L, (t, _) in zip(letters, opts)},
              "answer": ans, "qtype": "multi", "is_multi": True, "asks_false": asks_false,
              "style": "negative" if asks_false else "positive", "kind": kind, "annotation": ann,
              "n_options": len(opts), "note": note})


# ================= F01, F15: thời gian bit, tốc độ bit =================
add("Áp dụng công thức thời gian bit T_B = 1/v, những kết quả nào sau đây đúng?", [
    (f"v = 250 kbit/s thì T_B = {vn(1/250e3*1e6)} µs", True),
    (f"v = 2 Mbit/s thì T_B = {vn(1/2e6*1e6)} µs", True),
    ("v = 125 kbit/s thì T_B = 80 µs", 1/125e3*1e6 == 80),
    (f"v = 31,25 kbit/s thì T_B = {vn(1/31.25e3*1e6)} µs", True)])

add("Một hệ thống truyền có tần số nhịp f = 4 MHz, mỗi nhịp truyền n = 2 bit. Những nhận định nào đúng?", [
    ("Tốc độ truyền v = 8 Mbit/s", 4e6*2 == 8e6),
    ("Tốc độ truyền v = 2 Mbit/s", 4e6/2 == 8e6),
    (f"Thời gian bit T_B = {vn(1/8e6*1e9)} ns", True),
    ("Trong 1 ms truyền được 8000 bit", 8e6*1e-3 == 8000)])

add("Một hệ thống có tần số nhịp 9600 Hz. Những kết quả nào đúng?", [
    ("Nếu mỗi nhịp truyền 1 bit thì v = 9600 bit/s", True),
    ("Nếu mỗi nhịp truyền 3 bit thì v = 28.800 bit/s", 9600*3 == 28800),
    ("Nếu mỗi nhịp truyền 2 bit thì v = 4800 bit/s", 9600*2 == 4800),
    (f"Nếu mỗi nhịp truyền 1 bit thì thời gian bit xấp xỉ {vn(1/9600*1e6, 1)} µs", True)])

# ================= F02: thời gian lan truyền =================
add("Cáp có lớp cách ly polyethylen (k ≈ 0,67, tốc độ lan truyền khoảng 200.000.000 m/s). Những giá trị thời gian lan truyền T_S nào đúng?", [
    (f"l = 600 m thì T_S = {vn(600/2e8*1e6)} µs", True),
    (f"l = 4 km thì T_S = {vn(4000/2e8*1e6)} µs", True),
    ("l = 2 km thì T_S = 1 µs", 2000/2e8*1e6 == 1),
    (f"l = 100 m thì T_S = {vn(100/2e8*1e9)} ns", True)])

add("Một tuyến cáp polyethylen dài 1.200 m. Những nhận định nào sau đây SAI?", [
    (f"Thời gian lan truyền T_S = {vn(1200/2e8*1e6)} µs", True),
    (f"Nếu dùng tốc độ ánh sáng trong chân không thì T_S = {vn(1200/3e8*1e6)} µs, nhỏ hơn giá trị theo sách", True),
    (f"Thời gian để tín hiệu đi và về (2·T_S) là {vn(2*1200/2e8*1e6)} µs", True),
    ("Hệ số k = 1/√ε với ε = 2,3 xấp xỉ 0,9", abs(1/math.sqrt(2.3) - 0.9) < 0.05)], asks_false=True)

# ================= F03: CSMA/CD =================
add("Theo điều kiện ràng buộc của CSMA/CD (l·v < 10⁸·n), chiều dài tối thiểu của bức điện trong các trường hợp sau là bao nhiêu?", [
    (f"l = 500 m, v = 10 Mbit/s: n > {500*10e6/1e8:.0f} bit", True),
    (f"l = 200 m, v = 100 Mbit/s: n > {200*100e6/1e8:.0f} bit", True),
    ("l = 300 m, v = 20 Mbit/s: n > 600 bit", 300*20e6/1e8 == 600),
    (f"l = 1.000 m, v = 1 Gbit/s: n > {vn(int(1000*1e9/1e8))} bit", True)])

add("Một mạng CSMA/CD có bức điện ngắn nhất dài 512 bit, tốc độ 10 Mbit/s. Những nhận định nào đúng?", [
    (f"Chiều dài dây tối đa thỏa điều kiện là {vn(int(512*1e8/10e6))} m", True),
    (f"Thời gian gửi bức điện ngắn nhất là {vn(512/10e6*1e6)} µs", True),
    ("Nếu tăng tốc độ lên 100 Mbit/s mà giữ bức điện 512 bit thì chiều dài dây tối đa tăng lên 51.200 m", False),
    (f"Ở 100 Mbit/s với bức điện 512 bit, chiều dài dây tối đa là {512*1e8/100e6:.0f} m", True)])

# ================= F04: CSMA/CA =================
add("Theo điều kiện ràng buộc của CSMA/CA (l·v < 10⁸), chiều dài dây dẫn tối đa ứng với các tốc độ sau là bao nhiêu?", [
    (f"500 kbit/s: dưới {1e8/500e3:.0f} m", True),
    (f"2 Mbit/s: dưới {1e8/2e6:.0f} m", True),
    ("250 kbit/s: dưới 40 m", 1e8/250e3 == 40),
    (f"100 kbit/s: dưới {vn(int(1e8/100e3))} m", True)])

add("So sánh CSMA/CD và CSMA/CA với cùng tốc độ 1 Mbit/s, cáp polyethylen. Những nhận định nào đúng?", [
    ("Với CSMA/CA, dây dẫn phải ngắn hơn 100 m", 1e8/1e6 == 100),
    ("Với CSMA/CD, dây dài 400 m thì bức điện phải dài hơn 4 bit", 400*1e6/1e8 == 4),
    ("Điều kiện CSMA/CA phụ thuộc vào chiều dài tối thiểu của bức điện", False),
    ("Với CSMA/CA, dây 50 m ở tốc độ 1 Mbit/s thỏa điều kiện ràng buộc", 50*1e6 < 1e8)])

# ================= F05: MTBF =================
n, v = 200, 9600
add(f"Bức điện dài n = {n} bit, tốc độ v = {v} bit/s. Thời gian trung bình giữa hai lần lỗi T_MTBF = n/(v·R). Những kết quả nào đúng?", [
    (f"R = 10⁻⁶: T_MTBF ≈ {vn(n/(v*1e-6)/3600, 1)} giờ", True),
    (f"R = 10⁻⁸: T_MTBF ≈ {vn(n/(v*1e-8)/86400, 1)} ngày", True),
    (f"R = 10⁻¹⁰: T_MTBF ≈ {vn(n/(v*1e-10)/86400/365, 1)} năm", True),
    ("R = 10⁻⁶: T_MTBF ≈ 20,8 giây", abs(n/(v*1e-6) - 20.8) < 1)])

add("Theo ví dụ trong giáo trình, bức điện 100 bit truyền với tốc độ 1200 bit/s. Những nhận định nào đúng?", [
    ("R = 10⁻⁶ cho T_MTBF khoảng 1 ngày", abs(100/(1200*1e-6)/86400 - 1) < 0.1),
    ("R = 10⁻¹⁰ cho T_MTBF khoảng 26 năm", abs(100/(1200*1e-10)/86400/365 - 26) < 1),
    ("R = 10⁻¹⁴ cho T_MTBF khoảng 2.600 năm", abs(100/(1200*1e-14)/86400/365 - 2600) < 100),
    ("Nếu tăng tốc độ lên 2400 bit/s (giữ R = 10⁻⁶) thì T_MTBF giảm còn khoảng nửa ngày", abs(100/(2400*1e-6)/86400 - 0.5) < 0.05)])

# ================= F06: hiệu suất =================
add("Hiệu suất truyền dữ liệu E = m·(1−p)ⁿ/n với p = 10⁻³. Những kết quả nào đúng (làm tròn 3 chữ số)?", [
    (f"m = 16, n = 32: E ≈ {vn(eff(16,32,1e-3),3)}", True),
    (f"m = 8, n = 12: E ≈ {vn(eff(8,12,1e-3),3)}", True),
    ("m = 64, n = 108: E ≈ 0,593", round(eff(64,108,1e-3),3) == 0.593),
    ("m = 8, n = 11: E ≈ 0,8", round(eff(8,11,1e-3),3) == 0.8)])

add("Một bức điện dài n = 20 bit chứa m = 16 bit dữ liệu. Những nhận định nào đúng về hiệu suất E?", [
    (f"Với p = 0 thì E = {vn(eff(16,20,0),1)}", True),
    (f"Với p = 10⁻² thì E ≈ {vn(eff(16,20,1e-2),3)}", True),
    (f"Với p = 10⁻³ thì E ≈ {vn(eff(16,20,1e-3),3)}", True),
    ("Tỉ lệ bit lỗi càng lớn thì E càng lớn", False)])

add("Cùng tỉ lệ bit lỗi p = 10⁻³, xét các khung có 8 bit dữ liệu. Những nhận định nào SAI?", [
    (f"Khung 11 bit có E ≈ {vn(eff(8,11,1e-3),2)}", True),
    (f"Khung 19 bit có E ≈ {vn(eff(8,19,1e-3),3)}", True),
    ("Khung 24 bit có hiệu suất cao hơn khung 19 bit", eff(8,24,1e-3) > eff(8,19,1e-3)),
    ("Khung 24 bit có E ≈ 0,5", round(eff(8,24,1e-3),1) == 0.5)], asks_false=True)

# ================= F07: parity 1 chiều =================
add("Thêm bit chẵn lẻ vào cuối dãy bit nguồn. Những dãy bit gửi đi nào đúng?", [
    (f"1101001, parity chẵn: {parity('1101001')}", True),
    (f"1101001, parity lẻ: {parity('1101001', False)}", True),
    ("0000000, parity chẵn: 00000001", parity("0000000") == "00000001"),
    (f"1111111, parity lẻ: {parity('1111111', False)}", True)])

add("Dãy 0110110 được bảo toàn bằng parity chẵn và gửi đi. Những nhận định nào đúng?", [
    (f"Dãy gửi đi là {parity('0110110')}", True),
    ("Nếu một bit bị đảo trên đường truyền, bên nhận chắc chắn phát hiện được lỗi", True),
    ("Nếu hai bit bị đảo, bên nhận chắc chắn phát hiện được lỗi", False),
    ("Khoảng cách Hamming của phương pháp này bằng 2", True)])

add("Bên nhận dùng parity chẵn (bit cuối là bit parity). Những dãy nhận được nào chắc chắn có lỗi?", [
    ("10110010", "10110010".count("1") % 2 == 1),
    ("11100110", "11100110".count("1") % 2 == 1),
    ("01010101", "01010101".count("1") % 2 == 1),
    ("00011100", "00011100".count("1") % 2 == 1)])

# ================= F08: parity 2 chiều =================
rows = ["1011", "0110", "1110"]
r2 = [parity(r) for r in rows]
col = "".join(str(sum(int(r[j]) for r in r2) % 2) for j in range(5))
add("Khối dữ liệu 3 hàng × 4 cột (1011 / 0110 / 1110) được bảo toàn bằng parity chẵn hai chiều. Những nhận định nào đúng?", [
    (f"Hàng 1 sau khi thêm parity là {r2[0]}", True),
    (f"Hàng 3 sau khi thêm parity là {r2[2]}", True),
    (f"Hàng parity cột (kể cả ô góc) là {col}", True),
    ("Phương pháp này có khoảng cách Hamming bằng 2", False)])

add("Về bit chẵn lẻ hai chiều (bảo toàn khối), những nhận định nào đúng?", [
    ("Khoảng cách Hamming bằng 4, nên phát hiện chắc chắn 3 bit lỗi", True),
    ("Một bit lỗi được định vị tại giao của hàng sai và cột sai nên có thể sửa được", True),
    ("Bốn bit lỗi ở bốn góc một hình chữ nhật luôn bị phát hiện", False),
    ("Ô góc tính theo hàng hay theo cột cho cùng kết quả", True)], kind="lookup")

# ================= F09: CRC =================
I, G = "100100", "1101"
R = crc_rem(I, G)
add(f"Thông tin nguồn I = {I}, đa thức phát G = x³ + x² + 1. Những nhận định nào đúng theo phương pháp CRC?", [
    (f"Dãy G viết dạng bit là 1101", True),
    (f"Dãy P sau khi thêm 3 bit 0 là {I}000", True),
    (f"Phần dư R = {R}", True),
    (f"Dãy gửi đi D = {I}{'111' if R != '111' else '000'}", False)])

I2, G2 = "1010011", "1011"
R2 = crc_rem(I2, G2)
add(f"Thông tin nguồn I = {I2}, đa thức phát G = x³ + x + 1. Những kết quả nào đúng?", [
    (f"Phần dư R = {R2}", True),
    (f"Dãy gửi đi D = {I2}{R2}", True),
    (f"Bên nhận chia D cho G (khi không lỗi) được dư {crc_check(I2+R2, G2)}", True),
    (f"Dãy gửi đi dài {len(I2)+4} bit", False)])

D_ok = "110101111"
D_bad1 = "110100111"
D_bad2 = "100101111"
add("Bên nhận dùng G = 1011 kiểm tra các dãy nhận được D'. Những dãy nào chắc chắn bị lỗi?", [
    (f"{D_ok}", crc_check(D_ok, "1011") != "000"),
    (f"{D_bad1}", crc_check(D_bad1, "1011") != "000"),
    (f"{D_bad2}", crc_check(D_bad2, "1011") != "000"),
    (f"{'1010011' + crc_rem('1010011', '1011')}", crc_check('1010011' + crc_rem('1010011', '1011'), "1011") != "000")])

I3, G3 = "11010011101100", "1011"
add(f"Tính CRC cho I = {I3} với G = 1011, và I = 1101 với G = 10011 (x⁴ + x + 1). Những kết quả nào đúng?", [
    (f"Với G = 1011, R = {crc_rem(I3, G3)}", True),
    (f"Với G = 10011, R = {crc_rem('1101', '10011')}", True),
    ("Với G = 10011, phần dư có 3 bit", False),
    (f"Với G = 10011, dãy gửi đi là 1101{crc_rem('1101', '10011')}", True)])

# ================= F10: nhồi bit =================
add("Áp dụng quy tắc nhồi bit (chèn bit 0 sau năm bit 1 liên tiếp) như CAN. Những kết quả nào đúng?", [
    (f"11111111 → {stuff('11111111')}", True),
    (f"0111110 → {stuff('0111110')}", True),
    ("1111111111 → 111110111110", stuff("1111111111") == "111110111110"),
    ("011110 → 0111100", stuff("011110") == "0111100")])

s = "11111011111011111"
add(f"Dãy {s} được nhồi bit (n = 5). Những nhận định nào đúng?", [
    (f"Dãy gửi đi là {stuff(s)}", True),
    (f"Có {len(stuff(s)) - len(s)} bit được chèn thêm", True),
    (f"Dãy gửi đi dài {len(stuff(s))} bit", True),
    (f"Dãy gửi đi dài {len(s)} bit vì bit 0 trong dãy nguồn đã đủ ngăn cách", False)])

add("Bên nhận dùng quy tắc nhồi bit n = 5. Những nhận định nào đúng?", [
    ("Nhận 01111101 thì dãy thông tin gốc là 0111111", True),
    ("Nhận 0111111 (sáu bit 1 liền nhau sau bit 0) thì chắc chắn có lỗi", True),
    ("Nhận 1111100 thì dãy gốc là 111110", True),
    ("Nhận 1111101 thì bên nhận giữ nguyên bit 0 thứ sáu", False)])

# ================= F11: Nyquist, Shannon =================
add("Tốc độ bit tối đa của kênh truyền. Những kết quả nào đúng?", [
    (f"Kênh không nhiễu, H = 4 kHz, X = 8 mức: {2*4000*math.log2(8)/1000:.0f} kbit/s", True),
    (f"Kênh không nhiễu, tín hiệu nhị phân, H = 3 kHz: {2*3000/1000:.0f} kbit/s", True),
    (f"Kênh có nhiễu, H = 3 kHz, S/N = 255: {3000*math.log2(256)/1000:.0f} kbit/s", True),
    ("Kênh có nhiễu, H = 1 MHz, S/N = 15: 8 Mbit/s", 1e6*math.log2(16) == 8e6)])

add("Một kênh có băng thông H = 2 kHz. Những nhận định nào SAI?", [
    ("Không nhiễu, X = 4 mức: tốc độ tối đa 8 kbit/s", 2*2000*math.log2(4) == 8000),
    ("Không nhiễu, X = 16 mức: tốc độ tối đa 16 kbit/s", 2*2000*math.log2(16) == 16000),
    ("Có nhiễu, S/N = 30 dB nghĩa là S/N = 30 khi thay vào công thức Shannon", False),
    ("Có nhiễu, S/N = 1023: tốc độ tối đa 10 kbit/s", 2000*math.log2(1024) == 10000)], asks_false=True)

# ================= F12: AS-i =================
t = lambda k: k*25*6e-6*1000
add("Chu kỳ bus AS-i với 31 trạm tớ (33 bức điện khi không lỗi, mỗi bức điện 25 bit, mỗi bit 6 µs). Những kết quả nào đúng?", [
    (f"Mỗi bức điện chiếm {25*6} µs", True),
    (f"3 bức điện lỗi phải gửi lại: chu kỳ {vn(t(36),2)} ms", True),
    (f"6 bức điện lỗi: chu kỳ {vn(t(39),2)} ms", True),
    ("10 bức điện lỗi: chu kỳ 6,00 ms", abs(t(43) - 6.0) < 1e-9)])

add("Một mạng AS-i có 31 trạm tớ. Những nhận định nào SAI?", [
    ("Không lỗi thì chu kỳ bus là 4,95 ms", abs(t(33) - 4.95) < 1e-9),
    ("Một bức điện lỗi làm chu kỳ tăng thêm 0,15 ms", abs(t(34)-t(33) - 0.15) < 1e-9),
    ("Chu kỳ 5,4 ms ứng với 2 bức điện lỗi", abs(t(35) - 5.4) < 1e-9),
    ("Thời gian bit 6 µs tương ứng tốc độ khoảng 167 kbit/s", abs(1/6e-6/1000 - 166.7) < 1)], asks_false=True)

# ================= F13: Ethernet hiệu suất, BEB =================
def etheff(e, v, l, c, n):
    return 1/(1 + 2*e*v*l/(c*n))
add("Hiệu suất tối ưu Ethernet = 1/(1 + 2·e·v·l/(c·n)), lấy e = 2,7, c = 2·10⁸ m/s. Những kết quả nào đúng (làm tròn 2 chữ số)?", [
    (f"v = 10 Mbit/s, l = 1.000 m, n = 512 bit: ≈ {vn(etheff(2.7,10e6,1000,2e8,512),2)}", True),
    (f"v = 10 Mbit/s, l = 1.000 m, n = 1.024 bit: ≈ {vn(etheff(2.7,10e6,1000,2e8,1024),2)}", True),
    (f"v = 100 Mbit/s, l = 1.000 m, n = 512 bit: ≈ {vn(etheff(2.7,100e6,1000,2e8,512),2)}", True),
    ("Tăng tốc độ truyền (giữ nguyên l và n) làm tăng hiệu suất tối ưu", False)])

p = {2: 0.5}
for i in range(3, 7):
    p[i] = p[i-1]/2**(i-1)
add("Theo thuật toán BEB, hai trạm đã xung đột; p(i) = p(i−1)/2^(i−1) với i > 2, p(2) = 0,5. Những giá trị nào đúng?", [
    (f"p(3) = {vn(p[3])}", True),
    (f"p(4) = {vn(p[4])}", True),
    (f"p(5) = {vn(p[5])}", True),
    ("p(4) = 0,0625", p[4] == 0.0625)])

# ================= F14: lượng thông tin =================
add("Lượng thông tin cần để phân biệt hay biểu diễn. Những kết quả nào đúng?", [
    (f"Phân biệt 100 giá trị cần {math.ceil(math.log2(100))} bit", True),
    (f"Phân biệt 1000 trạng thái cần {math.ceil(math.log2(1000))} bit", True),
    ("Thông báo 25 ký tự (bảng 256 ký tự) cần 100 bit", 25*8 == 100),
    (f"Theo quy ước của sách, 2 Mbit = {vn(2*1024*1024)} bit", True)])

add("Những nhận định nào về lượng thông tin là SAI?", [
    ("Phân biệt 32 màu cần 5 bit", math.ceil(math.log2(32)) == 5),
    ("Phân biệt 33 màu cần 5 bit", math.ceil(math.log2(33)) == 5),
    ("1 kbit = 1024 bit theo quy ước của sách", True),
    ("Một khẳng định đúng/sai cần 2 bit", False)], asks_false=True)

# ================= F16: Hamming =================
add("Khoảng cách Hamming giữa các cặp từ mã. Những kết quả nào đúng?", [
    (f"1011101 và 1001001: {hd('1011101','1001001')}", True),
    (f"1111000 và 0000111: {hd('1111000','0000111')}", True),
    ("10101010 và 01010101: 4", hd("10101010", "01010101") == 4),
    (f"0110011 và 0110011: {hd('0110011','0110011')}", True)])

add("Về khoảng cách Hamming HD của một phương pháp bảo toàn dữ liệu, những nhận định nào đúng?", [
    ("HD = 6 thì phát hiện chắc chắn 5 bit lỗi", True),
    ("Phát hiện chắc chắn 3 bit lỗi thì HD = 4", True),
    ("HD = 4 thì phát hiện chắc chắn 4 bit lỗi", False),
    ("Parity một chiều có HD = 2, là giá trị tối thiểu một phương pháp truyền đòi hỏi", True)], kind="lookup")

add("Một kênh truyền 10⁶ bit thì có 50 bit bị lỗi. Những nhận định nào đúng?", [
    (f"Tỉ lệ bit lỗi p = {vn(50/1e6*1e5)}·10⁻⁵", True),
    ("Tỉ lệ bit lỗi xấu nhất có thể là 1", False),
    ("p = 10⁻⁴ là giá trị thường được coi là chấp nhận được", True),
    ("Tỉ lệ này tốt hơn (nhỏ hơn) mức 10⁻⁴", 50/1e6 < 1e-4)])

# ================= F17: V_CM =================
add("Trong truyền dẫn chênh lệch đối xứng, V_CM = V_OS + V_NOISE + V_GPD. Những kết quả nào đúng?", [
    (f"V_OS = 2 V, V_NOISE = 1 V, V_GPD = 2 V: V_CM = {2+1+2} V", True),
    (f"V_OS = 2,5 V, V_NOISE = 0,3 V, V_GPD = 0,7 V: V_CM = {vn(2.5+0.3+0.7)} V", True),
    ("V_A = 4 V, V_B = 1 V: V_CM = 3 V", (4+1)/2 == 3),
    (f"V_A = 4 V, V_B = 1 V: V_CM = {vn((4+1)/2)} V", True)])

add("Về các mức điện áp trong truyền dẫn chênh lệch đối xứng (theo giáo trình), những nhận định nào đúng?", [
    ("Điện áp chênh lệch đầu ra V_OD tối thiểu 1,5 V tại đầu ra bộ kích thích", True),
    ("Bộ thu chỉ cần chênh lệch 200 mV để xác định trạng thái logic", True),
    ("V_OD tại bộ kích thích là 1,5 V thì bộ thu còn chịu được suy giảm tới 1,3 V", abs(1.5-0.2-1.3) < 1e-9),
    ("V_GPD là điện áp dịch của bộ kích thích", False)], kind="lookup")

# ================= F18: cáp quang =================
n1, n2 = 1.48, 1.465
add(f"Cáp quang có n₁ = {vn(n1)}, n₂ = {vn(n2)}. Theo công thức trong giáo trình, những kết quả nào đúng?", [
    (f"α ≥ arctan(n₁/n₂) ≈ {vn(math.degrees(math.atan(n1/n2)),1)}°", True),
    (f"sin φ = √(n₁² − n₂²) ≈ {vn(math.sqrt(n1**2-n2**2),3)}", True),
    (f"φ ≈ {vn(math.degrees(math.asin(math.sqrt(n1**2-n2**2))),1)}°", True),
    ("n₁ nhỏ hơn n₂ khoảng 1%", False)])

# ================= F19: CAN, Ethernet khung =================
can = lambda d, ext=False: (64 if ext else 44) + 8*d
add("Độ dài khung dữ liệu CAN (chưa kể bit nhồi và khoảng cách khung). Những kết quả nào đúng?", [
    (f"Khung chuẩn, 4 byte dữ liệu: {can(4)} bit", True),
    (f"Khung mở rộng, 8 byte dữ liệu: {can(8, True)} bit", True),
    (f"Khung chuẩn, 0 byte dữ liệu: {can(0)} bit", True),
    ("Khung chuẩn, 2 byte dữ liệu: 64 bit", can(2) == 64)])

add("Truyền khung dữ liệu CAN (chưa kể bit nhồi). Những kết quả nào đúng?", [
    (f"Khung chuẩn 8 byte ở 500 kbit/s mất {can(8)/500e3*1e6:.0f} µs", True),
    (f"Khung chuẩn 8 byte ở 1 Mbit/s mất {can(8)/1e6*1e6:.0f} µs", True),
    (f"Khung mở rộng 8 byte ở 250 kbit/s mất {can(8,True)/250e3*1e6:.0f} µs", True),
    ("Khung chuẩn 8 byte ở 125 kbit/s mất 432 µs", abs(can(8)/125e3*1e6 - 432) < 1e-6)])

add("Về khung dữ liệu CAN và đa thức CRC của nó, những nhận định nào đúng?", [
    ("Ô CRC dài 15 bit", True),
    ("Dãy bit của đa thức G = X¹⁵ + X¹⁴ + X¹⁰ + X⁸ + X⁷ + X⁴ + X³ + 1 có 16 bit", len("1100010110011001") == 16),
    ("Phần dữ liệu dài tối đa 8 byte", True),
    ("Ô phân xử của khung chuẩn dài 32 bit", False)], kind="calc")

eth = lambda d: 6+6+2+max(d, 46)+4
add("Khung MAC Ethernet 802.3 (địa chỉ 6 byte, tính từ địa chỉ đích đến FCS). Những kết quả nào đúng?", [
    (f"Dữ liệu 100 byte: khung dài {eth(100)} byte", True),
    (f"Dữ liệu 20 byte: cần {46-20} byte PAD, khung dài {eth(20)} byte", True),
    (f"Dữ liệu 1500 byte: khung dài {eth(1500)} byte", True),
    ("Dữ liệu 46 byte: khung dài 72 byte vì tính cả mở đầu và SFD", False)])

add("Truyền khung Ethernet ở 10 Mbit/s. Những kết quả nào đúng?", [
    (f"Khung tối đa 1518 byte mất {vn(1518*8/10e6*1e6,1)} µs", True),
    (f"Phần mở đầu và SFD (8 byte) mất {vn(64/10e6*1e6,1)} µs", True),
    ("Khung tối thiểu 64 byte mất 51,2 µs", abs(64*8/10e6*1e6 - 51.2) < 1e-9),
    ("Khung 118 byte mất 9,44 µs", abs(118*8/10e6*1e6 - 9.44) < 1e-6)])

add("Về khe thời gian và địa chỉ Ethernet, những kết quả nào đúng?", [
    ("Khe thời gian 512 thời gian bit ở 10 Mbit/s bằng 51,2 µs", True),
    (f"Khe 512 thời gian bit ở 100 Mbit/s bằng {vn(512/100e6*1e6,2)} µs", True),
    (f"Địa chỉ 46 bit cho khoảng {vn(2**46/1e13,1)}·10¹³ địa chỉ", True),
    ("Phần mở đầu gồm 7 byte 55H, ở 10 Mbit/s mất 56 µs", False)])

# ================= UART (Hình 4.4 PROFIBUS) =================
add("PROFIBUS truyền mỗi byte thành ký tự UART 11 bit. Những kết quả nào đúng?", [
    ("Mỗi ký tự gồm start bit, 8 bit dữ liệu, bit parity chẵn và stop bit", True),
    (f"Bức điện 20 byte ở 500 kbit/s mất {20*11/500e3*1e6:.0f} µs (không có khoảng nghỉ giữa các ký tự)", True),
    (f"Hiệu suất ký tự (8 bit dữ liệu / 11 bit) ≈ {vn(8/11*100, 1)}%", True),
    ("Bức điện 20 byte ở 500 kbit/s mất 320 µs", abs(20*11/500e3*1e6 - 320) < 1e-6)])

add("Theo Bảng 4.1 (cáp STP loại A), chiều dài tối đa mỗi đoạn PROFIBUS. Những nhận định nào đúng?", [
    ("Ở 500 kbit/s tối đa 400 m/đoạn", True),
    ("Ở 1500 kbit/s tối đa 200 m/đoạn", True),
    ("Ở 12 Mbit/s tối đa 100 m/đoạn", True),
    ("Tuyến thẳng 1.000 m ở 500 kbit/s chỉ cần 2 đoạn", math.ceil(1000/400) == 2)], kind="table")

add("Theo Bảng 4.10, chiều dài đoạn tối đa của các loại cáp Ethernet. Kết hợp với thời gian lan truyền 1 m mất 5 ns, những nhận định nào đúng?", [
    ("10BASE5 dài 500 m/đoạn, lan truyền hết đoạn mất 2,5 µs", abs(500/2e8*1e6 - 2.5) < 1e-9),
    ("10BASE2 dài 200 m/đoạn, lan truyền hết đoạn mất 1 µs", abs(200/2e8*1e6 - 1) < 1e-9),
    ("10BASE-F dài 2000 m/đoạn, lan truyền hết đoạn mất 10 µs", abs(2000/2e8*1e6 - 10) < 1e-9),
    ("10BASE-T dài 185 m/đoạn", False)], kind="table")

# ================= tổng hợp nhiều công thức =================
add("Một bus 1 Mbit/s dùng cáp polyethylen dài 40 m. Những nhận định nào đúng?", [
    ("Thời gian bit 1 µs", True),
    ("Thời gian lan truyền 0,2 µs", abs(40/2e8*1e6 - 0.2) < 1e-9),
    ("Thỏa điều kiện CSMA/CA vì 1 µs > 2·0,2 µs", 1e-6 > 2*40/2e8),
    ("Nếu tăng tốc độ lên 5 Mbit/s thì vẫn thỏa điều kiện CSMA/CA", 1/5e6 > 2*40/2e8)])

add("Áp dụng các công thức trong giáo trình, những kết quả tính toán nào sau đây SAI?", [
    ("Parity chẵn cho 1110001 cho dãy gửi đi 11100010", parity("1110001") == "11100010"),
    ("Phần dư CRC của 110101 với G = 1011 là 111", crc_rem("110101", "1011") == "111"),
    ("Nhồi bit (n = 5) cho 0111111 được 01111110", stuff("0111111") == "01111110"),
    ("Khoảng cách Hamming giữa 1100 và 0011 là 2", hd("1100", "0011") == 2)], asks_false=True)

add("Áp dụng các công thức trong giáo trình, những kết quả tính toán nào sau đây đúng?", [
    ("Với v = 20 Mbit/s, T_B = 50 ns", abs(1/20e6*1e9 - 50) < 1e-6),
    ("CSMA/CD, l = 2.500 m, v = 10 Mbit/s: bức điện phải dài hơn 250 bit", 2500*10e6/1e8 == 250),
    ("Hiệu suất E với m = 8, n = 11, p = 10⁻³ xấp xỉ 0,72", round(eff(8,11,1e-3),2) == 0.72),
    ("AS-i 34 bức điện cho chu kỳ 5,0 ms", abs(t(34) - 5.0) < 1e-9),
    ("Nyquist: H = 5 kHz, tín hiệu nhị phân, tối đa 10 kbit/s", 2*5000*1 == 10000)])

add("Một trạm gửi bức điện 64 bit (m = 48 bit dữ liệu) với tốc độ 500 kbit/s, p = 10⁻⁴, tỉ lệ lỗi còn lại R = 10⁻¹². Những kết quả nào đúng?", [
    (f"Thời gian gửi bức điện là {64/500e3*1e6:.0f} µs", True),
    (f"Hiệu suất E ≈ {vn(eff(48,64,1e-4),3)}", True),
    (f"T_MTBF ≈ {vn(64/(500e3*1e-12)/86400/365, 1)} năm", True),
    ("Theo CSMA/CD, dây dài tối đa 12.800 m", 64*1e8/500e3 == 12800)])

DROP = ("Theo Bảng 4.10", "Về khung dữ liệu CAN và đa thức CRC", "Dãy 0110110")
Q[:] = [q for q in Q if not any(d in q["question"].split("\n")[0] for d in DROP)]
for i, q in enumerate(Q, 1):   # đánh số lại sau khi bỏ câu
    q["id"] = f"c50_{i:02d}"
    q["question"] = f"Câu {i}." + q["question"].split(".", 1)[1]
assert len(Q) == 50, len(Q)
OUT.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in Q) + "\n", encoding="utf-8")
from collections import Counter
print(f"Đã ghi {len(Q)} câu vào {OUT}")
print("kind:", Counter(q["kind"] for q in Q))
print("số đáp án đúng:", Counter(len(q["answer"]) for q in Q))
print("hỏi phương án SAI:", sum(q["asks_false"] for q in Q))
