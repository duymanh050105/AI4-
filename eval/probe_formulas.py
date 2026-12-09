"""Dò bộ khớp thẻ công thức: mỗi thẻ có vài câu hỏi diễn đạt khác nhau, kiểm tra thẻ đúng nằm trong top-3.

  .venv/bin/python eval/probe_formulas.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import parser  # noqa: E402
from agent.retrieval import match_formulas  # noqa: E402

PROBES = {
    "F01": ["Tốc độ truyền 500 kbit/s thì thời gian bit bằng bao nhiêu?",
            "Một bit kéo dài bao lâu khi truyền với tốc độ 1 Mbit/s?",
            "Chu kỳ bit của đường truyền 9600 bit/s là"],
    "F02": ["Tín hiệu lan truyền trên cáp 100 m với hệ số vận tốc 0,66 mất bao lâu?",
            "Thời gian lan truyền tín hiệu trên dây dẫn dài 2 km là bao nhiêu?",
            "Cáp có hằng số điện môi 2,25, tính tốc độ lan truyền tín hiệu"],
    "F03": ["Với CSMA/CD, tốc độ 10 Mbit/s, cáp dài 2500 m, chiều dài tối thiểu bức điện là",
            "Mạng Ethernet 10 Mbit/s, độ dài khung tối thiểu để phát hiện xung đột phải là bao nhiêu bit?",
            "Theo điều kiện ràng buộc của phương pháp phát hiện xung đột, khung ngắn nhất là"],
    "F04": ["Với CSMA/CA, tốc độ 500 kbit/s thì chiều dài dây dẫn tối đa là bao nhiêu?",
            "Mạng CAN dùng tránh xung đột, tốc độ 1 Mbit/s, chiều dài tối đa của bus là",
            "Theo điều kiện ràng buộc CSMA/CA, chiều dài dây dẫn 40 m thì tốc độ tối đa là"],
    "F05": ["Tính MTBF khi tỉ lệ lỗi còn lại là 10⁻¹² và tốc độ 1 Mbit/s",
            "Thời gian trung bình giữa hai lần lỗi không phát hiện được là bao lâu?",
            "Tỉ lệ lỗi còn lại 10⁻¹⁰, trung bình bao lâu thì có một lỗi không bị phát hiện?"],
    "F06": ["Bức điện dài 11 bit chứa 8 bit dữ liệu, tỉ lệ bit lỗi 10⁻³, hiệu suất truyền dữ liệu là",
            "Tính hiệu suất truyền khi m = 8, n = 24, p = 0,001",
            "Hiệu suất sử dụng đường truyền E của bức điện 19 bit"],
    "F07": ["Chuỗi 1001101 với parity chẵn thì bit gửi đi là",
            "Bit chẵn lẻ lẻ của 1011001 bằng bao nhiêu?",
            "Kiểm tra chẵn lẻ một chiều phát hiện chắc chắn được mấy bit lỗi?"],
    "F08": ["Parity hai chiều với khối 7 hàng 7 cột phát hiện được lỗi nào?",
            "Bảo toàn khối có khoảng cách Hamming bằng bao nhiêu?",
            "Bit chẵn lẻ 2 chiều có sửa được 1 bit lỗi không?"],
    "F09": ["Tính phần dư CRC của 1101011011 với đa thức phát 10011",
            "Dữ liệu 110101, đa thức G(x) = x³ + x + 1, chuỗi gửi đi là",
            "Bên nhận nhận được 1101011011110, đa thức sinh 10011. Có lỗi không?"],
    "F10": ["Chuỗi 0111111011111 sau khi nhồi bit là",
            "Bit stuffing sau 5 bit 1 liên tiếp cho chuỗi sau",
            "Trong CAN-Bus, sau bao nhiêu bit giống nhau thì chèn bit bù?"],
    "F11": ["Kênh có băng thông 3 kHz, tốc độ bit tối đa theo Nyquist là",
            "Tỉ lệ tín hiệu trên nhiễu 30 dB, băng thông 3100 Hz, dung lượng kênh Shannon là",
            "Tốc độ truyền tối đa của kênh 4 kHz với 4 mức tín hiệu"],
    "F12": ["Bus AS-i có 31 slave, thời gian chu kỳ bus là",
            "Thời gian một chu kỳ quét của AS-i với 6 trạm tớ",
            "AS-i có 3 lần gửi lại, chu kỳ bus tăng thêm bao nhiêu?"],
    "F13": ["Hiệu suất tối ưu của Ethernet khi có nhiều trạm",
            "Theo thuật toán BEB, sau 3 lần xung đột trạm chờ tối đa bao nhiêu khe thời gian?",
            "Xác suất xung đột trong Ethernet khi có 2 trạm cùng gửi là"],
    "F14": ["Để phân biệt 16 màu cần bao nhiêu bit?",
            "Biểu diễn 256 trạng thái khác nhau cần mấy bit?",
            "1 kbit bằng bao nhiêu bit theo giáo trình?"],
    "F15": ["Tần số nhịp 1 MHz, mỗi nhịp truyền 2 bit, tốc độ bit là",
            "Tốc độ baud 2400, mỗi ký hiệu mang 4 bit, tốc độ truyền là",
            "Phân biệt tốc độ bit và tốc độ baud"],
    "F16": ["Khoảng cách Hamming HD = 4, số bit lỗi phát hiện chắc chắn là",
            "Một mã có HD bằng 6 phát hiện được tối đa mấy bit lỗi?",
            "Phương pháp phát hiện chắc chắn 3 bit lỗi thì khoảng cách Hamming là"],
    "F17": ["V_OS = 2,5 V, V_NOISE = 0,5 V, V_GPD = 1 V. Điện áp chế độ chung là",
            "Trong RS-485, điện áp vi sai đầu ra tối thiểu V_OD là",
            "Ngưỡng điện áp phía nhận của truyền dẫn chênh lệch đối xứng là"],
    "F18": ["Cáp quang có n1 = 1,5 và n2 = 1,485, sin φ bằng",
            "Điều kiện để xảy ra phản xạ toàn phần trong sợi quang là",
            "Góc tới tối thiểu để tia sáng phản xạ toàn phần trong cáp quang với hệ số khúc xạ 1,48 và 1,46"],
    "F19": ["Khung dữ liệu CAN chuẩn với 8 byte dữ liệu dài bao nhiêu bit?",
            "Khung Ethernet tối thiểu 64 byte, ô dữ liệu tối thiểu là",
            "CAN dùng đa thức CRC bậc mấy?"],
}


def main():
    bad = 0
    total = 0
    for fid, qs in PROBES.items():
        for q in qs:
            total += 1
            calc = parser.is_calc(q, {})
            got = [f["id"] for f in match_formulas(q, True)]
            ok = fid in got
            bad += not ok
            if not ok or "-v" in sys.argv:
                print(f"{'✓' if ok else '✗'} {fid} {got}  calc={calc}  {q}")
    print(f"\nThẻ đúng trong top-3: {total - bad}/{total}")


if __name__ == "__main__":
    main()
