"""Sinh cards/tables.json: các bảng hay ra đề, kèm từ khóa để ghép vào ngữ cảnh.

Nội dung bảng không chép lại: retrieval lấy chunk_id rồi đưa nguyên văn chunk vào prompt.
Chạy: python cards/build_tables.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent import data  # noqa: E402

# bảng -> từ khóa (viết tay; bổ sung thêm khi phân tích lỗi retrieval)
KEYWORDS = {
    "2.2": ["RS-232", "RS232", "thông số RS-232", "tốc độ RS-232", "chiều dài cáp RS-232", "mức điện áp RS-232"],
    "2.3": ["RS-422", "RS422", "thông số RS-422", "tốc độ RS-422", "chiều dài cáp RS-422"],
    "2.4": ["RS-485", "RS485", "thông số RS-485", "tốc độ RS-485", "chiều dài cáp RS-485", "số trạm RS-485"],
    "2.5": ["MBP", "IEC 1158-2", "IEC 61158-2", "Manchester coded Bus Powered", "đặc tính MBP", "31,25 kbit/s"],
    "2.6": ["bộ cung cấp nguồn", "nguồn IEC 1158-2", "MBP nguồn", "dòng điện cung cấp", "vùng nguy hiểm nổ"],
    "2.7": ["chiều dài cáp IEC 1158-2", "chiều dài cáp MBP", "chiều dài tối đa cáp", "số trạm theo chiều dài"],
    "3.1": ["cáp STP", "AWG", "đôi dây xoắn có bọc", "tiết diện dây", "đường kính dây", "điện trở dây"],
    "3.2": ["sợi thủy tinh", "sợi quang", "cáp quang", "suy giảm sợi quang", "đơn mode", "đa mode", "đường kính lõi"],
    "4.1": ["chiều dài tối đa đoạn mạng PROFIBUS", "PROFIBUS tốc độ chiều dài", "cáp STP loại A", "đoạn mạng PROFIBUS",
            "9,6 kbit/s"],
    "4.2": ["ngữ nghĩa khung FDL", "bức điện FDL", "ô FC", "ô DA", "ô SA", "khung SD1", "khung SD2", "khung SD3", "khung SD4",
            "PROFIBUS FC", "function code FDL"],
    "4.5": ["mã căn cước DeviceNet", "CAN identifier DeviceNet", "MAC ID", "DeviceNet 11 bit"],
    "4.8": ["hàm Modbus", "mã hàm Modbus", "function code Modbus", "Modicon", "đọc cuộn dây", "ghi thanh ghi",
            "read coil status", "force single coil", "Modbus function"],
    "4.9": ["cáp Foundation Fieldbus", "loại cáp FF", "chiều dài cáp Foundation Fieldbus"],
    "4.10": ["cáp Ethernet", "10BASE-T", "10BASE5", "10BASE2", "cáp đồng trục", "loại cáp Ethernet",
             "chiều dài đoạn Ethernet"],
    "4.11": ["cáp Fast Ethernet", "100BASE-TX", "100BASE-T4", "100BASE-FX", "loại cáp Fast Ethernet"],
}


def build():
    cs, ix = data.load_chunks(), data.load_index()
    out = []
    for ref, kws in KEYWORDS.items():
        v = ix["bang"][ref]
        c = cs[v["chunk_id"]]
        m = re.search(rf"\*Bảng {re.escape(ref)}:\*\s*([^\n]+)", c["text"])
        out.append({
            "id": ref,
            "chunk_id": v["chunk_id"],
            "page_print": c["page_print"][0],
            "title": m.group(1).strip() if m else "",
            "keywords": kws,
        })
    return out


if __name__ == "__main__":
    t = build()
    (ROOT / "cards" / "tables.json").write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(t), "bảng")
