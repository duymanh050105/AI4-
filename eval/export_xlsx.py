"""Xuất bộ 82 câu hỏi và kết quả đánh giá ra một file Excel để chia sẻ.

  .venv/bin/python eval/export_xlsx.py [--out eval/Danh_gia_82_cau.xlsx] [--vram "..."]

Nguồn: eval/dev_*.jsonl (câu hỏi), eval/REPORT.jsonl (đúng/sai, độ trễ, truy xuất theo lượt đo của eval/report.py),
eval/judge/dump.jsonl + summary.json (đáp án hệ thống chọn, điểm RAGAS do giám khảo chấm).
KHÔNG đưa nội dung chunk của giáo trình vào file (chỉ mã chunk, mục và trang).
"""
import argparse
import json
import statistics
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
SETS = ["dev_seed", "dev_tf_calc", "dev_figures"]
GROUP = {"s": "Tra cứu", "c": "Tính toán", "f": "Hình vẽ", "t": "Đúng/Sai có tính toán"}
FONT = "Arial"
HDR_FILL = PatternFill("solid", fgColor="1F3864")
SUB_FILL = PatternFill("solid", fgColor="D9E2F3")
GOOD = PatternFill("solid", fgColor="E2EFDA")
BAD = PatternFill("solid", fgColor="F8CBAD")
thin = Side(style="thin", color="BFBFBF")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)


def jl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def style(ws, rng, bold=False, fill=None, color="000000", wrap=True, align="left", size=10):
    for row in ws[rng]:
        for c in row:
            c.font = Font(name=FONT, size=size, bold=bold, color=color)
            c.alignment = Alignment(wrap_text=wrap, vertical="top", horizontal=align)
            c.border = BORDER
            if fill:
                c.fill = fill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "eval" / "Danh_gia_82_cau.xlsx"))
    ap.add_argument("--vram", default="n/a")
    args = ap.parse_args()

    qs = {}
    for s in SETS:
        for q in jl(ROOT / "eval" / f"{s}.jsonl"):
            qs[q["id"]] = {**q, "set": s}
    rep = {r["id"]: r for r in jl(ROOT / "eval" / "REPORT.jsonl") if r["set"] in SETS}
    dump = {r["id"]: r for r in jl(ROOT / "eval" / "judge" / "dump.jsonl")}
    summ = {r["id"]: r for r in json.load(open(ROOT / "eval" / "judge" / "summary.json", encoding="utf-8"))}
    chunks = {}
    for line in (ROOT / "data" / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        chunks[c["id"]] = c
    order = [i for s in SETS for i in qs if qs[i]["set"] == s]
    assert set(order) == set(rep) == set(dump) == set(summ), "thiếu dữ liệu giữa các nguồn"

    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Tổng hợp"
    ws = wb.create_sheet("Câu hỏi và kết quả")
    wx = wb.create_sheet("Giải thích")

    # ------------------------------------------------------------ sheet câu hỏi
    cols = ["STT", "Mã", "Bộ", "Nhóm", "Câu hỏi", "A", "B", "C", "D", "Đáp án chuẩn", "Hệ thống chọn", "Đúng (1/0)",
            "Dạng câu", "Câu tính toán (1/0)", "Nhánh xử lý", "Trúng chunk vàng (1/0)", "Dự phòng (1/0)", "Thời gian (s)",
            "Context Precision", "Context Recall", "Faithfulness", "Hạng chunk vàng", "1/hạng (MRR)",
            "Mục sách chứa đáp án", "Ghi chú giám khảo"]
    ws.append(cols)
    for n, i in enumerate(order, 1):
        q, r, d, sm = qs[i], rep[i], dump[i], summ[i]
        opts = q["options"]
        gc = (q.get("gold_chunks") or [None])[0]
        sec = f"{chunks[gc]['breadcrumb']} (tr. {chunks[gc]['page_print']})" if gc in chunks else ""
        row = n + 1
        ws.append([n, i, q["set"], GROUP[i[0]], q["question"].strip(),
                   opts.get("A", ""), opts.get("B", ""), opts.get("C", ""), opts.get("D", ""),
                   "".join(sorted(q["answer"])), "".join(d["pred"]), 1 if r["ok"] else 0, r["type"],
                   1 if r["is_calc"] else 0, r["branch"], (None if r["hit"] is None else int(r["hit"])),
                   1 if r["fallback"] else 0, round(r["elapsed"], 1), sm["cp"], sm["recall"], sm["faith"],
                   sm["gold_rank"], f'=IF(V{row}="","",1/V{row})', sec, sm.get("note", "")])
    last = len(order) + 1
    style(ws, f"A1:{get_column_letter(len(cols))}1", bold=True, fill=HDR_FILL, color="FFFFFF", align="center")
    style(ws, f"A2:{get_column_letter(len(cols))}{last}")
    for col, w in zip("ABCDEFGHIJKLMNOPQRSTUVWXY", [5, 6, 13, 14, 60, 26, 26, 26, 26, 9, 9, 8, 11, 10, 9, 10, 9, 9, 10, 10, 10, 9, 9, 40, 50]):
        ws.column_dimensions[col].width = w
    for r_ in range(2, last + 1):
        for c in "ABCJKLMNOPQRTUV":
            ws[f"{c}{r_}"].alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)
        for c in "STU":
            ws[f"{c}{r_}"].number_format = "0.00"
        ws[f"W{r_}"].number_format = "0.00"
        ws[f"L{r_}"].fill = GOOD if ws[f"L{r_}"].value == 1 else BAD
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{last}"

    # ------------------------------------------------------------ sheet tổng hợp
    Q = "'Câu hỏi và kết quả'!"
    rng = {}
    start = 2
    for s in SETS:
        n = sum(1 for i in order if qs[i]["set"] == s)
        rng[s] = (start, start + n - 1)
        start += n
    full = (2, last)

    def R(col, span):
        return f"{Q}${col}${span[0]}:${col}${span[1]}"

    ws0["A1"] = "Đánh giá hệ thống trả lời trắc nghiệm - bộ 82 câu hỏi về giáo trình Mạng truyền thông công nghiệp"
    ws0["A1"].font = Font(name=FONT, size=14, bold=True)
    ws0["A2"] = ("Hệ thống: Qwen3.5-4B FP8 (vLLM) + truy xuất lai (BM25, Qwen3-Embedding-0.6B, bge-reranker-v2-m3) + "
                 "tính toán bằng mã Python. Máy: RTX 3060 12 GB. Giới hạn 90 s/câu. Các ô số trong bảng 1-3 là công thức "
                 "tính từ sheet 'Câu hỏi và kết quả'.")
    ws0["A2"].font = Font(name=FONT, size=10, italic=True)
    ws0["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws0.merge_cells("A2:F2")
    ws0.row_dimensions[2].height = 45

    names = {"dev_seed": "dev_seed", "dev_tf_calc": "dev_tf_calc", "dev_figures": "dev_figures"}
    heads = [names[s] for s in SETS] + ["TỔNG"]
    spans = [rng[s] for s in SETS] + [full]
    r0 = 4
    ws0.cell(r0, 1, "1. Bảng tổng hợp theo bộ câu hỏi")
    ws0.cell(r0, 1).font = Font(name=FONT, size=11, bold=True)
    ws0.append([])
    hdr = r0 + 1
    for j, h in enumerate(["Chỉ số"] + heads, 1):
        ws0.cell(hdr, j, h)
    style(ws0, f"A{hdr}:E{hdr}", bold=True, fill=HDR_FILL, color="FFFFFF", align="center")
    metrics = [
        ("Số câu", lambda sp: f"=COUNTA({R('B', sp)})", "0"),
        ("Overall Accuracy", lambda sp: f"=SUM({R('L', sp)})/COUNT({R('L', sp)})", "0.0%"),
        ("Retrieval Hit Rate (câu có chunk vàng)", lambda sp: f'=IFERROR(AVERAGE({R("P", sp)}),"-")', "0%"),
        ("Fallback Rate (Timeout/Lỗi)", lambda sp: f"=AVERAGE({R('Q', sp)})", "0.0%"),
        ("Latency p50 (s)", lambda sp: f"=MEDIAN({R('R', sp)})", "0.00"),
        ("Latency p95 (s)", lambda sp: f"=PERCENTILE({R('R', sp)},0.95)", "0.00"),
        ("Latency Max (s)", lambda sp: f"=MAX({R('R', sp)})", "0.00"),
    ]
    rr = hdr + 1
    for label, fn, fmt in metrics:
        ws0.cell(rr, 1, label)
        for j, sp in enumerate(spans, 2):
            ws0.cell(rr, j, fn(sp)).number_format = fmt
        rr += 1
    ws0.cell(rr, 1, "VRAM sử dụng (vLLM)")
    ws0.cell(rr, 2, args.vram)
    ws0.merge_cells(start_row=rr, start_column=2, end_row=rr, end_column=5)
    style(ws0, f"A{hdr + 1}:E{rr}")
    for r_ in range(hdr + 1, rr + 1):
        for c in "BCDE":
            ws0[f"{c}{r_}"].alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)

    # bảng 2: theo dạng câu
    r2 = rr + 2
    ws0.cell(r2, 1, "2. Độ chính xác theo dạng câu hỏi")
    ws0.cell(r2, 1).font = Font(name=FONT, size=11, bold=True)
    h2 = r2 + 1
    for j, h in enumerate(["Dạng câu"] + heads, 1):
        ws0.cell(h2, j, h)
    style(ws0, f"A{h2}:E{h2}", bold=True, fill=HDR_FILL, color="FFFFFF", align="center")
    conds = [("type:tf (Đúng/Sai)", "M", '"tf"'), ("type:single_negated (phủ định)", "M", '"single_negated"'),
             ("type:single (1 đáp án)", "M", '"single"'), ("type:multi (nhiều đáp án)", "M", '"multi"'),
             ("is_calc (tính toán)", "N", "1")]
    rr = h2 + 1
    for label, col, crit in conds:
        ws0.cell(rr, 1, label)
        for j, sp in enumerate(spans, 2):
            ws0.cell(rr, j, f'=IFERROR(COUNTIFS({R(col, sp)},{crit},{R("L", sp)},1)/COUNTIF({R(col, sp)},{crit}),"-")'
                     ).number_format = "0.0%"
        rr += 1
    ws0.cell(rr, 1, "Số câu theo dạng: xem cột 'Dạng câu' bên sheet câu hỏi; ô '-' nghĩa là bộ đó không có dạng này.")
    ws0.cell(rr, 1).font = Font(name=FONT, size=9, italic=True)
    style(ws0, f"A{h2 + 1}:E{rr - 1}")
    for r_ in range(h2 + 1, rr):
        for c in "BCDE":
            ws0[f"{c}{r_}"].alignment = Alignment(horizontal="center", vertical="top")

    # bảng 3: RAGAS theo nhóm
    r3 = rr + 2
    ws0.cell(r3, 1, "3. Chỉ số kiểu RAGAS theo nhóm câu (giám khảo: Claude)")
    ws0.cell(r3, 1).font = Font(name=FONT, size=11, bold=True)
    h3 = r3 + 1
    for j, h in enumerate(["Nhóm", "Số câu", "Answer Accuracy", "Context Precision", "Context Recall", "Faithfulness",
                           "MRR chunk vàng"], 1):
        ws0.cell(h3, j, h)
    style(ws0, f"A{h3}:G{h3}", bold=True, fill=HDR_FILL, color="FFFFFF", align="center")
    rr = h3 + 1
    D, L_, S_, T_, U_, W_ = (R(c, full) for c in "DLSTUW")
    for g in GROUP.values():
        ws0.cell(rr, 1, g)
        ws0.cell(rr, 2, f'=COUNTIF({D},A{rr})')
        ws0.cell(rr, 3, f'=AVERAGEIFS({L_},{D},A{rr})').number_format = "0.0%"
        ws0.cell(rr, 4, f'=IFERROR(AVERAGEIFS({S_},{D},A{rr}),"-")').number_format = "0.000"
        ws0.cell(rr, 5, f'=IFERROR(AVERAGEIFS({T_},{D},A{rr}),"-")').number_format = "0.000"
        ws0.cell(rr, 6, f'=IFERROR(AVERAGEIFS({U_},{D},A{rr}),"-")').number_format = "0.000"
        ws0.cell(rr, 7, f'=IFERROR(AVERAGEIFS({W_},{D},A{rr}),"-")').number_format = "0.000"
        rr += 1
    ws0.cell(rr, 1, "TỔNG")
    ws0.cell(rr, 2, f"=COUNTA({R('B', full)})")
    ws0.cell(rr, 3, f"=AVERAGE({L_})").number_format = "0.0%"
    for j, rg in zip(range(4, 8), (S_, T_, U_, W_)):
        ws0.cell(rr, j, f"=AVERAGE({rg})").number_format = "0.000"
    style(ws0, f"A{h3 + 1}:G{rr}")
    style(ws0, f"A{rr}:G{rr}", bold=True, fill=SUB_FILL)
    for r_ in range(h3 + 1, rr + 1):
        for c in "BCDEFG":
            ws0[f"{c}{r_}"].alignment = Alignment(horizontal="center", vertical="top")

    # bảng 4: Faithfulness qua các lượt (số liệu lịch sử, nhập tay từ các lượt chấm trước)
    r4 = rr + 2
    ws0.cell(r4, 1, "4. Faithfulness qua các lượt sửa lỗi (số liệu lịch sử từ các lượt chấm trước)")
    ws0.cell(r4, 1).font = Font(name=FONT, size=11, bold=True)
    h4 = r4 + 1
    for j, h in enumerate(["Nhóm", "Lượt 1 (trước sửa)", "Lượt 2", "Lượt 3 (hiện tại)"], 1):
        ws0.cell(h4, j, h)
    style(ws0, f"A{h4}:D{h4}", bold=True, fill=HDR_FILL, color="FFFFFF", align="center")
    hist = [("Tra cứu", .953, .974, 1.0), ("Tính toán", .972, 1.0, 1.0), ("Hình vẽ", .982, 1.0, .976),
            ("Đúng/Sai có tính toán", .958, .939, 1.0), ("TỔNG", .968, .984, .992)]
    for k, row in enumerate(hist, h4 + 1):
        for j, v in enumerate(row, 1):
            c = ws0.cell(k, j, v)
            if j > 1:
                c.number_format = "0.000"
    style(ws0, f"A{h4 + 1}:D{h4 + len(hist)}")
    style(ws0, f"A{h4 + len(hist)}:D{h4 + len(hist)}", bold=True, fill=SUB_FILL)
    for r_ in range(h4 + 1, h4 + len(hist) + 1):
        for c in "BCD":
            ws0[f"{c}{r_}"].alignment = Alignment(horizontal="center", vertical="top")
    ws0.column_dimensions["A"].width = 38
    for c in "BCDEFG":
        ws0.column_dimensions[c].width = 18

    # ------------------------------------------------------------ sheet giải thích
    notes = [
        ("Giải thích các chỉ số", None),
        ("Overall Accuracy", "Tỉ lệ câu hệ thống chọn đúng toàn bộ đáp án chuẩn."),
        ("Retrieval Hit Rate", "Tỉ lệ câu có đoạn giáo trình chứa đáp án (chunk vàng) nằm trong ngữ cảnh đưa cho mô hình. Chỉ tính câu có chunk vàng; câu tính toán dùng thẻ công thức nên thường không có."),
        ("Fallback Rate", "Tỉ lệ câu không do luồng chính trả lời (hết giờ, lỗi, hoặc phải dùng luồng dự phòng)."),
        ("Latency", "Thời gian xử lý mỗi câu, gồm truy xuất và gọi mô hình. Giới hạn của cuộc thi là 90 s/câu."),
        ("Context Precision", "Các đoạn giáo trình hữu ích có được xếp lên đầu trong top-8 không (average precision). 1,0 = mọi đoạn hữu ích đứng trước đoạn không hữu ích."),
        ("Context Recall", "Các ý cần để trả lời có đủ trong ngữ cảnh truy xuất không (tỉ lệ mệnh đề của đáp án chuẩn được ngữ cảnh hỗ trợ)."),
        ("Faithfulness", "Lời giải thích của hệ thống có bám vào ngữ cảnh không (tỉ lệ mệnh đề được ngữ cảnh hỗ trợ). Kiến thức đúng nhưng không có trong ngữ cảnh bị tính là không hỗ trợ."),
        ("MRR chunk vàng", "Trung bình của 1/hạng, với hạng là vị trí của chunk vàng trong kết quả truy xuất."),
        ("", None),
        ("Lưu ý khi đọc kết quả", None),
        ("Người chấm", "Các chỉ số RAGAS (Context Precision, Context Recall, Faithfulness) do Claude đóng vai giám khảo, theo barem viết sẵn; không dùng thư viện ragas và không gọi mô hình thương mại trong hệ thống được đánh giá."),
        ("Bộ câu hỏi", "82 câu do Claude tự viết từ giáo trình: 24 tra cứu, 18 tính toán, 12 đúng/sai có tính toán, 28 về hình vẽ/sơ đồ (21 hình). Bộ câu do người viết hệ thống tự soạn nên điểm có thể cao hơn khi gặp đề thật."),
        ("Hai lượt chạy", "Cột 'Hệ thống chọn' và điểm RAGAS lấy từ lượt chấm RAGAS; cột Đúng, Nhánh, Trúng chunk vàng, Dự phòng, Thời gian lấy từ một lượt chạy đo riêng (do mô hình có tính ngẫu nhiên nên hai lượt có thể lệch nhau)."),
        ("Nội dung giáo trình", "File này không chép nội dung các đoạn giáo trình; cột 'Mục sách chứa đáp án' chỉ ghi tên mục và số trang."),
    ]
    for r_, (a, b) in enumerate(notes, 1):
        wx.cell(r_, 1, a)
        if b is None:
            wx.cell(r_, 1).font = Font(name=FONT, size=12, bold=True)
        else:
            wx.cell(r_, 2, b)
            wx.cell(r_, 1).font = Font(name=FONT, size=10, bold=True)
            wx.cell(r_, 2).font = Font(name=FONT, size=10)
            wx.cell(r_, 2).alignment = Alignment(wrap_text=True, vertical="top")
            wx.cell(r_, 1).alignment = Alignment(vertical="top")
    wx.column_dimensions["A"].width = 24
    wx.column_dimensions["B"].width = 110

    for w in (ws0, ws, wx):
        w.sheet_view.showGridLines = False if w is ws0 or w is wx else True
    wb.save(args.out)
    mism = [i for i in order if (rep[i]["ok"]) != (dump[i]["pred"] == sorted(qs[i]["answer"]))]
    print("đã lưu", args.out, "| câu lệch giữa hai lượt:", mism)


if __name__ == "__main__":
    main()
