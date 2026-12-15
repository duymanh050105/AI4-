"""Báo cáo đánh giá tổng hợp: độ chính xác, truy xuất, dự phòng, độ trễ, VRAM; chia theo dạng câu.

  INFER_BACKEND=vllm .venv/bin/python eval/report.py [--out eval/REPORT.md]

Chạy pipeline.answer trên 5 bộ (dev_seed, dev_tf_calc, dev_figures, generated_mcq, golden_injection) và in 2 bảng
giống mẫu: (1) bảng tổng hợp theo bộ; (2) độ chính xác theo dạng câu.
Quy ước:
  - Retrieval Hit Rate: tỉ lệ câu có chunk vàng nằm trong ngữ cảnh đưa cho model (chỉ tính câu có gold_chunks).
  - Fallback Rate: tỉ lệ câu không do luồng chính trả lời (source != main) hoặc có lỗi.
  - single_negated: câu một đáp án có từ phủ định ở phần đề; is_book_typo: chunk vàng có dòng [Ghi chú] về lỗi in.
  - Đáp án chuẩn rỗng (câu ngoài phạm vi) tính đúng khi hệ thống trả độ tin cậy < 0,5.
"""
import argparse
import json
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import data, pipeline  # noqa: E402

SETS = [("dev_seed", "eval/dev_seed.jsonl"), ("dev_tf_calc", "eval/dev_tf_calc.jsonl"),
        ("dev_figures", "eval/dev_figures.jsonl"), ("generated_mcq", "tests/generated_mcq.jsonl"),
        ("golden_injection", "tests/golden_injection.jsonl")]
NEG = re.compile(r"\b(không|sai|ngoại trừ|trừ|chưa|không phải)\b", re.I)
BUCKETS = ["type:tf", "type:single_negated", "type:single", "type:multi", "is_calc", "is_book_typo"]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def vram() -> str:
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                                    text=True).strip().split(",")
        return f"{int(o[0]):,} / {int(o[1]):,} MiB (~{100 * int(o[0]) / int(o[1]):.0f}%)"
    except Exception:
        return "n/a"


def build_tables(rows, names, mem):
    """Dựng 2 bảng markdown cho các bộ trong `names` (cột TỔNG = gộp các bộ đó)."""
    rows = [x for x in rows if x["set"] in names]

    def acc(xs):
        return "—" if not xs else f"{100 * sum(x['ok'] for x in xs) / len(xs):.2f}% ({sum(x['ok'] for x in xs)}/{len(xs)})"

    cols = [(n, [x for x in rows if x["set"] == n]) for n in names] + [("TỔNG", rows)]
    head = "| Chỉ số | " + " | ".join(f"`{n}` ({len(xs)} câu)" for n, xs in cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    out = ["## 1. Bảng tổng hợp\n", head]

    def line(label, fn):
        out.append(f"| {label} | " + " | ".join(fn(xs) for _, xs in cols) + " |\n")

    line("Overall Accuracy", acc)
    line("Retrieval Hit Rate", lambda xs: (lambda h: "—" if not h else f"{100 * sum(x['hit'] for x in h) / len(h):.0f}% ({len(h)} câu có chunk vàng)")(
        [x for x in xs if x["hit"] is not None]))
    line("Fallback Rate (Timeout/Lỗi)", lambda xs: f"{100 * sum(x['fallback'] for x in xs) / len(xs):.2f}% ({sum(x['fallback'] for x in xs)}/{len(xs)})")
    line("Latency p50", lambda xs: f"{pct([x['elapsed'] for x in xs], 50):.2f}s")
    line("Latency p95", lambda xs: f"{pct([x['elapsed'] for x in xs], 95):.2f}s")
    line("Latency Max", lambda xs: f"{max(x['elapsed'] for x in xs):.2f}s")
    out.append(f"| VRAM sử dụng (vLLM) | {mem} (đo sau khi chạy xong, chung cho mọi cột) |\n")

    out.append("\n## 2. Phân tích chi tiết theo dạng câu hỏi\n\n")
    out.append("| Dạng câu | " + " | ".join(f"`{n}`" for n, _ in cols) + " |\n|---|" + "---|" * len(cols) + "\n")
    sel = {"type:tf": lambda x: x["type"] == "tf", "type:single_negated": lambda x: x["type"] == "single_negated",
           "type:single": lambda x: x["type"] == "single", "type:multi": lambda x: x["type"] == "multi",
           "is_calc": lambda x: x["is_calc"], "is_book_typo": lambda x: x["typo"] is True}
    for b in BUCKETS:
        out.append(f"| `{b}` | " + " | ".join(acc([x for x in xs if sel[b](x)]) for _, xs in cols) + " |\n")
    text = "".join(out)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "eval" / "REPORT.md"))
    ap.add_argument("--from-rows", help="dựng bảng từ file kết quả .jsonl đã có, không chạy lại model")
    ap.add_argument("--only", help="chỉ lấy các bộ này (phân tách bằng dấu phẩy), dùng cùng --from-rows")
    ap.add_argument("--vram", default="n/a", help="chuỗi VRAM ghi vào bảng khi dùng --from-rows")
    args = ap.parse_args()
    if args.from_rows:
        rows = [json.loads(l) for l in open(args.from_rows, encoding="utf-8") if l.strip()]
        names = args.only.split(",") if args.only else [n for n, _ in SETS]
        text = build_tables(rows, names, args.vram)
        Path(args.out).write_text(text, encoding="utf-8")
        print(text)
        return
    pipeline.warmup()
    cs = data.load_chunks()
    # ghi từng câu vào <out>.partial.jsonl; chạy lại thì bỏ qua câu đã có (máy sập giữa chừng không mất phần đã chạy)
    partial = Path(args.out).with_suffix(".partial.jsonl")
    rows = [json.loads(l) for l in partial.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if partial.exists() else []
    done = {(x["set"], x["id"]) for x in rows}
    pf = partial.open("a", encoding="utf-8")
    for name, f in SETS:
        for line in (ROOT / f).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q = json.loads(line)
            if (name, q["id"]) in done:
                continue
            item = {"id": q["id"], "question": q["question"], "options": q["options"]}
            if q.get("type"):
                item["type"] = q["type"]
            norm = pipeline.normalize_item(item)
            r = pipeline.answer(item)
            gold = sorted(q["answer"])
            ok = (r["confidence"] < 0.5) if not gold else (r["answer"] == gold)
            gc = q.get("gold_chunks") or []
            typo = any(data.notes(cs[c]) for c in gc if c in cs) if gc else None
            t = norm["type"]
            if t == "single" and NEG.search(norm["stem"]):
                t = "single_negated"
            rows.append({"set": name, "id": q["id"], "ok": ok, "type": t, "is_calc": norm["is_calc"], "typo": typo,
                         "hit": (bool(set(gc) & set(r.get("context_ids", []))) if gc else None),
                         "fallback": r.get("source") != "main" or bool(r.get("errors")), "elapsed": r["elapsed"],
                         "branch": r.get("branch")})
            pf.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            pf.flush()
            print(q["id"], "✓" if ok else "✗", r.get("branch"), r["elapsed"], flush=True)
    text = build_tables(rows, [n for n, _ in SETS], vram())
    Path(args.out).write_text(text, encoding="utf-8")
    Path(args.out).with_suffix(".jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
                                                    encoding="utf-8")
    print("\n" + text)
    print("Câu sai:", [(x["set"], x["id"]) for x in rows if not x["ok"]])


if __name__ == "__main__":
    main()
