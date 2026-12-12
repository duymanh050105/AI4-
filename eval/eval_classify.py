"""So sánh regex và LLM trong việc nhận diện câu TÍNH TOÁN / LÝ THUYẾT trên eval/dev_classify.jsonl.

  INFER_BACKEND=vllm .venv/bin/python eval/eval_classify.py [--runs 3] [--out eval/classify_result.jsonl]

Bộ phân loại:
  regex_now  : parser.is_calc hiện tại. Câu multi: mỗi phương án ghép với dữ kiện ở thân đề thành phát biểu đúng/sai
               (đúng cách hướng "tách câu nhiều đáp án thành câu đúng/sai" sẽ dùng).
  regex_wide : có chữ số hoặc dãy bit (sau khi bỏ nhãn loại câu và tham chiếu "Hình 4.3", "RS-485"...) là tính toán.
  llm_zero   : Qwen gọi một lần mỗi câu, chỉ có định nghĩa.
  llm_few    : như trên, thêm ví dụ mẫu (không trùng bộ đánh giá).
Mỗi biến thể LLM chạy --runs lần (seed khác nhau); nhãn cuối theo đa số; đo thêm độ ổn định giữa các lần.
"""
import argparse
import json
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import parser, pipeline, reasoner  # noqa: E402

TF_OPTS = {"A": "Đúng", "B": "Sai"}

DEF = """Bạn phân loại câu hỏi trắc nghiệm về giáo trình "Mạng truyền thông công nghiệp". Xác định cách KIỂM TRA từng
phát biểu (hoặc cách tìm đáp án của câu hỏi):
- "tinh_toan": phải thực hiện phép tính hay thuật toán trên dữ kiện của đề mới biết đúng/sai hoặc tìm ra đáp án:
  số học, đổi đơn vị, áp công thức, CRC, bit chẵn lẻ, nhồi bit, khoảng cách Hamming, so sánh hai kết quả tính.
- "ly_thuyet": chỉ cần đọc / tra giáo trình: định nghĩa, đặc điểm, quy tắc, thông số của chuẩn, giá trị tra bảng,
  kể cả khi phát biểu có con số.
Lưu ý: có con số KHÔNG có nghĩa là tính toán (số tra bảng, thông số chuẩn là lý thuyết). Tên chuẩn như RS-485,
IEC 61158, 10BASE5 không phải số liệu. Phép tính có thể không có chữ "tính" (ví dụ "gửi chuỗi 0111111 thì trên dây là…").
Với câu nhiều đáp án: phân loại RIÊNG từng phương án; phương án dùng kèm dữ kiện nêu ở thân đề.
Trả lời bằng JSON đúng schema."""

FEW = """

Ví dụ:
- "Ở 187,5 kbit/s, mỗi đoạn PROFIBUS dài tối đa 1000 m." → ly_thuyet (tra Bảng 4.1)
- "Với 1 Mbit/s, bức điện 100 bit mất 100 µs." → tinh_toan
- "Ethernet 10 Mbit/s dùng mã Manchester." → ly_thuyet
- "Dãy 1110 thêm bit parity chẵn thành 11101." → tinh_toan
- "DeviceNet chỉ dùng khung CAN chuẩn với mã căn cước 11 bit." → ly_thuyet
- "Ở cùng tốc độ, khung 10 byte truyền xong nhanh hơn khung 20 byte." → tinh_toan (so sánh hai kết quả tính)
- Câu hỏi "Theo Bảng 4.10, 10BASE2 dài tối đa bao nhiêu mét/đoạn?" với phương án số → ly_thuyet (tra bảng)
- Câu hỏi "Bức điện 50 bit ở 10 kbit/s mất bao lâu?" → tinh_toan"""

LBL = {"tinh_toan": "calc", "ly_thuyet": "theory"}


def schema(letters=None):
    item = {"type": "object", "properties": {"ly_do": {"type": "string", "maxLength": 120},
                                             "loai": {"type": "string", "enum": ["tinh_toan", "ly_thuyet"]}},
            "required": ["ly_do", "loai"], "additionalProperties": False}
    if not letters:
        return item
    return {"type": "object", "properties": {k: item for k in letters}, "required": list(letters),
            "additionalProperties": False}


def user_msg(q):
    opts = "\n".join(f"{k}. {v}" for k, v in q["options"].items())
    if q["type"] == "multi":
        task = "Câu nhiều đáp án: phân loại RIÊNG từng phương án " + ", ".join(q["options"]) + "."
    elif q["type"] == "tf":
        task = "Câu đúng/sai: phân loại phát biểu."
    else:
        task = "Câu một đáp án: phân loại cách tìm đáp án của cả câu."
    return f"# Câu hỏi\n{q['question']}\n{opts}\n\n{task}"


def llm_classify(q, few, seed):
    sys_p = DEF + (FEW if few else "")
    letters = list(q["options"]) if q["type"] == "multi" else None
    t0 = time.time()
    r = reasoner.chat([{"role": "system", "content": sys_p}, {"role": "user", "content": user_msg(q)}],
                      schema=schema(letters), max_tokens=600, seed=seed, timeout=60)
    p = r["choices"][0]["parsed"] or {}
    if letters:
        out = {k: LBL.get((p.get(k) or {}).get("loai")) for k in letters}
    else:
        out = {"_": LBL.get(p.get("loai"))}
    return out, time.time() - t0


# ---------------- regex
def context(stem):
    """Dữ kiện ở thân đề (bỏ nhãn loại câu và câu hỏi "… nào …?"), ghép trước phương án thành phát biểu."""
    s = parser._TYPE_TAG.sub(" ", stem)
    sents = re.split(r"(?<=[.?!:])\s+", s.strip())
    keep = [x for x in sents if not re.search(r"\bnào\b|\?|select|chọn tất cả|câu hỏi nhiều|multiple", x, re.I)]
    return " ".join(keep).strip()


def statement(stem, opt):
    c = context(stem)
    return (c + " " + opt).strip().rstrip(".") + "."


def regex_now(q, stem):
    if q["type"] == "multi":
        return {k: ("calc" if parser.is_calc(statement(stem, v), TF_OPTS) else "theory") for k, v in q["options"].items()}
    return {"_": "calc" if parser.is_calc(stem, q["options"]) else "theory"}


def _has_num(t):
    t = parser._TYPE_TAG.sub(" ", t)
    t = parser._REF.sub(" ", t)
    return bool(re.search(r"\d", t))


def regex_wide(q, stem):
    if q["type"] == "multi":
        return {k: ("calc" if _has_num(v) else "theory") for k, v in q["options"].items()}
    txt = stem + " " + " ".join(q["options"].values()) if q["type"] == "single" else stem
    return {"_": "calc" if _has_num(txt) else "theory"}


# ---------------- chấm
def units(q):
    """[(khóa, nhãn, amb)]"""
    if q["type"] == "multi":
        return [(k, q["option_labels"][k], q["option_amb"][k]) for k in q["options"]]
    return [("_", q["label"], q["amb"])]


def metrics(rows, clf):
    def m(xs):
        if not xs:
            return "-"
        acc = sum(x["pred"][clf] == x["gold"] for x in xs) / len(xs)
        calc = [x for x in xs if x["gold"] == "calc"]
        pc = [x for x in xs if x["pred"][clf] == "calc"]
        rec = sum(x["pred"][clf] == "calc" for x in calc) / len(calc) if calc else float("nan")
        prec = sum(x["gold"] == "calc" for x in pc) / len(pc) if pc else float("nan")
        return f"đúng {acc:6.1%} | bắt được tính toán {rec:6.1%} | báo tính toán đúng {prec:6.1%} | n={len(xs)}"
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "eval" / "classify_result.jsonl"))
    args = ap.parse_args()
    qs = [json.loads(l) for l in (ROOT / "eval" / "dev_classify.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # LLM: mọi (câu, biến thể, lần chạy) gửi song song
    jobs = [(i, few, run) for i in range(len(qs)) for few in (False, True) for run in range(args.runs)]
    res, lat = {}, []

    def do(j):
        i, few, run = j
        try:
            return j, llm_classify(qs[i], few, seed=100 + run)
        except Exception as e:  # noqa: BLE001
            return j, ({}, 0.0, repr(e))
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        for j, r in ex.map(do, jobs):
            res[j] = r[0]
            lat.append(r[1])
    wall = time.time() - t0

    rows = []
    stab = defaultdict(list)
    for i, q in enumerate(qs):
        stem = pipeline.normalize_item({"id": q["id"], "question": q["question"], "options": q["options"]})["stem"]
        rn, rw = regex_now(q, stem), regex_wide(q, stem)
        for k, gold, amb in units(q):
            pred = {"regex_now": rn[k], "regex_wide": rw[k]}
            for few, name in ((False, "llm_zero"), (True, "llm_few")):
                votes = [res[(i, few, r)].get(k) for r in range(args.runs)]
                votes = [v for v in votes if v]
                pred[name] = Counter(votes).most_common(1)[0][0] if votes else "theory"
                pred[name + "_1run"] = votes[0] if votes else "theory"
                stab[name].append(len(set(votes)) == 1 and len(votes) == args.runs)
            rows.append({"id": q["id"], "opt": k, "type": q["type"], "trap": q["trap"], "amb": amb, "gold": gold,
                         "text": q["options"][k] if k != "_" else q["question"], "pred": pred})
    Path(args.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    clfs = ["regex_now", "regex_wide", "llm_zero_1run", "llm_zero", "llm_few_1run", "llm_few"]
    clear = [r for r in rows if not r["amb"]]
    print(f"Đơn vị chấm: {len(rows)} ({len(clear)} rõ ràng, {len(rows) - len(clear)} giáp ranh)\n")
    print("=== Trên các đơn vị rõ ràng ===")
    for c in clfs:
        print(f"{c:15} {metrics(clear, c)(clear)}")
    print("\n=== Theo loại câu (rõ ràng) ===")
    for t in ("tf", "single", "multi"):
        xs = [r for r in clear if r["type"] == t]
        for c in ("regex_now", "regex_wide", "llm_zero", "llm_few"):
            print(f"{t:6} {c:12} {metrics(xs, c)(xs)}")
    print("\n=== Ca giáp ranh: tỉ lệ báo 'tính toán' (nhãn gợi ý đều là tính toán, trừ ca định tính) ===")
    amb = [r for r in rows if r["amb"]]
    for c in ("regex_now", "regex_wide", "llm_zero", "llm_few"):
        print(f"{c:12} " + " ".join(f"{r['id']}{r['opt'] if r['opt'] != '_' else ''}:{'T' if r['pred'][c] == 'calc' else 'L'}" for r in amb))
    print("\n=== Theo nhóm bẫy (rõ ràng, % đúng) ===")
    groups = defaultdict(list)
    for r in clear:
        groups[r["trap"]].append(r)
    print(f"{'nhóm':32} {'n':>3} " + " ".join(f"{c:>10}" for c in ("regex_now", "regex_wide", "llm_zero", "llm_few")))
    for g, xs in sorted(groups.items(), key=lambda x: -len(x[1])):
        print(f"{g:32} {len(xs):>3} " + " ".join(f"{sum(x['pred'][c] == x['gold'] for x in xs) / len(xs):>10.0%}"
                                               for c in ("regex_now", "regex_wide", "llm_zero", "llm_few")))
    print("\n=== Độ ổn định LLM (cả", args.runs, "lần cùng nhãn) ===")
    for k, v in stab.items():
        print(f"{k}: {sum(v)}/{len(v)} ({sum(v) / len(v):.0%})")
    print(f"\nThời gian LLM: {len(lat)} lời gọi, TB {sum(lat) / len(lat):.2f}s/lời gọi, max {max(lat):.2f}s, "
          f"tổng {wall:.0f}s chạy song song 8 luồng. Regex: ~0 ms.")
    print("\n=== Các đơn vị rõ ràng bị phân loại sai ===")
    for r in clear:
        wrong = [c for c in ("regex_now", "regex_wide", "llm_zero", "llm_few") if r["pred"][c] != r["gold"]]
        if wrong:
            print(f"{r['id']}{'' if r['opt'] == '_' else r['opt']:2} gold={r['gold']:6} sai: {','.join(wrong):40} | {r['text'][:90]}")


if __name__ == "__main__":
    main()
