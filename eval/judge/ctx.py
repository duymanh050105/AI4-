"""In đầy đủ một câu để chấm: câu hỏi, đáp án chuẩn, câu trả lời của hệ thống, thẻ công thức và
toàn văn các chunk top-K theo thứ tự xếp hạng.   .venv/bin/python eval/judge/ctx.py <id>"""
import json, sys
sys.path.insert(0, ".")
from agent import data
from agent.retrieval import load_formula_cards
cs = data.load_chunks()
cards = {f["id"]: f for f in load_formula_cards()}
rid = sys.argv[1]
r = next(json.loads(l) for l in open("eval/judge/dump.jsonl", encoding="utf-8") if json.loads(l)["id"] == rid)
print(f"# {r['id']} ({r['set']})\nCÂU HỎI: {r['question']}")
for k, v in r["options"].items():
    print(f"  {k}. {v}")
print(f"ĐÁP ÁN CHUẨN: {r['gold']}   HỆ THỐNG CHỌN: {r['pred']}   nhánh {r['branch']}")
print("CÂU TRẢ LỜI CỦA HỆ THỐNG:", json.dumps(r["response"], ensure_ascii=False))
for fid in r["formulas"]:
    print(f"\n[THẺ {fid}] {cards[fid]['title']}\n{cards[fid]['body']}")
for i, c in enumerate(r["ranked"], 1):
    t = cs[c["id"]]["text"].split()
    print(f"\n===== HẠNG {i}: {c['id']} | {cs[c['id']]['breadcrumb']} | tr.{c['page']}\n" + " ".join(t[:450]) + (" …" if len(t) > 450 else ""))
extra = [x for x in r["context_ids"] if x not in [c["id"] for c in r["ranked"]]]
if extra:
    print(f"\n(Ngữ cảnh còn gồm các chunk mở rộng: {extra} — xem bằng: .venv/bin/python eval/judge/chunk.py <id>)")
