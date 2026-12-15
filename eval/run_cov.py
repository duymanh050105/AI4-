"""Chạy bộ test bao phủ: truyền type như nút chọn trên giao diện, ghi nhánh, router, phương án bị mã Python ghi đè,
ngữ cảnh có chứa chunk đúng không, thời gian. Cũng đo riêng việc TỰ nhận diện dạng câu (không truyền type).

  INFER_BACKEND=vllm .venv/bin/python eval/run_cov.py eval/dev_cov100.jsonl eval/cov100_result.jsonl
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import aggregator, parser, pipeline

LAST = {}
_solve = aggregator.solve
def solve(*a, **k):
    r = _solve(*a, **k)
    LAST["r"] = r
    return r
aggregator.solve = solve
pipeline.aggregator.solve = solve

qs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
# chạy tiếp: câu đã có trong file kết quả thì bỏ qua (máy sập giữa chừng không mất phần đã chạy)
done = {json.loads(l)["id"] for l in open(sys.argv[2], encoding="utf-8") if l.strip()} if Path(sys.argv[2]).exists() else set()
out = open(sys.argv[2], "a", encoding="utf-8")
pipeline.warmup()
for d in qs:
    if d["id"] in done:
        continue
    LAST.clear()
    # dạng câu tự nhận diện (không có nút chọn) – chỉ để thống kê, không ảnh hưởng lời giải
    auto = pipeline.normalize_item({"id": d["id"], "question": d["question"], "options": d["options"]})["type"]
    t0 = time.time()
    r = pipeline.answer({"id": d["id"], "question": d["question"], "options": d["options"], "type": d["type"]})
    main = (LAST.get("r") or {}).get("main") or {}
    gold = sorted(d["answer"])
    pred = sorted(r["answer"])
    ctx = set(r.get("context_ids") or [])
    rec = {
        "id": d["id"], "group": d["group"], "type": d["type"], "kind": d["kind"], "auto_type": auto,
        "gold": gold, "pred": pred, "ok": pred == gold, "route": r["route"], "p_calc": r["p_calc"],
        "branch": r["branch"], "source": r["source"], "confidence": r["confidence"],
        "overrides": main.get("option_overrides"), "judge_answer": main.get("judge_answer"),
        "ctx_hit": bool(set(d.get("gold_chunks") or []) & ctx) if d.get("gold_chunks") else None,
        "elapsed": r["elapsed"], "errors": r.get("errors"),
    }
    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
    print(f"{d['id']:10} {'✓' if rec['ok'] else '✗'} gold={''.join(gold):5} pred={''.join(pred):5} "
          f"{d['type']:6} {r['branch'] or '-':10} p={r['p_calc']} ov={rec['overrides']} {r['elapsed']}s", flush=True)
