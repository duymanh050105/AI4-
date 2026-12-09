import json,sys
rows=[json.loads(l) for l in open("eval/judge/dump.jsonl",encoding="utf-8")]
ids=set(sys.argv[1].split(",")) if len(sys.argv)>1 and sys.argv[1] else None
pref=sys.argv[2] if len(sys.argv)>2 else ""
for r in rows:
    if ids and r["id"] not in ids: continue
    if pref and not r["id"].startswith(pref): continue
    g=", ".join(r["options"][k] for k in r["gold"])
    print(f"## {r['id']} Q: {r['question']}\n   ĐÁP ÁN: {g} | gold_chunks {r['gold_chunks']} | thẻ {r['formulas']}")
    for i,c in enumerate(r["ranked"],1):
        bc=c["breadcrumb"].split("›")[-2:]
        print(f"   {i}. {c['id']} {'›'.join(bc).strip()[:70]} :: {c['snippet'][:110]}")
    rs=r["response"]
    if rs["kind"]=="calc":
        print(f"   RESP calc: {rs['formula'][:150]} | {rs['code'][:120]} = {rs['value']} {rs['unit']}" + (f" | fb: {rs.get('fallback_explain','')[:150]}" if rs.get('fallback_explain') else ""))
    else:
        print(f"   RESP: {rs.get('explain','')[:260]} | EV[{rs.get('evidence_chunk')}]: {rs.get('evidence','')[:160]}")
