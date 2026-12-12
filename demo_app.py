"""Giao diện demo hỏi đáp (Streamlit) cho agent trắc nghiệm giáo trình "Mạng truyền thông công nghiệp".

Chạy (cần server vLLM đang chạy: serve/start_vllm.sh):
    INFER_BACKEND=vllm .venv/bin/streamlit run demo_app.py

Hoàn toàn offline: chỉ gọi vLLM cục bộ, không gọi API ngoài.
"""
from __future__ import annotations

import os
import sys
import time
import json
from pathlib import Path

os.environ.setdefault("INFER_BACKEND", "vllm")   # tránh vô tình nạp thêm mô hình thứ hai lên GPU

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agent import aggregator, config, pipeline, reasoner  # noqa: E402

SAMPLE_FILES = [("dev_seed", "eval/dev_seed.jsonl"), ("dev_tf_calc", "eval/dev_tf_calc.jsonl"),
                ("dev_figures", "eval/dev_figures.jsonl"), ("generated_mcq", "tests/generated_mcq.jsonl"),
                ("golden_injection", "tests/golden_injection.jsonl")]
LETTERS = list("ABCD")
BRANCH_NAME = {"lookup": "Tra cứu (đọc giáo trình)", "calc": "Tính toán (mã Python)", "judge": "Chấm từng phương án"}
SOURCE_NAME = {"main": "Luồng chính", "fallback": "Luồng dự phòng", "heuristic": "Heuristic (không có kết quả model)"}

st.set_page_config(page_title="AI4Industry - Demo hỏi đáp", page_icon="🏭", layout="wide")
st.markdown("<style>#MainMenu, footer, [data-testid='stToolbar'], [data-testid='stDecoration'] {display:none !important;}"
            "div.block-container {padding-top: 2rem;}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Đang nạp chỉ mục và mô hình truy xuất (lần đầu mất ~20 giây)...")
def _warm() -> bool:
    pipeline.warmup()
    return True


@st.cache_data
def _samples() -> list[dict]:
    out = []
    for name, f in SAMPLE_FILES:
        p = ROOT / f
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                q = json.loads(line)
                q["_set"] = name
                out.append(q)
    return out


def _load_sample() -> None:
    """Callback khi chọn câu mẫu: điền vào các ô nhập."""
    label = st.session_state.get("sample_pick")
    if not label or label == "(không chọn)":
        return
    for q in _samples():
        if f"[{q['_set']}] {q['id']} - {q['question'][:70]}" == label:
            st.session_state["q"] = q["question"].strip()
            for i, k in enumerate(LETTERS):
                st.session_state[f"opt_{k}"] = (q.get("options") or {}).get(k, "")
            st.session_state["gold"] = sorted(q.get("answer") or [])
            st.session_state["gold_key"] = (q["question"].strip(), tuple((q.get("options") or {}).items()))
            return


def _winner(res: dict) -> tuple[dict, dict]:
    """(nguồn kết quả, mẫu thắng) để hiện lời giải thích/mã."""
    src = (res.get("main") if res.get("source") == "main" else res.get("fallback")) or res.get("main") or {}
    ss = src.get("samples") or []
    ans = res.get("answer")
    win = ([s for s in ss if s.get("answer") == ans] or [s for s in ss if s.get("approx") == ans] or ss or [{}])[0]
    return src, win


def solve(item: dict, excluded: list[str]) -> dict:
    t0 = time.time()
    q = pipeline.normalize_item(item)
    if len(q["options"]) < 2:
        return {"error": "Không tách được ít nhất 2 phương án."}
    try:
        ret = pipeline.get_retriever().retrieve(q["stem"], q["options"], q["is_calc"], per_option=q["type"] == "multi")
    except Exception as e:  # noqa: BLE001
        ret = pipeline._bm25_fallback_retrieve(q["stem"], q["options"], q["is_calc"], e)
    t_ret = time.time() - t0
    res = aggregator.solve(q["stem"], q["options"], ret, qtype=q["type"], is_calc=q["is_calc"], t_start=t0,
                           excluded_options=excluded or None, route=q.get("route"))
    return {"q": q, "ret": ret, "res": res, "t_ret": t_ret, "elapsed": time.time() - t0}


# ------------------------------------------------------------------ thanh bên
with st.sidebar:
    if not reasoner.server_ready():   # chỉ hiện khi có sự cố
        st.error("Chưa kết nối được vLLM. Chạy `serve/start_vllm.sh` rồi tải lại trang.")
    st.subheader("Câu mẫu")
    labels = ["(không chọn)"] + [f"[{q['_set']}] {q['id']} - {q['question'][:70]}" for q in _samples()]
    st.selectbox("Điền sẵn từ bộ câu hỏi", labels, key="sample_pick", on_change=_load_sample)

st.title("🏭 Demo hỏi đáp - Mạng truyền thông công nghiệp")
st.caption("Nhập câu hỏi trắc nghiệm, hệ thống tra giáo trình, tính toán nếu cần, rồi chọn đáp án kèm bằng chứng.")

QTYPES = {"Tự nhận diện": None, "Một đáp án": "single", "Đúng / Sai": "tf", "Nhiều đáp án": "multi"}
st.radio("Dạng câu hỏi", list(QTYPES), key="qtype_pick", horizontal=True,
         help="Chọn dạng câu để hệ thống không phải tự đoán. Với Đúng / Sai có thể để trống các phương án.")

tab1, tab2 = st.tabs(["Nhập từng ô", "Dán nguyên câu hỏi"])
item = None
with tab1:
    st.text_area("Câu hỏi", key="q", height=100, placeholder="Ví dụ: Tốc độ truyền 500 kbit/s thì thời gian bit là bao nhiêu?")
    cols = st.columns(2)
    for i, k in enumerate(LETTERS):
        cols[i % 2].text_input(f"Phương án {k}", key=f"opt_{k}")
    if st.button("Trả lời", type="primary", key="go1"):
        opts = {k: st.session_state.get(f"opt_{k}", "").strip() for k in LETTERS}
        opts = {k: v for k, v in opts.items() if v}
        item = {"id": "ui", "question": st.session_state.get("q", "").strip(), "options": opts}
with tab2:
    raw = st.text_area("Dán cả đề và các phương án (A. ... B. ... C. ... D. ...)", key="raw", height=200)
    if st.button("Trả lời", type="primary", key="go2"):
        item = {"id": "ui", "question": raw.strip()}

if item is not None:
    if not item["question"]:
        st.warning("Hãy nhập câu hỏi.")
        st.stop()
    if QTYPES.get(st.session_state.get("qtype_pick")):
        item["type"] = QTYPES[st.session_state["qtype_pick"]]
    _warm()
    with st.spinner("Đang suy luận..."):
        out = solve(item, [])
    st.session_state["last"] = out

out = st.session_state.get("last")
if out:
    if out.get("error"):
        st.error(out["error"])
        st.stop()
    q, ret, res = out["q"], out["ret"], out["res"]
    ans = res["answer"]
    st.divider()
    st.subheader("Kết quả")
    gold = st.session_state.get("gold")
    cur_key = (q["stem"], tuple(q["options"].items()))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Đáp án", ", ".join(ans) or "-")
    c2.metric("Độ tin cậy", f"{res['confidence']:.0%}")
    c3.metric("Nhánh xử lý", BRANCH_NAME.get(res["branch"], res["branch"]))
    c4.metric("Thời gian", f"{out['elapsed']:.1f} s", help=f"Truy xuất {out['t_ret']:.1f} s")
    st.progress(min(1.0, max(0.0, res["confidence"])))
    for k in ans:
        st.success(f"**{k}.** {q['options'].get(k, '')}")
    if gold and st.session_state.get("gold_key") and st.session_state["gold_key"][0] == q["stem"]:
        (st.info if ans == gold else st.error)(f"Đáp án chuẩn của câu mẫu: {', '.join(gold)} → "
                                               f"{'hệ thống ĐÚNG' if ans == gold else 'hệ thống SAI'}")
    if res.get("source") != "main":
        st.warning(f"Kết quả không đến từ luồng chính: {SOURCE_NAME.get(res.get('source'), res.get('source'))}.")

    src, win = _winner(res)
    st.subheader("Lập luận")
    if res["branch"] == "calc":
        if src.get("tf_compare"):
            st.markdown(f"**Phát biểu cần kiểm:** {src.get('tf_claim', '').strip()}")
            st.markdown(f"**Câu hỏi giá trị đưa cho model:** {src.get('tf_question')}")
        st.markdown(f"**Công thức:** {win.get('formula', '')}")
        st.code(win.get("code", ""), language="python")
        st.markdown(f"**Kết quả tính:** `{win.get('value')}` {win.get('unit', '')}")
        if src.get("approx"):
            st.caption("Không phương án nào khớp chính xác trong sai số 2%; chọn phương án gần nhất.")
        votes = [f"{s.get('value')} {s.get('unit', '')}".strip() for s in src.get("samples", []) if s.get("ok")]
        if votes:
            st.caption("Kết quả các mẫu: " + " · ".join(votes))
    else:
        if win.get("explain"):
            st.markdown(win["explain"])
        if win.get("evidence"):
            st.markdown("**Bằng chứng trong giáo trình** " + (f"(`{win.get('chunk')}`)" if win.get("chunk") else ""))
            st.info(win["evidence"])
        if res["branch"] == "judge" and src.get("judgements"):
            st.caption("Tỉ lệ phiếu chọn từng phương án: " + ", ".join(f"{k}: {v:.0%}" for k, v in src["judgements"].items()))

    with st.expander(f"Đoạn giáo trình truy xuất được ({len(ret.get('chunks', []))})"):
        from agent import data  # noqa: E402

        cs = data.load_chunks()
        for rank, cid in enumerate(ret.get("chunks", []), 1):
            c = cs[cid]
            words = c["text"].replace("\n", " ").split()
            st.markdown(f"**{rank}. `{cid}`** · {c['breadcrumb']} · tr. {c['page_print']}")
            st.caption(" ".join(words[:70]) + (" ..." if len(words) > 70 else ""))
    if ret.get("formulas"):
        st.caption("Thẻ công thức đã dùng: " + ", ".join(ret["formulas"]))
