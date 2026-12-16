"""Giao diện Web UI + API nội bộ hoàn toàn offline cho AI4Industry 2026.

Chạy local hoặc trong Docker:
    uvicorn ui_app:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import config, data, parser, pipeline, reasoner  # noqa: E402

EVAL_DIR = ROOT / "eval"

app = FastAPI(title="AI4Industry 2026 Offline RAG UI", version="1.0.0")


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1)
    options: dict[str, str] | list[str] | None = None
    type: str | None = None
    excluded_options: list[str] = Field(default_factory=list)


class CheckRequest(BaseModel):
    item: dict[str, Any]
    user_answer: list[str] | str


def _list_eval_datasets() -> list[dict]:
    out = []
    if not EVAL_DIR.exists():
        return out
    for p in sorted(EVAL_DIR.glob("*.jsonl")):
        if p.is_file():
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            out.append({"name": p.name, "count": len(lines)})
    return out


def _normalize_eval_item(raw: dict, idx: int) -> dict:
    item = dict(raw)
    item.setdefault("id", f"q_{idx:03d}")
    opts = item.get("options")
    if isinstance(opts, list):
        opts = {parser.LETTERS[i]: str(v) for i, v in enumerate(opts)}
    elif isinstance(opts, dict):
        opts = {str(k).upper(): str(v) for k, v in opts.items()}
    else:
        parsed = parser.parse(str(item.get("question") or ""))
        opts = parsed["options"]
    item["options"] = opts

    ans = item.get("answer") or []
    if isinstance(ans, str):
        ans = [ans]
    item["answer"] = [str(a).strip().upper() for a in ans if str(a).strip()]

    if "gold_chunks" not in item and "gold_chunk_ids" in item:
        item["gold_chunks"] = item["gold_chunk_ids"]
    return item


def _safe_eval_filename(name: str) -> Path:
    clean = Path(name).name
    if clean != name or not re.fullmatch(r"[A-Za-z0-9_.\-]+\.jsonl", clean):
        raise HTTPException(status_code=400, detail="Tên file không hợp lệ (chỉ chấp nhận .jsonl trong eval/)")
    return EVAL_DIR / clean


@app.get("/api/health")
def api_health() -> dict:
    return {
        "status": "ok",
        "backend": config.INFER_BACKEND,
        "vllm_ready": reasoner.server_ready(),
        "llm_local_exists": config.LLM_PATH.exists(),
        "chunks_count": len(data.load_chunks()),
        "datasets": _list_eval_datasets(),
    }


@app.get("/api/datasets")
def api_datasets() -> list[dict]:
    return _list_eval_datasets()


@app.get("/api/datasets/{filename}")
def api_get_dataset(filename: str) -> dict:
    path = _safe_eval_filename(filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy bộ đề {filename}")
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    items = [_normalize_eval_item(r, i + 1) for i, r in enumerate(rows)]
    return {"name": filename, "count": len(items), "items": items}


@app.post("/api/answer")
def api_answer(req: AnswerRequest) -> dict:
    payload: dict[str, Any] = {"question": req.question, "excluded_options": req.excluded_options}
    if req.options:
        payload["options"] = req.options
    if req.type:
        payload["type"] = req.type
    return pipeline.answer(payload)


@app.post("/api/check")
def api_check(req: CheckRequest) -> dict:
    item = _normalize_eval_item(req.item, 1)
    expected = sorted(item.get("answer") or [])
    user = [req.user_answer] if isinstance(req.user_answer, str) else list(req.user_answer)
    user_norm = sorted({str(u).strip().upper() for u in user if str(u).strip()})
    opts = item.get("options") or {}

    chunks = data.load_chunks()
    citations = []
    for cid in item.get("gold_chunks") or []:
        if cid in chunks:
            c = chunks[cid]
            citations.append({"chunk_id": cid, "breadcrumb": c["breadcrumb"], "page_print": c["page_print"]})

    return {
        "correct": bool(expected) and user_norm == expected,
        "user_answer": user_norm,
        "expected": expected,
        "expected_text": [opts.get(k, "") for k in expected],
        "evidence": item.get("evidence") or "",
        "citations": citations,
    }


_HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI4Industry 2026 — Offline RAG &amp; Trắc Nghiệm</title>
  <style>
    :root {
      --bg: #eef2f9; --card: #ffffff; --soft: #f6f8fc; --muted: #64748b; --text: #0f172a; --head: #ffffff;
      --accent: #2563eb; --accent2: #3b82f6; --accent-soft: #eaf1ff; --ok: #16a34a; --ok-soft: #e8f7ee;
      --warn: #d97706; --danger: #dc2626; --border: #e2e8f0;
      --shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.06);
    }
    [data-theme="dark"] {
      --bg: #0b1220; --card: #131c2f; --soft: #0f1829; --muted: #94a3b8; --text: #e8eef9; --head: #0f1829;
      --accent: #3b82f6; --accent2: #60a5fa; --accent-soft: rgba(59,130,246,.16); --ok: #22c55e; --ok-soft: rgba(34,197,94,.14);
      --warn: #f59e0b; --danger: #f87171; --border: #26324a;
      --shadow: 0 1px 2px rgba(0,0,0,.3), 0 8px 24px rgba(0,0,0,.25);
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
    svg.i { width: 16px; height: 16px; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; flex: none; }

    /* ===== Header ===== */
    header { background: var(--head); border-bottom: 1px solid var(--border); border-top: 3px solid var(--accent); }
    .head-in { max-width: 1280px; margin: 0 auto; padding: 14px 28px; display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
    .logo { width: 44px; height: 44px; border-radius: 12px; background: linear-gradient(135deg, var(--accent2), var(--accent)); color: #fff; display: grid; place-items: center; box-shadow: 0 6px 14px rgba(37,99,235,.3); }
    .logo svg { width: 24px; height: 24px; }
    .brand h1 { margin: 0; font-size: 19px; font-weight: 800; letter-spacing: -.01em; }
    .brand div { font-size: 11px; color: var(--muted); letter-spacing: .06em; text-transform: uppercase; }
    .head-sep { width: 1px; height: 32px; background: var(--border); }
    .chip { display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; background: var(--soft); border: 1px solid var(--border); color: var(--muted); white-space: nowrap; }
    .chip.ok { background: var(--ok-soft); border-color: transparent; color: var(--ok); }
    .chip.bad { color: var(--danger); }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
    .head-right { margin-left: auto; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .theme-btn { width: 36px; height: 36px; padding: 0; display: grid; place-items: center; border-radius: 999px; }

    /* ===== Tabs ===== */
    .tabs { max-width: 1280px; margin: 22px auto 0; padding: 0 28px; display: flex; gap: 8px; }
    .tab-btn { display: inline-flex; align-items: center; gap: 8px; padding: 9px 18px; border-radius: 999px; border: 1px solid var(--border); background: var(--card); color: var(--muted); font-weight: 700; font-size: 13px; cursor: pointer; }
    .tab-btn:hover { color: var(--text); }
    .tab-btn.active { background: var(--accent); border-color: var(--accent); color: #fff; box-shadow: 0 6px 14px rgba(37,99,235,.25); }

    /* ===== Layout ===== */
    main { max-width: 1280px; margin: 0 auto; padding: 24px 28px 48px; }
    .panel { display: none; }
    .panel.active { display: block; }
    .grid { display: grid; grid-template-columns: 1.3fr 1fr; gap: 24px; align-items: stretch; }
    @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 16px; box-shadow: var(--shadow); display: flex; flex-direction: column; min-width: 0; }
    .card-h { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 16px 22px; border-bottom: 1px solid var(--border); flex-wrap: wrap; }
    .card-h h2 { margin: 0; font-size: 14px; font-weight: 800; letter-spacing: .04em; text-transform: uppercase; display: flex; align-items: center; gap: 9px; color: var(--text); }
    .card-h h2 svg { color: var(--accent); width: 18px; height: 18px; }
    .card-b { padding: 22px; flex: 1; }

    /* ===== Form ===== */
    .lbl { display: block; font-size: 12px; font-weight: 800; letter-spacing: .05em; text-transform: uppercase; color: var(--text); margin: 22px 0 10px; }
    .lbl small { font-weight: 500; text-transform: none; letter-spacing: 0; color: var(--muted); font-size: 13px; }
    .lbl:first-child { margin-top: 0; }
    textarea, input[type=text], select { width: 100%; padding: 11px 14px; border-radius: 12px; border: 1px solid var(--border); background: var(--card); color: var(--text); font-size: 14px; font-family: inherit; }
    textarea:focus, input[type=text]:focus, select:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37,99,235,.15); }
    .editor { border: 1px solid var(--border); border-radius: 12px; overflow: hidden; background: var(--card); }
    .editor:focus-within { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37,99,235,.15); }
    .editor-bar { display: flex; justify-content: flex-end; gap: 8px; padding: 8px 12px; background: var(--soft); border-bottom: 1px solid var(--border); }
    .editor-bar .chip { padding: 2px 10px; font-size: 11px; background: var(--card); }
    .editor-bar button.chip { cursor: pointer; }
    .editor textarea { border: none; border-radius: 0; box-shadow: none !important; min-height: 190px; resize: vertical; line-height: 1.65; }
    .seg { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; padding: 6px; border: 1px solid var(--border); background: var(--soft); border-radius: 14px; }
    .seg label { display: flex; align-items: center; justify-content: center; margin: 0; gap: 5px; padding: 10px 4px; border-radius: 10px; font-size: 13px; font-weight: 700; white-space: nowrap; color: var(--text); background: var(--card); border: 1px solid var(--border); cursor: pointer; }
    .seg label:hover { border-color: var(--accent); }
    .seg input { display: none; }
    .seg label:has(input:checked) { background: linear-gradient(180deg, var(--accent2), var(--accent)); border-color: var(--accent); color: #fff; box-shadow: 0 6px 14px rgba(37,99,235,.28); }
    @media (max-width: 760px) { .seg { grid-template-columns: 1fr 1fr; } }
    .opt-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    @media (max-width: 640px) { .opt-grid { grid-template-columns: 1fr; } }
    .opt { position: relative; }
    .opt b { position: absolute; left: 10px; top: 50%; transform: translateY(-50%); width: 22px; height: 22px; border-radius: 50%; background: var(--accent-soft); color: var(--accent); font-size: 11px; display: grid; place-items: center; }
    .opt input { padding-left: 42px; }
    .opt .rm { position: absolute; right: 8px; top: 50%; transform: translateY(-50%); width: 26px; height: 26px; padding: 0; border-radius: 50%; font-size: 15px; line-height: 1; color: var(--muted); }
    .opt .rm:hover { color: var(--danger); border-color: var(--danger); }
    .opt.has-rm input { padding-right: 40px; }
    .opt-add { margin-top: 12px; padding: 8px 14px; border-style: dashed; color: var(--accent); }
    .excl-group { display: flex; gap: 10px; flex-wrap: wrap; }
    .excl-chip { display: inline-flex; align-items: center; gap: 7px; padding: 8px 14px; margin: 0; border-radius: 10px; background: var(--card); border: 1px solid var(--border); cursor: pointer; font-size: 13px; font-weight: 600; color: var(--text); text-transform: none; letter-spacing: 0; }
    .excl-chip:hover { border-color: var(--accent); }
    .excl-chip input { width: auto; accent-color: var(--danger); }
    .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-top: 24px; }
    button { display: inline-flex; align-items: center; justify-content: center; gap: 8px; padding: 11px 18px; border-radius: 12px; border: 1px solid var(--border); background: var(--card); color: var(--text); cursor: pointer; font-weight: 700; font-size: 13px; font-family: inherit; transition: background .15s, border-color .15s, transform .05s; }
    button:hover { background: var(--soft); border-color: #94a3b8; }
    button:active { transform: translateY(1px); }
    button.primary { background: linear-gradient(180deg, var(--accent2), var(--accent)); border-color: var(--accent); color: #fff; box-shadow: 0 8px 18px rgba(37,99,235,.3); letter-spacing: .03em; }
    button.primary:hover { filter: brightness(1.06); }
    button.ok { background: var(--ok); border-color: var(--ok); color: #fff; }
    button:disabled { opacity: .5; cursor: not-allowed; }

    /* ===== Result ===== */
    .timer { font-variant-numeric: tabular-nums; font-weight: 800; }
    .timer.warn { color: var(--warn); border-color: var(--warn); }
    .timer.danger { color: var(--danger); border-color: var(--danger); }
    .timer-big { font-size: 34px; padding: 6px 18px; border-radius: 12px; background: var(--card); border: 1px solid var(--border); display: inline-block; margin-top: 8px; }
    #live-result:has(.empty) { display: flex; flex-direction: column; }
    .empty { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 20px 10px; min-height: 420px; }
    .empty svg { width: 120px; height: 120px; color: var(--accent); }
    .empty h3 { margin: 6px 0 8px; font-size: 22px; font-weight: 800; }
    .empty p { margin: 0 auto; max-width: 340px; color: var(--muted); font-size: 14px; }
    .ans-pill { display: inline-block; font-size: 26px; font-weight: 800; color: var(--ok); padding: 4px 16px; border: 2px solid var(--ok); border-radius: 12px; background: var(--ok-soft); }
    .box { background: var(--soft); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-top: 14px; }
    .cite { font-size: 12px; color: var(--muted); margin-top: 8px; line-height: 1.6; }
    .small { font-size: 12px; color: var(--muted); }
    .quiz-opt { display: flex; align-items: flex-start; gap: 10px; padding: 11px 14px; margin-top: 10px; border: 1px solid var(--border); border-radius: 12px; background: var(--card); cursor: pointer; }
    .quiz-opt:hover { border-color: var(--accent); }
    .quiz-opt.correct { border-color: var(--ok); background: var(--ok-soft); }
    .quiz-opt.wrong { border-color: var(--danger); background: rgba(220,38,38,.08); }
    .quiz-opt input { width: auto; margin-top: 4px; }
  </style>
</head>
<body>
  <header>
    <div class="head-in">
      <div class="logo"><svg class="i" viewBox="0 0 24 24"><rect x="7" y="7" width="10" height="10" rx="2"/><path d="M9 3v2M15 3v2M9 19v2M15 19v2M3 9h2M3 15h2M19 9h2M19 15h2"/></svg></div>
      <div class="brand"><h1>AI4Industry 2026</h1><div>Hệ thống RAG &amp; Trắc nghiệm Kỹ thuật</div></div>
      <div class="head-sep"></div>
      <span class="chip" id="mode-chip">Thi đấu trực tiếp</span>
      <div class="head-right">
        <span class="chip" id="chip-rag"><span class="dot"></span><span>Đang kiểm tra...</span></span>
        <span class="chip" id="chip-llm"><span class="dot"></span><span>LLM</span></span>
        <span class="chip" id="chip-lat"><svg class="i" viewBox="0 0 24 24"><path d="M13 2L4 14h7l-1 8 9-12h-7z"/></svg><span>Độ trễ: —</span></span>
        <button class="theme-btn" id="theme-btn" title="Đổi giao diện sáng / tối" onclick="toggleTheme()"><svg class="i" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg></button>
      </div>
    </div>
  </header>

  <main>
    <!-- TAB 1: THI ĐẤU TRỰC TIẾP -->
    <section id="tab-live" class="panel active">
      <div class="grid">
        <div class="card">
          <div class="card-h">
            <h2><svg class="i" viewBox="0 0 24 24"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/></svg>Đề bài &amp; cấu hình câu hỏi</h2>
            <span class="chip">Hỗ trợ dán trực tiếp câu hỏi &amp; đáp án (A/B/C/D)</span>
          </div>
          <div class="card-b">
            <div class="editor">
              <div class="editor-bar">
                <span class="chip" id="char-count">0 ký tự</span>
                <button class="chip" type="button" onclick="pasteQ()">Dán nhanh</button>
              </div>
              <textarea id="live-q" oninput="updateCount()" placeholder="Ví dụ: Chuẩn mạng nào sau đây sử dụng cấu trúc hình sao và cáp xoắn cặp?&#10;a) 10BASE-T&#10;b) 10BASE2&#10;c) 10BASE5&#10;d) Token Ring"></textarea>
            </div>

            <span class="lbl">Dạng câu hỏi</span>
            <div class="seg">
              <label><svg class="i" viewBox="0 0 24 24"><path d="M13 2L4 14h7l-1 8 9-12h-7z"/></svg><input type="radio" name="qtype" value="" checked> Tự động</label>
              <label><svg class="i" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="3"/></svg><input type="radio" name="qtype" value="single"> 1 đáp án</label>
              <label><svg class="i" viewBox="0 0 24 24"><path d="M5 12l4 4 10-10"/></svg><input type="radio" name="qtype" value="tf"> Đúng / Sai</label>
              <label><svg class="i" viewBox="0 0 24 24"><rect x="3" y="3" width="18" height="18" rx="3"/><path d="M8 12l3 3 5-6"/></svg><input type="radio" name="qtype" value="multi"> Nhiều đáp án</label>
              <label title="Câu hỏi dạng: Có bao nhiêu nhận định đúng/sai? (nhận định đánh số (1) (2)… trong đề, phương án là số: A.1 B.2…)"><svg class="i" viewBox="0 0 24 24"><path d="M5 9h14M5 15h14M10 4L8 20M16 4l-2 16"/></svg><input type="radio" name="qtype" value="count"> Đếm nhận định</label>
            </div>

            <span class="lbl">Phương án rời <small>(tùy chọn — bỏ trống nếu đã nằm trong đề bài)</small></span>
            <div class="opt-grid" id="opt-grid"></div>
            <button type="button" class="opt-add" id="opt-add" onclick="addOpt()">+ Thêm phương án</button>

            <div class="row">
              <button class="primary" onclick="runLiveSolve()"><svg class="i" viewBox="0 0 24 24"><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8zM19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z"/></svg>GIẢI NGAY</button>
              <button onclick="resetLiveTimer()"><svg class="i" viewBox="0 0 24 24"><path d="M3 12a9 9 0 0 1 15-6.7L21 8M21 3v5h-5M21 12a9 9 0 0 1-15 6.7L3 16M3 21v-5h5"/></svg>Bắt đầu / Reset 90s</button>
              <button onclick="clearLive()"><svg class="i" viewBox="0 0 24 24"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14M10 11v5M14 11v5"/></svg>Xóa trắng</button>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-h">
            <h2><svg class="i" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/></svg>Kết quả truy hồi AI (RAG Engine)</h2>
            <span class="chip timer" id="live-timer" title="Giới hạn 90s · watchdog 70s">90s</span>
          </div>
          <div class="card-b" style="display:flex; flex-direction:column;">
            <div id="live-result" style="flex:1;">
              <div class="empty">
                <svg class="i" viewBox="0 0 24 24" style="stroke-width:1"><circle cx="6" cy="12" r="2"/><circle cx="12" cy="6" r="2"/><circle cx="12" cy="18" r="2"/><circle cx="18" cy="12" r="2"/><path d="M8 11l2-3M8 13l2 3M14 7l2 3M14 17l2-3M8 12h8M12 8v8"/></svg>
                <h3>Chưa có kết quả</h3>
                <p>Nhập đề bài và bấm "Giải ngay" để hệ thống truy hồi tri thức kỹ thuật và đưa ra đáp án tối ưu.</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: THI THỬ BỘ ĐỀ -->
    <section id="tab-quiz" class="panel">
      <div class="grid">
        <div class="card">
          <div class="card-h"><h2><svg class="i" viewBox="0 0 24 24"><path d="M4 5h16v14H4zM4 10h16"/></svg>Bộ đề thi thử</h2></div>
          <div class="card-b">
            <div class="box" style="margin-top:0;">
              <strong>Nạp bộ đề có sẵn trong <code>eval/</code></strong>
              <div class="row" style="margin-top:12px;">
                <select id="ds-select" style="flex:1; min-width:200px;"></select>
                <button class="primary" onclick="loadDataset()">Nạp bộ đề</button>
              </div>
            </div>

            <div id="quiz-box" class="box" style="display:none;">
              <div class="row" style="justify-content: space-between; margin-top:0;">
                <strong id="quiz-progress">Câu 1/1</strong>
                <span id="quiz-score" class="chip">Đúng: 0/0</span>
              </div>
              <p id="quiz-stem" style="font-size:16px; font-weight:600; line-height:1.5;"></p>
              <div id="quiz-options"></div>
              <div class="row">
                <button class="ok" onclick="checkQuizAnswer()">Kiểm tra đáp án</button>
                <button class="primary" onclick="askAgentForQuiz()">Hỏi Agent</button>
                <button onclick="prevQuiz()">← Câu trước</button>
                <button onclick="nextQuiz()">Câu sau →</button>
              </div>
              <div id="quiz-feedback" class="box" style="display:none;"></div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-h">
            <h2><svg class="i" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/></svg>Kết quả đối chiếu của Agent</h2>
            <span class="chip timer" id="quiz-timer" title="90s / câu">90s</span>
          </div>
          <div class="card-b">
            <div id="quiz-agent-out"><div class="small">Kết quả đối chiếu của Agent cho câu thi thử sẽ hiện ở đây.</div></div>
          </div>
        </div>
      </div>
    </section>
  </main>

  <script>
    let liveSec = 90, liveIv = null;
    let quizSec = 90, quizIv = null;
    let quizItems = [], quizIdx = 0, quizChecked = {}, quizCorrectCount = 0;
    const MODE_NAMES = {live: 'Thi đấu trực tiếp', quiz: 'Thi thử bộ đề'};

    function switchTab(id, btn) {
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + id).classList.add('active');
      btn.classList.add('active');
      document.getElementById('mode-chip').textContent = MODE_NAMES[id];
    }

    function toggleTheme() {
      const dark = document.documentElement.getAttribute('data-theme') !== 'dark';
      document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
      try { localStorage.setItem('ai4i-theme', dark ? 'dark' : 'light'); } catch (e) {}
    }
    try { const t = localStorage.getItem('ai4i-theme'); if (t) document.documentElement.setAttribute('data-theme', t); } catch (e) {}

    const OPT_LETTERS = 'ABCDEFGH';
    let optCount = 4, tfMode = false;
    function renderOpts(n, reset) {
      const grid = document.getElementById('opt-grid');
      const keep = {};
      if (!reset) grid.querySelectorAll('input').forEach(i => keep[i.dataset.k] = i.value);
      optCount = n;
      grid.innerHTML = OPT_LETTERS.slice(0, n).split('').map((k, i) => {
        const removable = i === n - 1 && n > 2 && !tfMode;
        return `<div class="opt${removable ? ' has-rm' : ''}"><b>${k}</b><input type="text" data-k="${k}" placeholder="Phương án ${k} ...">${removable ? '<button type="button" class="rm" title="Bỏ phương án này" onclick="removeOpt()">×</button>' : ''}</div>`;
      }).join('');
      grid.querySelectorAll('input').forEach(i => { i.value = keep[i.dataset.k] || ''; });
      const add = document.getElementById('opt-add');
      add.style.display = (n >= 8 || tfMode) ? 'none' : '';
      add.textContent = n >= 8 ? '' : `+ Thêm phương án ${OPT_LETTERS[n]} (tối đa 8)`;
    }
    function onTypeChange() {
      const t = document.querySelector('input[name="qtype"]:checked').value;
      if (t === 'tf') {
        tfMode = true;
        renderOpts(2, true);
        const ins = document.querySelectorAll('#opt-grid input');
        ins[0].value = 'Đúng'; ins[1].value = 'Sai';
        ins.forEach(i => i.readOnly = true);
      } else if (tfMode) {
        tfMode = false;
        renderOpts(4, true);
      }
    }
    document.querySelectorAll('input[name="qtype"]').forEach(r => r.addEventListener('change', onTypeChange));

    function addOpt() {
      if (optCount >= 8) return;
      renderOpts(optCount + 1);
      document.querySelector('#opt-grid input[data-k="' + OPT_LETTERS[optCount - 1] + '"]').focus();
    }
    function removeOpt() { if (optCount > 2) renderOpts(optCount - 1); }
    renderOpts(4, true);

    function updateCount() {
      document.getElementById('char-count').textContent = document.getElementById('live-q').value.length + ' ký tự';
    }
    async function pasteQ() {
      try {
        const t = await navigator.clipboard.readText();
        document.getElementById('live-q').value = t;
        updateCount();
      } catch (e) { alert('Trình duyệt không cho đọc clipboard — hãy bấm vào ô đề bài rồi nhấn Ctrl+V.'); }
    }

    function updateTimerUI(elId, sec) {
      const el = document.getElementById(elId);
      el.textContent = sec + 's';
      el.classList.remove('warn', 'danger');
      if (sec <= 10) el.classList.add('danger');
      else if (sec <= 20) el.classList.add('warn');
    }

    function resetLiveTimer() {
      clearInterval(liveIv);
      liveSec = 90;
      updateTimerUI('live-timer', liveSec);
      liveIv = setInterval(() => {
        if (liveSec > 0) liveSec--;
        updateTimerUI('live-timer', liveSec);
      }, 1000);
    }

    function resetQuizTimer() {
      clearInterval(quizIv);
      quizSec = 90;
      updateTimerUI('quiz-timer', quizSec);
      quizIv = setInterval(() => {
        if (quizSec > 0) quizSec--;
        updateTimerUI('quiz-timer', quizSec);
      }, 1000);
    }

    function clearLive() {
      document.getElementById('live-q').value = '';
      updateCount();
      tfMode = false;
      renderOpts(4, true);
      document.querySelector('input[name="qtype"][value=""]').checked = true;
      document.getElementById('live-result').innerHTML = '<div class="small">Đã xóa trắng.</div>';
    }

    function renderCitations(cites) {
      if (!cites || !cites.length) return '';
      return '<div class="cite"><strong>Căn cứ sách:</strong><br>' + cites.map(c =>
        `• [${c.chunk_id}] ${c.breadcrumb} (tr. ${Array.isArray(c.page_print) ? c.page_print.join('–') : c.page_print})`
      ).join('<br>') + '</div>';
    }

    function setLatency(sec) {
      document.querySelector('#chip-lat span').textContent = 'Độ trễ: ' + sec + 's';
    }

    async function runLiveSolve() {
      const q = document.getElementById('live-q').value.trim();
      if (!q) return alert('Vui lòng nhập câu hỏi!');
      resetLiveTimer();
      const opts = {};
      document.querySelectorAll('#opt-grid input').forEach(inp => {
        const v = inp.value.trim();
        if (v) opts[inp.dataset.k] = v;
      });
      const qtype = document.querySelector('input[name="qtype"]:checked').value;
      const resBox = document.getElementById('live-result');
      resBox.innerHTML = '<div class="small">Đang truy xuất và suy luận...</div>';
      const resp = await fetch('/api/answer', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: q, options: Object.keys(opts).length >= 2 ? opts : null, type: qtype || null})
      });
      const data = await resp.json();
      const ans = (data.answer || []).join(', ') || '—';
      const ansTxt = (data.answer_text || []).join(' | ');
      if (data.elapsed !== undefined) setLatency(data.elapsed);
      resBox.innerHTML = `
        <div class="ans-pill">Đáp án: ${ans}</div>
        <p style="margin:10px 0 6px; font-weight:600;">${ansTxt}</p>
        <div class="small">Độ tin cậy: <strong>${data.confidence}</strong> · Nguồn: ${data.source}/${data.branch} · Thời gian: ${data.elapsed}s${data.excluded_options?.length ? ' · Đã loại: ' + data.excluded_options.join(',') : ''}</div>
        ${renderCount(data)}
        ${data.evidence ? `<div class="box"><strong>Bằng chứng:</strong> ${data.evidence}</div>` : ''}
        ${renderCitations(data.citations)}
      `;
    }

    function esc(t) { return String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;'); }
    function renderCount(d) {
      if (!d.count_detail) return '';
      const kind = d.count_ask === 'sai' ? 'sai' : 'đúng';
      return `<div class="box"><strong>Đếm nhận định ${kind}: ${d.count}/${d.count_detail.length}</strong>` +
        (d.count_exact === false ? ' <span class="small">(không có phương án đúng bằng số đếm — đã chọn phương án gần nhất)</span>' : '') +
        d.count_detail.map((c, i) => `<div class="cite">${c.true ? '✓' : '✗'} <strong>(${i + 1})</strong> ${esc(c.text)}</div>`).join('') + '</div>';
    }

    function setChip(id, ok, text) {
      const el = document.getElementById(id);
      el.classList.toggle('ok', ok);
      el.classList.toggle('bad', !ok);
      el.querySelector('span:last-child').textContent = text;
    }

    async function refreshHealth() {
      try {
        const r = await fetch('/api/health');
        const d = await r.json();
        setChip('chip-rag', true, 'RAG Live');
        setChip('chip-llm', !!d.vllm_ready, d.vllm_ready ? 'vLLM sẵn sàng' : (d.llm_local_exists ? 'Transformers local' : 'Chỉ truy hồi (offline)'));
        const sel = document.getElementById('ds-select');
        sel.innerHTML = d.datasets.map(ds => `<option value="${ds.name}">${ds.name} (${ds.count} câu)</option>`).join('');
      } catch (e) {
        setChip('chip-rag', false, 'Mất kết nối');
      }
    }

    async function loadDataset() {
      const name = document.getElementById('ds-select').value;
      if (!name) return;
      const r = await fetch('/api/datasets/' + encodeURIComponent(name));
      const d = await r.json();
      startQuiz(d.items);
    }

    function startQuiz(items) {
      quizItems = items || [];
      quizIdx = 0; quizChecked = {}; quizCorrectCount = 0;
      document.getElementById('quiz-box').style.display = quizItems.length ? 'block' : 'none';
      if (quizItems.length) renderQuizItem();
    }

    function renderQuizItem() {
      const it = quizItems[quizIdx];
      document.getElementById('quiz-progress').textContent = `Câu ${quizIdx + 1}/${quizItems.length} (${it.id || ''})`;
      const done = Object.keys(quizChecked).length;
      document.getElementById('quiz-score').textContent = `Đúng: ${quizCorrectCount}/${done}`;
      document.getElementById('quiz-stem').textContent = it.question;
      const isMulti = it.type === 'multi';
      const box = document.getElementById('quiz-options');
      box.innerHTML = Object.entries(it.options || {}).map(([k, v]) => `
        <label class="quiz-opt" id="qopt-${k}">
          <input type="${isMulti ? 'checkbox' : 'radio'}" name="quiz-ans" value="${k}">
          <span><strong>${k}.</strong> ${v}</span>
        </label>
      `).join('');
      document.getElementById('quiz-feedback').style.display = 'none';
      document.getElementById('quiz-agent-out').innerHTML = '<div class="small">Bấm "Hỏi Agent" để hệ thống tự giải và đối chiếu.</div>';
      resetQuizTimer();
    }

    async function checkQuizAnswer() {
      const it = quizItems[quizIdx];
      const picked = Array.from(document.querySelectorAll('input[name="quiz-ans"]:checked')).map(el => el.value);
      if (!picked.length) return alert('Hãy chọn ít nhất 1 đáp án!');
      const r = await fetch('/api/check', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({item: it, user_answer: picked})
      });
      const res = await r.json();
      if (!(quizIdx in quizChecked)) {
        quizChecked[quizIdx] = res.correct;
        if (res.correct) quizCorrectCount++;
      }
      document.getElementById('quiz-score').textContent = `Đúng: ${quizCorrectCount}/${Object.keys(quizChecked).length}`;
      Object.keys(it.options || {}).forEach(k => {
        const el = document.getElementById('qopt-' + k);
        el.classList.remove('correct', 'wrong');
        if (res.expected.includes(k)) el.classList.add('correct');
        else if (picked.includes(k)) el.classList.add('wrong');
      });
      const fb = document.getElementById('quiz-feedback');
      fb.style.display = 'block';
      fb.innerHTML = `
        <strong style="color:${res.correct ? 'var(--ok)' : 'var(--danger)'}">${res.correct ? '✓ Chính xác!' : '✗ Chưa đúng!'}</strong>
        <div>Đáp án đúng: <strong>${res.expected.join(', ')}</strong> — ${res.expected_text.join(' | ')}</div>
        ${res.evidence ? `<div class="cite"><strong>Căn cứ:</strong> ${res.evidence}</div>` : ''}
        ${renderCitations(res.citations)}
      `;
    }

    async function askAgentForQuiz() {
      const it = quizItems[quizIdx];
      const out = document.getElementById('quiz-agent-out');
      out.innerHTML = '<div class="small">Agent đang giải câu hỏi...</div>';
      const r = await fetch('/api/answer', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: it.question, options: it.options, type: it.type})
      });
      const d = await r.json();
      if (d.elapsed !== undefined) setLatency(d.elapsed);
      out.innerHTML = `
        <div class="ans-pill">Agent chọn: ${(d.answer || []).join(', ')}</div>
        <p style="font-weight:600;">${(d.answer_text || []).join(' | ')}</p>
        <div class="small">Độ tin cậy: ${d.confidence} · ${d.source}/${d.branch} · ${d.elapsed}s</div>
        ${d.evidence ? `<div class="cite"><strong>Bằng chứng:</strong> ${d.evidence}</div>` : ''}
        ${renderCitations(d.citations)}
      `;
    }

    function prevQuiz() { if (quizIdx > 0) { quizIdx--; renderQuizItem(); } }
    function nextQuiz() { if (quizIdx < quizItems.length - 1) { quizIdx++; renderQuizItem(); } }

    refreshHealth();
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(_HTML_PAGE)
