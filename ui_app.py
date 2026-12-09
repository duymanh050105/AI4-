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
      --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9;
      --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; --danger: #ef4444; --border: #334155;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 14px 22px; background: #0b1220; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
    h1 { margin: 0; font-size: 18px; }
    .badge { padding: 4px 10px; border-radius: 999px; font-size: 12px; background: #1e293b; border: 1px solid var(--border); color: var(--accent); }
    .tabs { display: flex; gap: 8px; padding: 14px 22px 0; }
    .tab-btn { padding: 10px 16px; border: 1px solid var(--border); border-bottom: none; border-radius: 8px 8px 0 0; background: #131c31; color: var(--muted); cursor: pointer; font-weight: 600; }
    .tab-btn.active { background: var(--card); color: var(--text); border-color: var(--accent); }
    main { padding: 0 22px 28px; }
    .panel { display: none; background: var(--card); border: 1px solid var(--border); border-radius: 0 10px 10px 10px; padding: 18px; }
    .panel.active { display: block; }
    .grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 18px; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
    label { display: block; font-size: 13px; color: var(--muted); margin: 10px 0 6px; font-weight: 600; }
    textarea, input, select { width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); background: #0f172a; color: var(--text); font-size: 14px; }
    textarea { min-height: 110px; resize: vertical; }
    .opt-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-top: 12px; }
    button { padding: 9px 14px; border-radius: 8px; border: 1px solid var(--border); background: #263349; color: var(--text); cursor: pointer; font-weight: 600; font-size: 13px; }
    button.primary { background: #0284c7; border-color: #38bdf8; }
    button.ok { background: #15803d; border-color: #22c55e; }
    button.warn { background: #b45309; border-color: #f59e0b; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .timer { font-size: 28px; font-weight: 800; font-variant-numeric: tabular-nums; padding: 8px 14px; border-radius: 8px; background: #0f172a; border: 1px solid var(--border); display: inline-block; }
    .timer.warn { color: var(--warn); border-color: var(--warn); }
    .timer.danger { color: var(--danger); border-color: var(--danger); }
    .box { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 14px; margin-top: 12px; }
    .ans-pill { display: inline-block; font-size: 26px; font-weight: 800; color: var(--ok); padding: 4px 14px; border: 2px solid var(--ok); border-radius: 10px; background: rgba(34,197,94,0.12); }
    .excl-group { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 6px; }
    .excl-chip { display: inline-flex; align-items: center; gap: 5px; padding: 6px 10px; border-radius: 6px; background: #0f172a; border: 1px solid var(--border); cursor: pointer; font-size: 13px; }
    .excl-chip input { width: auto; }
    .quiz-opt { display: flex; align-items: flex-start; gap: 10px; padding: 10px 12px; margin-top: 8px; border: 1px solid var(--border); border-radius: 8px; background: #0f172a; cursor: pointer; }
    .quiz-opt:hover { border-color: var(--accent); }
    .quiz-opt.selected { border-color: var(--accent); background: rgba(56,189,248,0.12); }
    .quiz-opt.correct { border-color: var(--ok); background: rgba(34,197,94,0.16); }
    .quiz-opt.wrong { border-color: var(--danger); background: rgba(239,68,68,0.16); }
    .quiz-opt input { width: auto; margin-top: 3px; }
    .cite { font-size: 12px; color: var(--muted); margin-top: 6px; line-height: 1.5; }
    .small { font-size: 12px; color: var(--muted); }
  </style>
</head>
<body>
  <header>
    <h1>AI4Industry 2026 — Hệ thống RAG &amp; Trắc nghiệm Kỹ thuật</h1>
    <div id="status-badge" class="badge">Đang kiểm tra hệ thống...</div>
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('live', this)">1. Thi đấu trực tiếp (90s)</button>
    <button class="tab-btn" onclick="switchTab('quiz', this)">2. Thi thử bộ đề</button>
  </div>

  <main>
    <!-- TAB 1: THI ĐẤU TRỰC TIẾP -->
    <section id="tab-live" class="panel active">
      <div class="grid">
        <div>
          <label>Đề bài (dán cả đề + A/B/C/D hoặc nhập riêng bên dưới)</label>
          <textarea id="live-q" placeholder="Ví dụ: Chuẩn mạng nào sau đây sử dụng cấu trúc hình sao và cáp xoắn cặp?&#10;a) 10BASE-T&#10;b) 10BASE2&#10;c) 10BASE5&#10;d) Token Ring"></textarea>

          <label>Phương án rời (tùy chọn — bỏ trống nếu đã nằm trong đề bài)</label>
          <div class="opt-grid">
            <input id="live-a" placeholder="A. ...">
            <input id="live-b" placeholder="B. ...">
            <input id="live-c" placeholder="C. ...">
            <input id="live-d" placeholder="D. ...">
          </div>

          <label>Chiến thuật chuyển lượt — Loại đáp án đối thủ đã chọn sai</label>
          <div class="excl-group">
            <label class="excl-chip"><input type="checkbox" name="excl" value="A"> Loại A</label>
            <label class="excl-chip"><input type="checkbox" name="excl" value="B"> Loại B</label>
            <label class="excl-chip"><input type="checkbox" name="excl" value="C"> Loại C</label>
            <label class="excl-chip"><input type="checkbox" name="excl" value="D"> Loại D</label>
          </div>

          <div class="row">
            <button class="primary" onclick="runLiveSolve()">Giải ngay</button>
            <button onclick="resetLiveTimer()">Bắt đầu / Reset 90s</button>
            <button onclick="clearLive()">Xóa trắng</button>
          </div>
        </div>

        <div>
          <div class="row" style="justify-content: space-between; margin-top: 0;">
            <div>
              <div class="small">Thời gian còn lại (giới hạn 90s · watchdog 70s)</div>
              <div id="live-timer" class="timer">90s</div>
            </div>
          </div>
          <div id="live-result" class="box">
            <div class="small">Chưa có kết quả. Bấm "Giải ngay" để hệ thống truy hồi và chọn đáp án.</div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: THI THỬ BỘ ĐỀ -->
    <section id="tab-quiz" class="panel">
      <div class="grid">
        <div>
          <div class="box" style="margin-top:0;">
            <strong>Nạp bộ đề có sẵn trong <code>eval/</code></strong>
            <div class="row">
              <select id="ds-select"></select>
              <button class="primary" onclick="loadDataset()">Nạp bộ đề</button>
            </div>
          </div>

          <div id="quiz-box" class="box" style="display:none;">
            <div class="row" style="justify-content: space-between; margin-top:0;">
              <strong id="quiz-progress">Câu 1/1</strong>
              <span id="quiz-score" class="badge">Đúng: 0/0</span>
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

        <div>
          <div class="small">Đồng hồ thi thử (90s / câu)</div>
          <div id="quiz-timer" class="timer">90s</div>
          <div id="quiz-agent-out" class="box">
            <div class="small">Kết quả đối chiếu của Agent cho câu thi thử sẽ hiện ở đây.</div>
          </div>
        </div>
      </div>
    </section>
  </main>

  <script>
    let liveSec = 90, liveIv = null;
    let quizSec = 90, quizIv = null;
    let quizItems = [], quizIdx = 0, quizChecked = {}, quizCorrectCount = 0;

    function switchTab(id, btn) {
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + id).classList.add('active');
      btn.classList.add('active');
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
      ['live-a','live-b','live-c','live-d'].forEach(id => document.getElementById(id).value = '');
      document.querySelectorAll('input[name="excl"]').forEach(c => c.checked = false);
      document.getElementById('live-result').innerHTML = '<div class="small">Đã xóa trắng.</div>';
    }

    function renderCitations(cites) {
      if (!cites || !cites.length) return '';
      return '<div class="cite"><strong>Căn cứ sách:</strong><br>' + cites.map(c =>
        `• [${c.chunk_id}] ${c.breadcrumb} (tr. ${Array.isArray(c.page_print) ? c.page_print.join('–') : c.page_print})`
      ).join('<br>') + '</div>';
    }

    async function runLiveSolve() {
      const q = document.getElementById('live-q').value.trim();
      if (!q) return alert('Vui lòng nhập câu hỏi!');
      resetLiveTimer();
      const opts = {};
      [['A','live-a'],['B','live-b'],['C','live-c'],['D','live-d']].forEach(([k,id]) => {
        const v = document.getElementById(id).value.trim();
        if (v) opts[k] = v;
      });
      const excluded = Array.from(document.querySelectorAll('input[name="excl"]:checked')).map(c => c.value);
      const resBox = document.getElementById('live-result');
      resBox.innerHTML = '<div class="small">Đang truy xuất và suy luận...</div>';
      const resp = await fetch('/api/answer', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: q, options: Object.keys(opts).length >= 2 ? opts : null, excluded_options: excluded})
      });
      const data = await resp.json();
      const ans = (data.answer || []).join(', ') || '—';
      const ansTxt = (data.answer_text || []).join(' | ');
      resBox.innerHTML = `
        <div class="ans-pill">Đáp án: ${ans}</div>
        <p style="margin:10px 0 6px; font-weight:600;">${ansTxt}</p>
        <div class="small">Độ tin cậy: <strong>${data.confidence}</strong> · Nguồn: ${data.source}/${data.branch} · Thời gian: ${data.elapsed}s${data.excluded_options?.length ? ' · Đã loại: ' + data.excluded_options.join(',') : ''}</div>
        ${data.evidence ? `<div class="box"><strong>Bằng chứng:</strong> ${data.evidence}</div>` : ''}
        ${renderCitations(data.citations)}
      `;
    }

    async function refreshHealth() {
      const r = await fetch('/api/health');
      const d = await r.json();
      const el = document.getElementById('status-badge');
      const llm = d.vllm_ready ? 'vLLM sẵn sàng' : (d.llm_local_exists ? 'Transformers local' : 'Chế độ Offline Retrieval');
      el.textContent = `Chunks: ${d.chunks_count} · ${llm}`;
      const sel = document.getElementById('ds-select');
      sel.innerHTML = d.datasets.map(ds => `<option value="${ds.name}">${ds.name} (${ds.count} câu)</option>`).join('');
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
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(_HTML_PAGE)
