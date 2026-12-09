"""Kiểm thử giao diện Web UI và các endpoint FastAPI offline (ui_app.py)."""
import pytest
from fastapi import HTTPException

import ui_app
from agent import pipeline, reasoner


def test_registered_routes_and_offline_html():
    paths = {r.path for r in ui_app.app.routes}
    expected = {"/", "/api/health", "/api/datasets", "/api/datasets/{filename}", "/api/answer", "/api/check"}
    assert expected <= paths
    assert "/api/generate" not in paths

    resp = ui_app.index()
    assert resp.status_code == 200
    html = resp.body.decode("utf-8")
    assert "AI4Industry 2026" in html
    assert "https://" not in html and "http://" not in html


def test_health_and_datasets_endpoints(monkeypatch):
    monkeypatch.setattr(reasoner, "server_ready", lambda *a, **k: False)
    hd = ui_app.api_health()
    assert hd["status"] == "ok" and hd["chunks_count"] == 579 and hd["vllm_ready"] is False

    ds = ui_app.api_datasets()
    names = [x["name"] for x in ds]
    assert "dev_seed.jsonl" in names

    one = ui_app.api_get_dataset("dev_seed.jsonl")
    assert one["count"] >= 40

    with pytest.raises(HTTPException) as exc_404:
        ui_app.api_get_dataset("nonexistent_file.jsonl")
    assert exc_404.value.status_code == 404

    with pytest.raises(HTTPException) as exc_400:
        ui_app.api_get_dataset("../config.py")
    assert exc_400.value.status_code == 400


def test_check_endpoint_with_dev_dataset():
    first = ui_app.api_get_dataset("dev_seed.jsonl")["items"][0]
    chk_ok = ui_app.api_check(ui_app.CheckRequest(item=first, user_answer=first["answer"]))
    assert chk_ok["correct"] is True
    assert chk_ok["expected"] == first["answer"]

    wrong_opt = next(k for k in first["options"] if k not in first["answer"])
    chk_bad = ui_app.api_check(ui_app.CheckRequest(item=first, user_answer=[wrong_opt]))
    assert chk_bad["correct"] is False
    assert chk_bad["expected"] == first["answer"]


def test_answer_endpoint_with_excluded_options(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "answer",
        lambda payload: {
            "id": None,
            "type": "single",
            "is_calc": False,
            "answer": ["B"],
            "answer_text": ["10BASE-T"],
            "confidence": 0.95,
            "source": "main",
            "branch": "lookup",
            "excluded_options": payload.get("excluded_options", []),
            "evidence": "10BASE-T dùng cấu trúc hình sao và cáp xoắn cặp.",
            "citations": [{"chunk_id": "c0532", "breadcrumb": "Chương 4", "page_print": ["225", "225"]}],
            "elapsed": 0.12,
        },
    )
    d = ui_app.api_answer(
        ui_app.AnswerRequest(
            question="Chuẩn mạng nào dùng cấu trúc hình sao?",
            options={"A": "10BASE2", "B": "10BASE-T", "C": "10BASE5", "D": "Token Ring"},
            excluded_options=["A"],
        )
    )
    assert d["answer"] == ["B"] and d["excluded_options"] == ["A"]
