"""Bước 10: tổng hợp đáp án có watchdog.

Mỗi câu chạy song song hai luồng trên cùng server vLLM:
- dự phòng: 1 mẫu không thinking (nhanh, vài giây);
- chính: cấu hình trong config.MAIN (nhiều mẫu, có thể bật thinking), bỏ phiếu.
Đến WATCHDOG_S mà luồng chính chưa xong thì dùng dự phòng; đến HARD_LIMIT_S mà cả hai chưa có thì
chọn phương án bằng heuristic từ khóa. Không bao giờ ném lỗi ra ngoài.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, wait

from agent import branches, config

BRANCH_FUNCS = {"lookup": branches.lookup, "calc": branches.calc, "judge": branches.judge}


def choose_branch(qtype: str, is_calc: bool) -> str:
    # câu nhiều đáp án luôn chấm từng phương án, kể cả khi có số liệu: nhánh tính chỉ trả được một giá trị
    if qtype == "multi":
        return "judge"
    if is_calc:
        return "calc"
    return "lookup"   # single và tf (tf là câu một đáp án với phương án Đúng/Sai)


def _words(s: str) -> set[str]:
    return set(re.findall(r"[\wÀ-ỹ]+", s.lower()))


def heuristic(options: dict[str, str], context: str) -> list[str]:
    """Đáp án khi mọi lời gọi model thất bại: phương án có tỉ lệ từ xuất hiện trong ngữ cảnh cao nhất."""
    ctx = _words(context)
    best = max(options, key=lambda k: (len(_words(options[k]) & ctx) / max(1, len(_words(options[k])))))
    return [best]


def _filter_options(options: dict[str, str], excluded_options=None) -> tuple[dict[str, str], list[str]]:
    """Loại các phương án đã biết đối thủ chọn sai (chiến thuật chuyển lượt), luôn giữ ít nhất 1 phương án."""
    if not excluded_options:
        return dict(options), []
    req = {str(x).strip().upper().rstrip(".)") for x in excluded_options if str(x).strip()}
    applied = [k for k in options if k.upper() in req]
    filtered = {k: v for k, v in options.items() if k.upper() not in req}
    if not filtered:
        return dict(options), []
    return filtered, applied


def _ok(fut) -> dict | None:
    if fut is None or not fut.done() or fut.exception() is not None:
        return None
    r = fut.result()
    return r if r.get("answer") else None


def solve(stem: str, options: dict[str, str], retrieval: dict, *, qtype: str = "single", is_calc: bool = False,
          t_start: float | None = None, main_cfg: dict | None = None, branch: str | None = None,
          excluded_options=None) -> dict:
    """Trả về {answer, confidence, source (main|fallback|heuristic), branch, main, fallback, errors, elapsed, excluded_options}."""
    t_start = t_start or time.time()
    branch = branch or choose_branch(qtype, is_calc)
    fn = BRANCH_FUNCS[branch]
    multi = branch == "judge"
    main_cfg = dict(main_cfg or config.MAIN[branch])
    extra = {"multi": False} if branch == "lookup" else {}
    active_options, applied_excluded = _filter_options(options, excluded_options)

    def left(limit):
        return max(1.0, t_start + limit - time.time())

    ex = ThreadPoolExecutor(2)
    f_fb = ex.submit(fn, stem, active_options, retrieval, thinking=False, n=1, seed=0,
                     timeout=left(config.HARD_LIMIT_S), **extra)
    f_main = ex.submit(fn, stem, active_options, retrieval, seed=1, timeout=left(config.WATCHDOG_S),
                       **main_cfg, **extra)
    wait([f_main], timeout=left(config.WATCHDOG_S))
    main = _ok(f_main)
    errors = [repr(f.exception()) for f in (f_main, f_fb) if f.done() and f.exception() is not None]

    if main is not None:
        res, source = main, "main"
    else:
        wait([f_fb], timeout=left(config.HARD_LIMIT_S))
        fb = _ok(f_fb)
        if fb is not None:
            res, source = fb, "fallback"
            res = dict(res, confidence=round(0.8 * res.get("confidence", 0.0), 3))
        else:
            res, source = {"answer": heuristic(active_options, retrieval.get("context", "")), "confidence": 0.0}, "heuristic"
        errors = [repr(f.exception()) for f in (f_main, f_fb) if f.done() and f.exception() is not None]
    ex.shutdown(wait=False, cancel_futures=True)

    fb_now = _ok(f_fb)
    conf = res.get("confidence", 0.0)
    if source == "main" and fb_now is not None and fb_now["answer"] == res["answer"]:
        conf = min(1.0, conf + 0.1)        # hai luồng độc lập cùng kết luận
    answer = res["answer"] if multi else res["answer"][:1]
    return {"answer": answer, "confidence": round(conf, 3), "source": source, "branch": branch,
            "main": main, "fallback": fb_now, "errors": errors, "elapsed": time.time() - t_start,
            "excluded_options": applied_excluded}
