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

from agent import branches, config, parser

BRANCH_FUNCS = {"lookup": branches.lookup, "calc": branches.calc, "judge": branches.judge}


def judge_single(qtype: str, is_calc: bool, stem: str | None) -> bool:
    """Câu một đáp án hỏi phát biểu SAI / KHÔNG đúng / ngoại trừ: chấm từng phương án rồi chọn 1 phương án sai,
    phần đảo do mã làm. Hỏi thẳng model "phương án nào không đúng" thì model 4B hay chọn nhầm phát biểu đúng."""
    return qtype == "single" and not is_calc and bool(stem) and parser.is_negated(stem)


def choose_branch(qtype: str, is_calc: bool, stem: str | None = None, route: str | None = None) -> str:
    """route từ agent/router.py (calc | lookup | ambiguous); None thì theo is_calc như trước."""
    if route == "ambiguous":
        # nhiều đáp án / hỏi phát biểu SAI: nhánh chấm từng phương án đã tự tính lại phương án có số
        if qtype == "multi" or judge_single(qtype, False, stem):
            return "judge"
        # đúng/sai: nhánh tính của câu đúng/sai đã chạy kèm nhánh tra cứu và trọng tài (_tf_arbitrate)
        return "calc" if qtype == "tf" else "ambiguous"
    # câu nhiều đáp án luôn chấm từng phương án, kể cả khi có số liệu: nhánh tính chỉ trả được một giá trị
    if qtype == "multi" or judge_single(qtype, is_calc, stem):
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


TF_CALC_TRUST = 0.8   # nhánh tính chỉ thắng nhánh tra cứu khi ≥ 4/5 mẫu tính ra cùng kết luận


def _tf_arbitrate(calc: dict | None, lk: dict | None) -> dict | None:
    """Trọng tài câu đúng/sai có số: hai nhánh đồng ý → giữ; khác nhau → nhánh tính chỉ thắng khi nó thật sự
    so được kết quả tính với phát biểu (tf_compare) và các mẫu đồng thuận cao; ngược lại theo nhánh tra cứu."""
    if calc is None or lk is None:
        return calc or (dict(lk, arbitrated="lookup_only") if lk else None)
    if calc["answer"] == lk["answer"]:
        return dict(calc, arbitrated="agree", lookup=lk)
    if calc.get("tf_compare") and calc.get("confidence", 0.0) >= TF_CALC_TRUST:
        return dict(calc, arbitrated="calc", lookup=lk)
    return dict(lk, arbitrated="lookup", calc=calc)


def _amb_arbitrate(calc: dict | None, lk: dict | None) -> dict | None:
    """Trọng tài vùng mập mờ (router không chắc câu cần tính): kết quả tính chỉ thắng khi nó thật sự khớp đúng
    một phương án trong sai số 2% (không phải khớp gần đúng, không phải nhờ nhánh tra cứu chọn hộ) và các mẫu
    đồng thuận đủ cao; ngược lại theo nhánh tra cứu."""
    if calc is None or lk is None:
        return calc or (dict(lk, arbitrated="lookup_only") if lk else None)
    if calc["answer"] == lk["answer"]:
        return dict(calc, arbitrated="agree", lookup=lk)
    calc_ok = (calc.get("matched") and not calc.get("approx") and not calc.get("fallback")
               and len(calc["answer"]) == 1 and calc.get("confidence", 0.0) >= config.AMB_CALC_TRUST)
    if calc_ok:
        return dict(calc, arbitrated="calc", lookup=lk)
    return dict(lk, arbitrated="lookup", calc=calc)


def solve(stem: str, options: dict[str, str], retrieval: dict, *, qtype: str = "single", is_calc: bool = False,
          t_start: float | None = None, main_cfg: dict | None = None, branch: str | None = None,
          excluded_options=None, route: str | None = None) -> dict:
    """Trả về {answer, confidence, source (main|fallback|heuristic), branch, main, fallback, errors, elapsed, excluded_options}."""
    t_start = t_start or time.time()
    branch = branch or choose_branch(qtype, is_calc, stem, route)
    amb = branch == "ambiguous"     # chạy nhánh tính (luồng chính) song song nhánh tra cứu, rồi trọng tài
    fn = BRANCH_FUNCS["calc" if amb else branch]
    multi = branch == "judge" and qtype == "multi"
    main_cfg = dict(main_cfg or config.MAIN["calc" if amb else branch])
    extra = ({"multi": False} if branch == "lookup" else
             {"count": 1} if branch == "judge" and qtype != "multi" else {})
    active_options, applied_excluded = _filter_options(options, excluded_options)

    def left(limit):
        return max(1.0, t_start + limit - time.time())

    # câu đúng/sai có số liệu: số trong phát biểu có thể là giả thiết để tính HOẶC chính là dữ kiện cần tra
    # (vd "tối đa 126 trạm", "1500 kbit/s thì 200 m" là số liệu bảng). Chạy thêm nhánh tra cứu song song rồi trọng tài.
    tf_cross = qtype == "tf" and branch == "calc"
    # nhánh judge: phương án nào có phép tính thì kiểm thêm bằng mã, song song với judge (phương án lý thuyết giữ judge)
    opt_calc = branch == "judge" and config.OPT_CALC
    ex = ThreadPoolExecutor(3 if tf_cross or amb or opt_calc else 2)
    # vùng mập mờ: luồng dự phòng là nhánh tra cứu 1 mẫu (nhanh, an toàn khi câu thực ra là tra cứu)
    f_fb = (ex.submit(branches.lookup, stem, active_options, retrieval, thinking=False, n=1, seed=0,
                      timeout=left(config.HARD_LIMIT_S), multi=False) if amb else
            ex.submit(fn, stem, active_options, retrieval, thinking=False, n=1, seed=0,
                      timeout=left(config.HARD_LIMIT_S), **extra))
    f_main = ex.submit(fn, stem, active_options, retrieval, seed=1, timeout=left(config.WATCHDOG_S),
                       **main_cfg, **extra)
    f_lk = (ex.submit(branches.lookup, stem, active_options, retrieval, seed=1, timeout=left(config.WATCHDOG_S),
                      multi=False, **config.MAIN["lookup"]) if tf_cross or amb else None)
    f_oc = (ex.submit(branches.option_checks, stem, active_options, retrieval, seed=1,
                      timeout=left(config.WATCHDOG_S)) if opt_calc else None)
    wait([f_main] + [f for f in (f_lk, f_oc) if f], timeout=left(config.WATCHDOG_S))
    main = _ok(f_main)
    if opt_calc and main is not None:
        oc = f_oc.result() if f_oc.done() and f_oc.exception() is None else None   # chưa xong / lỗi: giữ judge
        main = branches.apply_option_checks(main, oc, active_options, stem, count=extra.get("count"))
    if tf_cross:
        main = _tf_arbitrate(main, _ok(f_lk))
    elif amb:
        main = _amb_arbitrate(main, _ok(f_lk))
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


def solve_count(stem: str, statements: dict[str, str], options: dict[str, str], retrieval: dict, *, ask: str = "dung",
                **kw) -> dict:
    """Câu hỏi đếm ("có bao nhiêu nhận định đúng/sai?"): nhánh judge chấm từng nhận định như câu nhiều đáp án
    (đề trung tính "nhận định nào đúng?" nên phiếu là đúng/sai thô, không bị đảo), mã đếm rồi chọn phương án có số đó.
    Không dùng danh sách đáp án của judge vì nó luôn giữ ít nhất 1 phương án, trong khi số nhận định đúng có thể là 0."""
    res = solve(stem, statements, retrieval, qtype="multi", branch="judge", **kw)
    src = res.get("main") if res.get("source") == "main" else None
    share = (src or {}).get("judgements") or {}
    letters = list(statements)
    if share:
        truth = {k: share.get(k, 0.0) >= 0.5 for k in letters}
        conf = 1.0
        for k in letters:
            conf *= max(share.get(k, 0.0), 1 - share.get(k, 0.0))
    else:                                   # luồng dự phòng / heuristic không có phiếu từng nhận định
        truth = {k: k in res["answer"] for k in letters}
        conf = 0.5 * res.get("confidence", 0.0)
    n = sum(truth.values()) if ask == "dung" else sum(not v for v in truth.values())
    vals = {k: parser.option_count_value(v, len(letters)) for k, v in options.items()}
    hit = [k for k, v in vals.items() if v == n]
    exact = bool(hit)
    if hit:
        pick = hit[0]
    else:                                   # không phương án nào bằng số đếm: lấy phương án gần nhất, hạ độ tin cậy
        known = {k: v for k, v in vals.items() if v is not None}
        pick = min(known, key=lambda k: abs(known[k] - n)) if known else next(iter(options))
        conf *= 0.5
    detail = [{"id": k, "text": statements[k], "true": truth[k], "p_true": round(share.get(k, 0.0), 2) if share else None}
              for k in letters]
    return dict(res, answer=[pick], confidence=round(conf, 3), count=n, count_ask=ask, count_exact=exact,
                count_detail=detail, branch="count")
