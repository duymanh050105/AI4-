"""Tiến trình con của python_calc. Đọc mã từ stdin, in một dòng JSON ra stdout.

Chạy bằng `python -I` nên không đọc PYTHONPATH hay thư mục hiện tại.
Không import torch hay bất kỳ thư viện nặng nào.
"""
import ast
import builtins
import json
import math
import sys
from pathlib import Path

if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # chỉ để import agent.tools (mã của chính dự án)

limit = int(sys.argv[1])
try:
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
except ImportError:
    pass

from agent.tools import TOOL_FUNCS  # noqa: E402

SAFE_BUILTINS = {n: getattr(builtins, n)
                 for n in ("abs", "min", "max", "sum", "round", "len", "range", "int", "float", "bool",
                           "str", "pow", "divmod", "sorted", "list", "tuple", "dict", "enumerate",
                           "zip", "all", "any", "hex", "bin", "oct", "format", "chr", "ord")}
SAFE_BUILTINS["print"] = lambda *a, **k: None   # model hay gọi print(); bỏ qua thay vì báo lỗi
env = {"__builtins__": SAFE_BUILTINS, "math": math,
       "sqrt": math.sqrt, "log": math.log, "log2": math.log2, "log10": math.log10,
       "exp": math.exp, "pi": math.pi, **TOOL_FUNCS}


def out(ok, value=None, error=""):
    if isinstance(value, (bool, int, float, str, list, tuple, dict, type(None))):
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            value = repr(value)
    else:
        value = repr(value)
    print(json.dumps({"ok": ok, "value": value, "error": error}, ensure_ascii=False))


try:
    tree = ast.parse(sys.stdin.read())
    last = None
    # bỏ các lệnh print(...) ở cuối để không đè giá trị None lên result
    while (tree.body and isinstance(tree.body[-1], ast.Expr) and isinstance(tree.body[-1].value, ast.Call)
           and isinstance(tree.body[-1].value.func, ast.Name) and tree.body[-1].value.func.id == "print"):
        tree.body.pop()
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    # model hay quên "result = ...": khi đó lấy biến của phép gán cuối cùng
    last_assign = None
    if tree.body and isinstance(tree.body[-1], (ast.Assign, ast.AugAssign, ast.AnnAssign)):
        tgt = tree.body[-1].targets[0] if isinstance(tree.body[-1], ast.Assign) else tree.body[-1].target
        if isinstance(tgt, ast.Name):
            last_assign = tgt.id
    exec(compile(tree, "<calc>", "exec"), env)
    if last is not None:
        out(True, eval(compile(last, "<calc>", "eval"), env))
    elif "result" in env:
        out(True, env["result"])
    elif last_assign is not None:
        out(True, env[last_assign])
    else:
        out(False, None, "không có biểu thức cuối hoặc biến result")
except MemoryError:
    out(False, None, "hết bộ nhớ")
except BaseException as e:  # noqa: BLE001
    out(False, None, f"{type(e).__name__}: {e}")
