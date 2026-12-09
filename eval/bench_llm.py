"""Đo bước 7: thời gian sinh và VRAM khi chạy đủ 3 model (vLLM + embedding + reranker).

Chạy khi server đã bật:  .venv/bin/python eval/bench_llm.py
"""
import statistics
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import reasoner  # noqa: E402
from agent.retrieval import Retriever  # noqa: E402

STEM = "Trong phương pháp truy nhập bus CSMA/CD, khi phát hiện xung đột thì trạm sẽ làm gì?"
OPTIONS = {"A": "Tiếp tục gửi cho hết khung", "B": "Dừng gửi, phát tín hiệu jam rồi chờ một thời gian ngẫu nhiên",
           "C": "Chuyển token cho trạm kế tiếp", "D": "Chờ trạm chủ cho phép"}
LETTERS = list(OPTIONS)


def gpu_used_mb() -> int:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(out.decode().split()[0])


def messages(context: str) -> list[dict]:
    opts = "\n".join(f"{k}. {v}" for k, v in OPTIONS.items())
    return [
        {"role": "system", "content": "Bạn trả lời câu hỏi trắc nghiệm về mạng truyền thông công nghiệp, chỉ dựa "
                                      "trên tài liệu được cung cấp. Trả lời bằng JSON."},
        {"role": "user", "content": f"Tài liệu:\n{context}\n\nCâu hỏi: {STEM}\n{opts}"},
    ]


def run(label, fn, reps=3):
    lat, toks, ok = [], [], 0
    for i in range(reps):
        r = fn(i)
        lat.append(r["latency"])
        toks.append(r["usage"].get("completion_tokens", 0))
        ok += sum(c["parsed"] is not None for c in r["choices"])
        n = len(r["choices"])
    ans = [c["parsed"]["dap_an"] if c["parsed"] else None for c in r["choices"]]
    print(f"{label:42} {statistics.mean(lat):6.1f}s (max {max(lat):5.1f})  "
          f"token ra TB {statistics.mean(toks):6.0f}  JSON hợp lệ {ok}/{reps * n}  đáp án lần cuối {ans}")


def main():
    if not reasoner.server_ready():
        sys.exit("vLLM chưa chạy: bật serve/start_vllm.sh trước")
    base = gpu_used_mb()
    ret = Retriever()
    res = ret.retrieve(STEM, OPTIONS, False)
    ctx = res["context"]
    print(f"VRAM: chỉ vLLM + desktop = {base} MB; thêm embedding + reranker = {gpu_used_mb()} MB / 12288 MB")
    msgs = messages(ctx)
    p = reasoner.client().chat.completions.create(model="qwen", messages=msgs, max_tokens=1,
                                                  extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    print(f"Ngữ cảnh: {len(ctx.split())} từ = {p.usage.prompt_tokens} token prompt\n")

    single = reasoner.answer_schema(LETTERS)
    run("không thinking, 1 mẫu", lambda i: reasoner.chat(msgs, schema=single, max_tokens=400, seed=i))
    run("thinking ≤2000 token, 1 mẫu",
        lambda i: reasoner.chat(msgs, schema=single, thinking=True, max_tokens=2000, seed=i))
    run("không thinking, n=5 mẫu (1 request)", lambda i: reasoner.chat(msgs, schema=single, max_tokens=400, n=5, seed=i))
    run("thinking ≤2000 token, n=5 mẫu (1 request)",
        lambda i: reasoner.chat(msgs, schema=single, thinking=True, max_tokens=2000, n=5, seed=i), reps=2)

    # 5 request song song (như self-consistency gửi nhiều nhánh cùng lúc)
    t0 = time.time()
    with ThreadPoolExecutor(5) as ex:
        rs = list(ex.map(lambda i: reasoner.chat(msgs, schema=single, thinking=True, max_tokens=2000, seed=10 + i),
                         range(5)))
    print(f"{'thinking ≤2000, 5 request song song':42} {time.time() - t0:6.1f}s tổng  "
          f"đáp án {[c['choices'][0]['parsed']['dap_an'] if c['choices'][0]['parsed'] else None for c in rs]}")
    print(f"\nVRAM cuối: {gpu_used_mb()} MB / 12288 MB")


if __name__ == "__main__":
    main()
