"""Chạy agent trên một file câu hỏi.

    .venv/bin/python run.py --input questions.jsonl --output answers.jsonl

Định dạng đầu vào (tự nhận theo đuôi file):
- .jsonl: mỗi dòng một câu {"id", "question", "options"?}
- .json : danh sách các câu như trên (hoặc {"questions": [...]})
- .txt  : các câu cách nhau bởi một dòng trống, phương án nằm trong đề ("A. ... B. ...")
Mỗi đáp án được ghi ngay khi xong (file jsonl), nên lỡ dừng giữa chừng vẫn giữ được phần đã làm;
chạy lại với --resume để bỏ qua các câu đã có đáp án.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import pipeline, reasoner  # noqa: E402


def load_questions(path: Path) -> list:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif path.suffix == ".json":
        data = json.loads(text)
        items = data["questions"] if isinstance(data, dict) else data
    else:
        items = [b.strip() for b in text.split("\n\n") if b.strip()]
    out = []
    for i, it in enumerate(items, 1):
        it = {"question": it} if isinstance(it, str) else dict(it)
        it.setdefault("id", i)
        out.append(it)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--resume", action="store_true", help="bỏ qua câu đã có trong file output")
    ap.add_argument("--wait-server", type=float, default=600, help="số giây tối đa chờ vLLM sẵn sàng")
    args = ap.parse_args()

    qs = load_questions(Path(args.input))
    out_path = Path(args.output)
    done = set()
    if args.resume and out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    t0 = time.time()
    while not reasoner.server_ready():
        if time.time() - t0 > args.wait_server:
            sys.exit("vLLM không sẵn sàng")
        time.sleep(3)
    pipeline.warmup()

    mode = "a" if args.resume else "w"
    with out_path.open(mode, encoding="utf-8") as f:
        for q in qs:
            if q["id"] in done:
                continue
            r = pipeline.answer(q)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{q['id']}] {','.join(r['answer']) or '-'}  conf {r['confidence']:.2f}  {r['source']}/{r['branch']}  "
                  f"{r['elapsed']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
