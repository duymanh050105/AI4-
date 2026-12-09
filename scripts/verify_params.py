"""Đếm chính xác số tham số từ header *.safetensors (không tải trọng số vào RAM/VRAM).

Hỗ trợ tách riêng tham số mô hình ngôn ngữ (language_params) và phần thị giác (vision_params)
để chứng minh hệ thống luôn tuân thủ giới hạn <= 7.00B tham số của BTC.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import config  # noqa: E402

VISION_PREFIXES = ("visual.", "vision_tower.", "vision_model.", "multi_modal_projector.")


def read_safetensors_header(path: Path) -> dict:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(header_len)
    return json.loads(raw.decode("utf-8"))


def count_model_params(model_dir: Path) -> dict:
    if not model_dir.exists():
        return {"exists": False, "path": str(model_dir), "files": 0, "language_params": 0, "vision_params": 0, "total_params": 0}

    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        return {"exists": True, "path": str(model_dir), "files": 0, "language_params": 0, "vision_params": 0, "total_params": 0}

    seen_tensors: set[str] = set()
    lang_p = 0
    vis_p = 0
    for fp in files:
        header = read_safetensors_header(fp)
        for name, meta in header.items():
            if name == "__metadata__" or name in seen_tensors:
                continue
            seen_tensors.add(name)
            shape = meta.get("shape") or []
            n = math.prod(int(d) for d in shape) if shape else 0
            if name.startswith(VISION_PREFIXES):
                vis_p += n
            else:
                lang_p += n

    return {
        "exists": True,
        "path": str(model_dir),
        "files": len(files),
        "language_params": lang_p,
        "vision_params": vis_p,
        "total_params": lang_p + vis_p,
    }


def verify_all(
    llm_dir: Path,
    embed_dir: Path,
    rerank_dir: Path,
    limit: int = 7_000_000_000,
) -> dict:
    llm = count_model_params(llm_dir)
    embed = count_model_params(embed_dir)
    rerank = count_model_params(rerank_dir)

    total_lang = llm["language_params"] + embed["total_params"] + rerank["total_params"]
    total_all = llm["total_params"] + embed["total_params"] + rerank["total_params"]

    return {
        "limit": limit,
        "models": {"llm": llm, "embed": embed, "reranker": rerank},
        "total_language_only_params": total_lang,
        "total_all_params": total_all,
        "valid_language_only": total_lang <= limit,
        "valid_all": total_all <= limit,
        "all_present": all(m["exists"] and m["files"] > 0 for m in (llm, embed, rerank)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Kiểm chứng tổng tham số <= 7B từ header safetensors")
    ap.add_argument("--llm-dir", default=str(config.LLM_PATH))
    ap.add_argument("--embed-dir", default=str(config.EMBED_ALT_PATH))
    ap.add_argument("--rerank-dir", default=str(config.RERANK_PATH))
    ap.add_argument("--limit", type=int, default=7_000_000_000)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true", help="Fail nếu thiếu file safetensors ở bất kỳ model nào")
    args = ap.parse_args()

    res = verify_all(Path(args.llm_dir), Path(args.embed_dir), Path(args.rerank_dir), limit=args.limit)

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"Giới hạn BTC: {res['limit']:,} tham số\n")
        for role, m in res["models"].items():
            status = f"{m['files']} file" if (m["exists"] and m["files"] > 0) else "CHƯA CÓ TRỌNG SỐ"
            print(
                f"- {role:10s} | lang={m['language_params']:>13,} | vis={m['vision_params']:>11,} | "
                f"total={m['total_params']:>13,} | {status} ({m['path']})"
            )
        print("-" * 92)
        print(f"Tổng (bỏ visual encoder): {res['total_language_only_params']:>13,} ({res['total_language_only_params']/1e9:.3f} B)")
        print(f"Tổng (tính cả visual):    {res['total_all_params']:>13,} ({res['total_all_params']/1e9:.3f} B)")
        print(f"Trạng thái: {'HỢP LỆ' if res['valid_all'] else 'VƯỢT NGƯỠNG'}")

    ok = res["valid_all"] and (not args.strict or res["all_present"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
