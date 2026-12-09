#!/usr/bin/env bash
# Khởi động vLLM phục vụ Qwen3.5-4B (bước 7). Chạy từ bất kỳ đâu.
# Đổi cấu hình qua biến môi trường, ví dụ:
#   QUANT=fp8 GPU_UTIL=0.6 MAX_LEN=16384 serve/start_vllm.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${MODEL:-$ROOT/../Qwen3.5-4B}"
GPU_UTIL="${GPU_UTIL:-0.62}"     # phần VRAM vLLM được dùng; chừa chỗ cho embedding + reranker (~2.6 GB)
MAX_LEN="${MAX_LEN:-16384}"
# bf16 không vừa: trọng số 7,99 GB > 7,4 GB ngân sách → KV cache âm. FP8 (Marlin, weight-only) còn 4,77 GB.
QUANT="${QUANT-fp8_per_tensor}"  # QUANT= (rỗng) để chạy bf16
PORT="${PORT:-8000}"

ARGS=(serve "$MODEL"
  --served-model-name qwen
  --host 127.0.0.1 --port "$PORT"
  --max-model-len "$MAX_LEN"
  --gpu-memory-utilization "$GPU_UTIL"
  --language-model-only          # bỏ bộ mã hoá ảnh: hệ thống chỉ cần văn bản
  --reasoning-parser qwen3       # tách phần thinking ra trường reasoning
  --max-num-seqs 8
  --generation-config vllm       # không lấy tham số sinh mặc định từ model, client tự đặt
  # Cấm khoảng trắng tự do trong JSON: không có cờ này, ~1/5 mẫu kẹt vòng lặp "\n   \n" tới hết max_tokens.
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'
)
[[ -n "$QUANT" ]] && ARGS+=(--quantization "$QUANT")

export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1
# Sampler top-k/top-p của FlashInfer cần biên dịch JIT bằng nvcc lúc chạy → dùng sampler PyTorch thay thế
export VLLM_USE_FLASHINFER_SAMPLER=0
exec "$ROOT/.venv-vllm/bin/vllm" "${ARGS[@]}" "$@"
