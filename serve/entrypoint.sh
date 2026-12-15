#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
export DO_NOT_TRACK="${DO_NOT_TRACK:-1}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

MODEL="${AI4I_LLM_PATH:-${MODEL:-$ROOT/../Qwen3.5-4B}}"
PORT="${VLLM_PORT:-8000}"
APP_MODE="${APP_MODE:-ui}"
INFER_BACKEND="${INFER_BACKEND:-auto}"

# Tự nhận diện compute capability của GPU để chọn FP8 (Ampere+) hoặc FP16 + --enforce-eager (T4/Turing)
read -r CC_MAJOR GPU_VRAM_GB < <(python3 - <<'PY'
try:
    import torch
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"{major} {vram:.1f}")
    else:
        print("0 0.0")
except Exception:
    print("0 0.0")
PY
)

VLLM_PID=""
cleanup() {
    if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
        kill "$VLLM_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

start_vllm_server() {
    if [[ ! -d "$MODEL" ]]; then
        echo "[entrypoint] Không tìm thấy trọng số LLM tại $MODEL -> dùng backend $INFER_BACKEND"
        return 1
    fi
    if [[ "$CC_MAJOR" -eq 0 ]]; then
        echo "[entrypoint] Không có CUDA GPU -> chuyển sang INFER_BACKEND=transformers"
        export INFER_BACKEND="transformers"
        return 1
    fi

    local quant="fp8_per_tensor"
    local dtype="auto"
    local max_len="16384"
    local gpu_util="${GPU_UTIL:-0.62}"
    local kv_gb="${KV_CACHE_GB:-}"
    local extra_args=()

    # GPU ≤ 13 GB (RTX 3060 12 GB): FP8 cần 4,9 GiB trọng số + 0,2 GiB activation; embedding + reranker ~3,4 GiB lúc
    # đỉnh, màn hình ~0,5 GiB. KV cố định 1,6 GiB = 42,7k token (đỉnh đo được 59% ở câu nhiều đáp án có kiểm bằng mã);
    # đo ngày 15/12/2026: VRAM đỉnh 11,4/12,3 GB, không OOM.
    if [[ "$CC_MAJOR" -ge 8 ]] && awk "BEGIN{exit !($GPU_VRAM_GB < 13)}"; then
        kv_gb="${kv_gb:-1.6}"
    fi

    if [[ "$CC_MAJOR" -lt 8 ]]; then
        # Turing (T4 16GB): không hỗ trợ FP8 / FlashAttention-2 -> dùng FP16 + --enforce-eager
        quant=""
        dtype="float16"
        max_len="8192"
        gpu_util="0.62"
        extra_args+=(--enforce-eager)
    fi

    local args=(
        serve "$MODEL"
        --served-model-name "${AI4I_VLLM_MODEL:-qwen}"
        --host 127.0.0.1 --port "$PORT"
        --dtype "$dtype"
        --max-model-len "$max_len"
        --gpu-memory-utilization "$gpu_util"
        --language-model-only
        --reasoning-parser qwen3
        --max-num-seqs 8
        --generation-config vllm
        --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'
    )
    [[ -n "$quant" ]] && args+=(--quantization "$quant")
    [[ -n "$kv_gb" ]] && args+=(--kv-cache-memory-bytes "$(awk "BEGIN{printf \"%d\", $kv_gb * 1024^3}")")
    args+=("${extra_args[@]}")

    local vllm_bin
    vllm_bin="$(command -v vllm || echo "$ROOT/.venv-vllm/bin/vllm")"
    if [[ ! -x "$vllm_bin" ]]; then
        echo "[entrypoint] Không tìm thấy binary vllm -> fallback transformers"
        export INFER_BACKEND="transformers"
        return 1
    fi

    echo "[entrypoint] Khởi động vLLM (CC=${CC_MAJOR}, VRAM=${GPU_VRAM_GB}GB, quant=${quant:-none}, max_len=${max_len}, kv=${kv_gb:-auto (gpu_util=$gpu_util)})"
    "$vllm_bin" "${args[@]}" >/tmp/vllm.log 2>&1 &
    VLLM_PID=$!

    for _ in $(seq 1 90); do
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then
            echo "[entrypoint] vLLM thoát sớm -> fallback INFER_BACKEND=transformers"
            tail -n 30 /tmp/vllm.log || true
            export INFER_BACKEND="transformers"
            VLLM_PID=""
            return 1
        fi
        if python3 -c "import httpx; r=httpx.get('http://127.0.0.1:${PORT}/v1/models', timeout=2.0); exit(0 if r.status_code==200 else 1)" 2>/dev/null; then
            echo "[entrypoint] vLLM đã sẵn sàng trên cổng $PORT"
            export INFER_BACKEND="vllm"
            return 0
        fi
        sleep 2
    done

    echo "[entrypoint] Hết thời gian chờ vLLM -> fallback INFER_BACKEND=transformers"
    cleanup
    VLLM_PID=""
    export INFER_BACKEND="transformers"
    return 1
}

if [[ "$INFER_BACKEND" == "auto" || "$INFER_BACKEND" == "vllm" ]]; then
    start_vllm_server || true
fi

if [[ "$#" -gt 0 ]]; then
    exec "$@"
elif [[ "$APP_MODE" == "cli" ]]; then
    exec python3 "$ROOT/run.py" --input "$ROOT/eval/dev_seed.jsonl" --output /tmp/answers.jsonl
else
    # python3 -m: chạy bằng đúng interpreter có đủ gói (venv/Docker), không phải script uvicorn của Python khác trên PATH
    exec python3 -m uvicorn ui_app:app --host 0.0.0.0 --port "${UI_PORT:-8080}"
fi
