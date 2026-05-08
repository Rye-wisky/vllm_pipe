#!/usr/bin/env bash
set -euo pipefail

export PYTHONUTF8=1
export VLLM_USE_V1=0

MODEL_PATH="${MODEL_PATH:-models/Qwen2.5-0.5B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"

if [ ! -f "$MODEL_PATH/config.json" ]; then
  echo "Local model not found at $MODEL_PATH; downloading from ModelScope..."
  uv run python scripts/download_model_modelscope.py \
    --model-id "$SERVED_MODEL_NAME" \
    --output-dir "$MODEL_PATH"
fi

uv run vllm serve "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --enforce-eager \
  --gpu-memory-utilization 0.85 \
  --max-model-len 2048
