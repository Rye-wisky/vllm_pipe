#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate
export PYTHONUTF8=1

vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096
