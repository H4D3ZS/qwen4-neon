#!/usr/bin/env bash
# Launch llama-server optimized for 16GB Apple Silicon (Metal) using the
# 1M-token KV-cache shrinkage stack (FlashAttention + KV Quantization + Prefix Reuse).
#
# Usage:
#   ./training/launch_local_kv_server.sh /path/to/model.gguf [ctx_size] [kv_quant]
#
# Examples:
#   ./training/launch_local_kv_server.sh ~/models/Inkling-2-Mini-AD-Q4_K.gguf 65536 q8_0
#   ./training/launch_local_kv_server.sh ~/models/daedalus-qwen9b-stitch-Q4_K_M.gguf 131072 q4_0

set -euo pipefail

MODEL_PATH="${1:?Provide path to a .gguf model}"
CTX_SIZE="${2:-65536}"
KV_QUANT="${3:-q8_0}"
PORT="${PORT:-8080}"

exec llama-server \
  -m "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  -ngl 99 \
  -c "$CTX_SIZE" \
  -fa on \
  -ctk "$KV_QUANT" \
  -ctv "$KV_QUANT" \
  --cache-reuse 256 \
  --parallel 1 \
  --metrics
