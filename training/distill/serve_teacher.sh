#!/usr/bin/env bash
# Serve the Qwen4 teacher (Q6_K) on the A100 for distillation generation. Parallel slots for throughput.
# Teacher = dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF (OBLITERATUS method: 95% compliance AND preserved reasoning
# — better than synthetic0x's Heretic build which dropped GPQA ~9pts). Download the Q6_K (50.6GB) first.
set -euo pipefail
M=${M:-/content/teacher/Qwen4-35B-A3B-OBLITERATED-Q6_K.gguf}
exec /content/llama.cpp/build/bin/llama-server -m "$M" \
  -ngl 99 -fa -c 32768 -np 8 \
  --temp 0.7 --top-p 0.95 \
  --host 127.0.0.1 --port 8000 --jinja
