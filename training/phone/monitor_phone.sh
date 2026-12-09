#!/bin/bash
set -u
OUT=${PHONE_OUTPUT_DIR:-/content/out/neon-coder4b}
LOG=${PHONE_LOG:-/content/logs/neon-coder4b.log}
while true; do
  date
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  ls -d "$OUT"/checkpoints/checkpoint-* 2>/dev/null || true
  tail -n 8 "$LOG" 2>/dev/null || true
  if ! pgrep -f '/content/train_qwen35_phone.py' >/dev/null; then
    echo PHONE_TRAINING_EXITED
    break
  fi
  sleep 60
done
