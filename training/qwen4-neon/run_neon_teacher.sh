#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

TEACHER_NAME="${TEACHER_NAME:-qwen38neon}"
TEACHER_URL="${TEACHER_URL:-http://127.0.0.1:8890/v1}"
TEACHER_MODEL="${TEACHER_MODEL:-Qwen3.8-Neon-27B}"
TEACHER_KEY_ENV="${TEACHER_KEY_ENV:-}"
ATTEMPTS="${ATTEMPTS:-1}"
TRAIN_INPUT="${TRAIN_INPUT:-/Volumes/WD-SSD/training/data/splits/train-27b-unified.jsonl}"
VALID_INPUT="${VALID_INPUT:-/Volumes/WD-SSD/training/data/splits/valid-27b-unified.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-training/out/qwen4-neon-data}"
MODELSCOPE_DATA_DIR="${MODELSCOPE_DATA_DIR:-training/out/modelscope-data}"

teacher_spec="${TEACHER_NAME}=${TEACHER_URL}|${TEACHER_MODEL}"
if [[ -n "${TEACHER_KEY_ENV}" ]]; then
  teacher_spec+="|${TEACHER_KEY_ENV}"
fi

cmd=(cargo run -p harness-cli -- distill teach
  --teacher "$teacher_spec"
  --attempts "$ATTEMPTS")
if [[ -n "${LIMIT:-}" ]]; then
  cmd+=(--limit "$LIMIT")
fi
cmd+=("$@")
"${cmd[@]}"

for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    exit 0
  fi
done

prepare=(python3 training/qwen4-neon/prepare_data.py
  --train-input "$TRAIN_INPUT"
  --valid-input "$VALID_INPUT"
  --output-dir "$OUTPUT_DIR")
if [[ -f training/out/teacher_sft.jsonl ]]; then
  prepare+=(--teacher-input training/out/teacher_sft.jsonl)
fi
if [[ -f "${MODELSCOPE_DATA_DIR}/train-modelscope.jsonl" ]]; then
  prepare+=(
    --train-input "${MODELSCOPE_DATA_DIR}/train-modelscope.jsonl"
    --valid-input "${MODELSCOPE_DATA_DIR}/valid-modelscope.jsonl"
    --provenance-input "${MODELSCOPE_DATA_DIR}/manifest.json"
  )
fi
"${prepare[@]}"
