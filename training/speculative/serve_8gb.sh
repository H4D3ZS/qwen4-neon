#!/usr/bin/env bash
# 8 GB consumer GPU — agentic-coding config for the small neon model (distilled MiMo-9B or 4B).
# Goal: near-lossless quality + the longest context that fits 8 GB + tool calling.
#
# The trick: KV cache (not weights) is what overflows 8 GB. Quantizing the KV cache to q8_0 (≈lossless)
# roughly DOUBLES the context you can hold, and flash-attention trims it further. That turns a cramped
# 4-8k window into a usable 16-24k for agentic file/tool work.
set -euo pipefail

# Q4_K_M ≈99% of fp16 quality and leaves room for KV. MiMo-9B ≈5.7GB; a 4B ≈2.7GB (more KV room).
MODEL=${MODEL:-mimoqwen-neon9b-abliterated-Q4_K_M.gguf}
# Optional speculative draft (use with a same-vocab small model, e.g. the 4B + a 0.8B draft).
DRAFT=${DRAFT:-}
CTX=${CTX:-24576}            # q8 KV + fa makes this fit 8GB; drop to 16384 if tight, raise for a 4B
NPREDICT=${NPREDICT:--1}     # don't cap output mid-reasoning (bounded by ctx); agentic needs room

ARGS=(-m "$MODEL" -ngl 99 -fa
      --cache-type-k q8_0 --cache-type-v q8_0   # ~lossless KV, ~half the memory => ~2x context
      -c "$CTX" -n "$NPREDICT"
      --temp 0.6 --top-p 0.95
      --jinja                                    # tool calling for agentic loops
      --host 0.0.0.0 --port 8000)

if [ -n "$DRAFT" ]; then
  ARGS+=(-md "$DRAFT" -ngld 99 --draft-max 16 --draft-min 1 --draft-p-min 0.6)
fi

# RDNA4 / RX 9060 XT: build llama.cpp with -DGGML_VULKAN=ON (ROCm on consumer is flaky; Vulkan just works).
exec llama-server "${ARGS[@]}"
# Repo-scale coding on 8GB: don't stuff the whole repo into context — put Akashic RAG in front
# (retrieve only the relevant files) so the limited window carries signal, not bulk.
