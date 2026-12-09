# speculative — consumer-GPU fast serving (≤16 GB, 8 GB target)

Spec-decode + deep-mode, adapted from the RightNow-Mini recipe to run **sub-16 GB on llama.cpp** (ROCm / Metal /
CPU-offload) instead of fp16 vLLM on a 40 GB datacenter card.

## What ports and what doesn't
- **Speculative decoding (4B / 9B):** YES. A small **same-vocab** draft proposes K tokens, the target verifies
  them in one batched forward. `neon-coder4b` (`qwen3_5`) drafts with `Qwen/Qwen3.5-0.8B` (same tokenizer).
  Both quantized, both on an 8 GB GPU.
- **Inkling-26B drafting:** NO, not on consumer. RightNow's drafter (`incoai/Inkling-2-Mini-DFlash2`) is a custom
  **block-diffusion** head that only runs in their sglang/vLLM stack (fp16, 40 GB). No llama.cpp-compatible
  same-vocab AR draft exists for Inkling's 201024-token vocab. Inkling gets **deep-mode only** on consumer.
- **Deep-mode (any model):** YES. `deep_mode.py` — sample N at temp 0.8, keep the answer the most samples agree
  on (plain agreement beat LLM-voting and tool-review in their ablations). Model-agnostic; works over any
  `llama-server` endpoint.

## Serve
- 8 GB GPU, 4B + draft:  `MODEL=... DRAFT=... bash serve_8gb.sh`
- Accuracy boost on a task:
  `python deep_mode.py --server http://localhost:8000 --n 8 --temp 0.8 --mode patch --prompt-file task.txt`

## Benchmark
`build_bench_spec.py` (run on a CUDA/ROCm box) builds the draft GGUF and reports plain vs. spec tok/s and the
draft acceptance rate, at full-GPU and at an 8 GB-class `-ngl` cap. Results committed to `bench_result.json`.

> Honest note: spec-decode speeds up **decode**; it never changes model quality. The quality/knowledge upgrade is
> a separate retrain (see `training/distill/`). Numbers here are llama.cpp on our weights, not RightNow's fp16.

## 8 GB agentic-coding config (near-lossless + usable context)
On 8 GB, **KV cache — not weights — is the limit**. The config that makes a small neon model a real agentic coder:
- **Q4_K_M weights** (~99% of fp16; MiMo-9B ≈5.7 GB) — leaves room for KV.
- **`--cache-type-k q8_0 --cache-type-v q8_0`** — ≈lossless KV at ~half the memory → **~2× context** (cramped 8k → usable 16–24k). The single biggest lever for agentic file/tool work on 8 GB.
- **`-fa`** (flash attention) — less KV memory, faster, no quality cost.
- **`--jinja`** — tool calling for the agent loop; **`-n -1`** so output isn't capped mid-reasoning.
- **Akashic RAG in front** — don't stuff the whole repo into the small window; retrieve the relevant files. This is how you do repo-scale coding on 8 GB without quality loss.
- **Vulkan build** (`-DGGML_VULKAN=ON`) on the RX 9060 XT (ROCm on consumer RDNA is flaky).
- Capability itself comes from **distilling the 35B-neon into the 9B/4B** (`training/distill/`); this config then loses ~nothing on top.

Honest ceiling: a 9B ≠ the 35B — but Q4_K_M + q8 KV is near-lossless *for that 9B*, and distill + RAG + deep-mode make it punch well above its size. `serve_8gb.sh` encodes all of the above.
