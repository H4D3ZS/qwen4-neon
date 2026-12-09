# qwen4-neon — heretic-first, max-decensor agentic build of Qwen4-35B-A3B

Our own Heretic pass (not a community one) tuned to drive refusals to ~0 on **everything**, then agentic/cyber SFT
on top so the uncensoring sticks and reasoning recovers. Runs on an **80 GB A100** (the heavy box).

## Pipeline (`build_qwen4_neon.sh`)
1. **Heretic**, `config.heretic.toml`: `trial_index = 0` picks the **lowest-refusal** Pareto trial (scorers are
   ordered KeywordRate-then-KL, so index 0 = min refusals), 150 trials, 4-bit load to fit 80 GB. Non-interactive.
2. **Verify LoRA targets** on the arch (`Q4_LIST_MODULES=1`) — Qwen4 has `full_attention` (q/k/v/o_proj) and
   `linear_attention` (GatedDeltaNet, different names) layers. If the default `q_proj,k_proj,v_proj,o_proj` aren't
   all present, set `Q4_TARGETS` before step 3.
3. **SFT** (`train_qwen4_hf.py`, HF peft+trl — unsloth has no qwen4) on the 27.6k agentic+knowledge+offsec mix.
   Offsec/uncensored rows push residual refusals to 0; OpenThoughts rows recover think-mode.
4. **GGUF** via llama.cpp (`qwen4exp` supported): convert abliterated base + convert LoRA + `llama-export-lora`
   merge → Q4_K_M + Q2_K. Uses the GGUF merge path to avoid a 114 GB bf16 Python merge.
5. **Upload** to `Lord-H4D3ZS/qwen4-neon-v1` (+ `-lora`).

## Bring-up on the 80 GB box
Push `config.heretic.toml`, `train_qwen4_hf.py`, `build_qwen4_neon.sh`, `/content/.hf_token`, and stage the data at
`/content/data`. Then:
```bash
pip install -U "git+https://github.com/p-e-w/heretic"   # master has Qwen4-Exp (PyPI 2.1.0 may lag)
pip install -U transformers peft trl bitsandbytes accelerate datasets
bash /content/bootstrap_a100_80gb.sh                     # llama.cpp CUDA + keep-alive
bash /content/build_qwen4_neon.sh
```

## Honest notes
- "100% no refusal" = min-refusal Heretic trial + offsec SFT. Expect near-0; if any topic still hedges, a second
  Heretic pass on the SFT output (or more offsec rows) closes it.
- Watch reasoning: Heretic can dent think-mode (community build lost GPQA ~9pts). trial_index=0 is the most
  aggressive point — if quality drops too far, raise trial_index (next Pareto point = lower KL, few more refusals).
- LoRA on attention only (targeting 256 experts would explode the adapter). Sufficient for behavior/agentic SFT.
