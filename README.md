# qwen4-neon

Training pipeline for the **neon** CTF / offensive-security models — frontier-distilled + CTF/offsec/RE SFT, abliteration, quantization, and local GGUF/ANE export.

## Layout

| Dir | What |
|---|---|
| `training/qwen4/` | QLoRA SFT (`train_qwen4_neon.py`), adapter merge (`merge_qwen4_neon.py`), GPTQ-Int4 quantize (`quantize_obliterated_int4.py`), dense-Qwen3 trainer (`train_qwen3_neon.py`), Heretic config |
| `training/distill/` | Dataset compilation — frontier traces, GLM-5.3, cyber/CTF/RE; `fix_overthinking.py` (effort control + drop ramble tail), `compile_frontier_v3.py`, `compile_glm53_cyber.py` |
| `training/qwen4-neon/` | MoE export + data prep |
| `training/colab/` | A100-80GB launch + bootstrap scripts |
| `training/frontier-27b/` | 27B merge / abliterate / train (ROCm + A100) |
| `training/security`, `ui-swe`, `bonsai`, `phone`, `speculative` | Domain data compilers |

## Dataset

Full SFT mix lives on Hugging Face (not in git): **`Lord-H4D3ZS/qwen4-neon-v3.1`** — 80,700 train / 2,178 valid, frontier + CTF/offsec/RE + agentic/tool-use, with `low|medium|high` reasoning-effort control and the overthinking fix applied.

## Hardware note

`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` is a 56B multimodal MoE and **cannot QLoRA on a single 80GB GPU** with current tooling: bitsandbytes won't 4-bit its packed experts (loads ~78GB bf16), AutoRound Int4 dequantizes on a transformers load, and gptqmodel has no `qwen4_moe` port. It needs **multi-GPU** (bf16 QLoRA sharded), or use a dense Qwen3 base (`train_qwen3_neon.py`). Int4 quant of the base: `Lord-H4D3ZS/Qwen4-35B-A3B-OBLITERATED-gptq-int4`.
