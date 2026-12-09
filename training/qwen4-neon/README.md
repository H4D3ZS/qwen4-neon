# Qwen4-Neon distillation

`qwen4-neon-abliterated` is a project name, not an official Qwen4 release. The training target is a Neon-specialized Qwen3.6-35B-A3B MoE. Frontier-level quality must be established by benchmarks, not assumed from the model name.

## Architecture

- Teachers: clean `Lord-H4D3ZS/qwen-neon` LoRA on Qwen3.8-27B and, while its temporary token is valid, `Qwen-Ambassador/Qwen3.7-Max` through ModelScope's API.
- Main student: `Qwen/Qwen3.6-35B-A3B` downloaded from ModelScope, retaining its 256 routed experts, top-8 routing, and shared expert.
- Main training: BF16 LoRA on hybrid-attention and shared-expert projections. Routers and packed routed-expert weights are frozen because those tensors are not standard LoRA modules. Use an A100 80 GB; 4-bit QLoRA is not the default for this architecture.
- Smaller-active-compute student: `unsloth/Inkling-2-Mini-unsloth-bnb-4bit` through the existing Inkling pipeline. Inkling is smaller in active compute, not in total weight memory.
- Compact dense option: retain the existing MiMo 9B model rather than sparse-upcycling it into a much larger total-parameter MoE.

## 1. Generate verified Neon teacher data

Start the clean local teacher without changing the preset router on port 8888:

```bash
llama-server \
  -m /Users/hades/models/Qwen3.8-27B-UD-Q2_K_XL.gguf \
  --lora /Volumes/WD-SSD/training/adapters/qwen27b-unified-lora.gguf \
  --host 127.0.0.1 --port 8890 -c 8192 -ngl 99 --jinja
```

Run one teacher/build/data-preparation smoke test:

```bash
LIMIT=1 ATTEMPTS=1 training/qwen4-neon/run_neon_teacher.sh
```

Resume across the full curriculum with one attempt per brief, or use `ATTEMPTS=2` for best-of-two selection:

```bash
ATTEMPTS=1 training/qwen4-neon/run_neon_teacher.sh
```

The teacher command appends to `training/out/teacher_sft.jsonl` and skips briefs that already have a gold example. Every candidate is built and scored by the existing Ship Gate and Design Lint. The data builder then preserves the original unified data, adds verified Neon trajectories, deduplicates teacher IDs, and keeps validation prompts disjoint.

To rebuild the dataset without generating more teacher rows:

```bash
python3 training/qwen4-neon/prepare_data.py \
  --train-input /Volumes/WD-SSD/training/data/splits/train-27b-unified.jsonl \
  --valid-input /Volumes/WD-SSD/training/data/splits/valid-27b-unified.jsonl \
  --teacher-input training/out/teacher_sft.jsonl \
  --output-dir training/out/qwen4-neon-data
```

Additional verified teacher files can be supplied by repeating `--teacher-input`.

Add the pinned ModelScope SQL and defensive-security datasets before rebuilding the mixture. The preparation command verifies SHA-256 checksums, executes SQL examples against in-memory SQLite schemas, filters incomplete/duplicate/refusal rows, and records provenance:

```bash
python3 training/qwen4-neon/prepare_modelscope_data.py \
  --token-file /path/to/protected/ms_token
ATTEMPTS=1 training/qwen4-neon/run_neon_teacher.sh
```

The second command rebuilds the combined data after teacher generation and automatically includes `training/out/modelscope-data` when present. Install `modelscope` and `pyarrow` in an isolated Python environment if they are not already available. Tokens are read from files and are never written to the dataset or manifest.

For the ModelScope API teacher, set `TEACHER_NAME=qwen37max`, `TEACHER_URL=https://api-inference.modelscope.ai/v1`, `TEACHER_MODEL=Qwen-Ambassador/Qwen3.7-Max`, and `TEACHER_KEY_ENV=MODELSCOPE_API_TOKEN`; provide that environment variable without writing it into the command or repository.

## 2. Upload after the existing A100 queue is approved to continue

Use only `/content/...` remote paths:

```bash
colab upload -s a100work training/out/qwen4-neon-data/train-neon-distilled.jsonl /content/data/train-neon-distilled.jsonl
colab upload -s a100work training/out/qwen4-neon-data/valid-neon-distilled.jsonl /content/data/valid-neon-distilled.jsonl
colab upload -s a100work training/qwen4-neon/train_qwen4_neon_moe.py /content/train_qwen4_neon_moe.py
colab upload -s a100work training/qwen4-neon/export_qwen4_neon_moe.py /content/export_qwen4_neon_moe.py
```

## 3. Smoke-test and train Qwen4-Neon

One optimizer step through the Colab API, with no merge or upload. `NEON_MODELSCOPE=1` selects the ModelScope base-model download; the remote Python environment must include `modelscope`, and `/content/.ms_token` is optional for public repositories:

```bash
colab exec -s a100work --timeout 0 \
  --env NEON_MODELSCOPE=1 --env NEON_MAX_STEPS=1 \
  -f training/qwen4-neon/train_qwen4_neon_moe.py
```

Full BF16 run, saving the clean adapter and clean merged checkpoint. Keep this as a monitored background task so failures remain visible:

```bash
colab exec -s a100work --timeout 0 \
  --env NEON_MODELSCOPE=1 --env NEON_MERGE=1 \
  -f training/qwen4-neon/train_qwen4_neon_moe.py
```

Set `NEON_UPLOAD=1` only after the smoke test and initial evaluation are acceptable. The adapter repository is `Lord-H4D3ZS/qwen4-neon-moe-lora`. The environment flags are conveniences for `colab exec`; direct Python invocation can still use `--modelscope`, `--max-steps`, `--merge`, and `--upload`.

## 4. Export clean and ablated GGUFs

Run the stages separately so each one can be inspected and resumed:

```bash
colab exec -s a100work --timeout 0 --env NEON_STAGE=baseline \
  -f training/qwen4-neon/export_qwen4_neon_moe.py
colab exec -s a100work --timeout 0 --env NEON_STAGE=abliterate \
  -f training/qwen4-neon/export_qwen4_neon_moe.py
colab exec -s a100work --timeout 0 --env NEON_STAGE=export \
  -f training/qwen4-neon/export_qwen4_neon_moe.py
```

The export uses atomic shard replacement and can resume interrupted abliteration. It handles Qwen3.6's packed 3D `mlp.experts.down_proj` tensors as well as attention and shared-expert outputs. The clean Q4 baseline is retained locally for comparison.

After verifying artifact sizes and disk usage, `NEON_CLEANUP_CLEAN=1` can remove the reproducible clean HF weights. Set `NEON_UPLOAD=1` only after the clean/ablated comparisons pass. The requested target repository is `Lord-H4D3ZS/qwen4-neon-abliterated`. Direct Python invocation accepts the corresponding `--stage`, `--cleanup-clean`, and `--upload` options.

## 5. Train Inkling on the same Neon mixture

The existing Inkling script defaults to the original unified files. Select the new files explicitly:

```bash
colab exec -s a100work --timeout 0 \
  --env NEON_TRAIN_FILE=/content/data/train-neon-distilled.jsonl \
  --env NEON_VALID_FILE=/content/data/valid-neon-distilled.jsonl \
  --env HF_XET_HIGH_PERFORMANCE=1 \
  -f /Volumes/WD-SSD/training/colab/train_inkling2_moe_abliterated.py
```

## Required quality gate

Compare the Qwen3.6 base student, Neon teacher, clean student, and ablated student on the same held-out coding, DFIR, UI, reasoning, and tool-use tasks. Refusal probes and eval loss alone do not establish frontier quality. Do not stop Colab billing until final Hugging Face inventories, artifact sizes, and real GGUF inference have been verified.
