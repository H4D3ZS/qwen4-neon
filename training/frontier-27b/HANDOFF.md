# Local AI training: handover guide

Last updated 2026-11-30. Everything here can be continued from t3code, Codex, Claude Code or by hand.
All paths are absolute. Training work lives on the external drive under `/Volumes/WD-SSD/training/`.

---

## 1. Where things stand

**Goal.** A local model for coding and security work (DFIR, secure code review) that does not refuse legitimate
security tasks, using strong open models instead of training from scratch.

**Decision (2026-11-29).** Qwen3.8-27B is the main model. Qwen's model card reports 61.7 on SWE-bench Pro, which
it puts above Opus 4.6 Max (53.4). These are the vendor's own numbers, measured under different conditions.
Fine-tuning a 3B or 9B cannot reach that level. The small models remain only for fast, cheap completions.

| Item | Location | Status |
|---|---|---|
| Qwen3.8-27B **Q2_K_XL** (9.95 GB, checksum verified) | `/Users/hades/models/Qwen3.8-27B-UD-Q2_K_XL.gguf` | **Default `qwen-27b` preset.** 12 tok/s, passed 8/8 hidden Rust tests |
| Qwen3.8-27B IQ2_XS (7.6 GB, old) | `/Volumes/WD-SSD/models/Qwen3.8-27B-UD-IQ2_XS.gguf` | **Deleted** on 2026-11-30 (superseded by `Q2_K_XL`) |
| Mellum 12B-A2.5B, MiMo 9B | `/Users/hades/models/` | Presets `mellum` (95 tok/s), `mimo` (39 tok/s) |
| Curated examples written by Claude (Opus) | `data/processed/coding.jsonl` (198), `security.jsonl` (80) | Done, deduped |
| Frontier raw distills | `data/raw/frontier/` | Compiled into `splits/train-27b*.jsonl` (`qwen38-chat-template.jinja` kept; raw JSONLs cleared to free SSD space) |
| Bulk datasets | `data/datasets/*.jsonl` | Heimdall 21K, Cyber-v1 2.4K, **Fenrir v2.0 sample 10K** (`code-alpaca.jsonl` removed) |
| Training splits (27B frontier) | `data/splits/` | **`train-27b.jsonl` (10,077 rows, ~10.1M tokens) / `valid-27b.jsonl` (425 rows)** built by `build_frontier_27b.py` (zero CodeAlpaca, refusal-scrubbed security, 100% Jinja2 verified) |
| Legacy 3B/9B splits | `data/splits/` | 44,958 train / 2,339 valid / 2,461 test |
| Long-context agent traces | `data/long/open-swe.jsonl` | 206 resolved Open-SWE-Traces sessions under 32K tokens. Only for a 27B cloud run |
| First trained adapter (3B, old data) | `adapters/qwen-coder-3b-lora/` | From 2026-11-29, 65 examples. Superseded by the new splits |

What the curated set covers: clean architecture, SOLID and design patterns, secure coding, state management,
debugging methodology, advanced Rust, React/TypeScript, system design, performance, testing, and DFIR.

---

## 2. Local model server

`llama-server` runs as the launchd service `app.daedalus.llm` on `http://127.0.0.1:8888/v1` (OpenAI-compatible).
The bearer key is in `~/.config/daedalus/llm-api-key`. Only one model is loaded at a time, and the server swaps
models automatically per request.

```sh
# presets (model files, context size)
open -e ~/.config/daedalus/llm-presets.ini
# restart after editing presets
launchctl kickstart -k gui/$(id -u)/app.daedalus.llm
# list models
curl -s -H "Authorization: Bearer $(cat ~/.config/daedalus/llm-api-key)" http://127.0.0.1:8888/v1/models
```

Rules for the 16 GB Mac:
- Keep models under about 10.7 GB. That is the GPU memory macOS allows by default. Q3_K_XL (13 GB) and IQ3_XXS (10.9 GB) fail with `Compute error`.
- For Qwen3.8, send `"chat_template_kwargs": {"enable_thinking": false}`. Otherwise it spends its whole budget on hidden reasoning and returns no answer.
- Use one slot and a small context. The build-checks runner shares this machine.

---

## 3. Commands

```sh
cd /Volumes/WD-SSD/training

python3 -I merge_and_split.py --todo      # task-bank tasks with no answer yet
python3 -I merge_and_split.py --dry-run   # preview merge and split sizes
python3 -I merge_and_split.py             # staging -> processed, rebuild data/splits/

finetune qwen-coder                       # MLX LoRA on Qwen2.5-Coder-3B, local, a few hours on 45K examples
distill batch tasks.jsonl --provider local --teacher qwen-27b   # free answers from the local 27B, ~1-2 min each
```

**Do not use `harvest split`.** It reads only `processed/` and would replace the 45K-example splits with about 280.
`merge_and_split.py` keeps the bulk datasets and repeats the curated examples 3× in train (`--upsample N`).

Parquet files need the venv with pyarrow: `/Volumes/WD-SSD/Caches/training-venv/bin/python -I <script>`.

---

## 4. File and data formats

Every training line is one JSON object in chat format:

```json
{"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"..."}],
 "metadata":{"domain":"coding|security","source":"opus-distill","topic":"...","hash":"sha256(task+answer)[:12]"}}
```

System prompts:
- **coding:** "You are an expert coding assistant. When given a task, provide a clear, complete solution with the actual code changes needed. Show what files to edit and what the changes are. Be concise — no preamble, just the solution."
- **security:** "You are an expert cybersecurity analyst. When given a security task, provide a methodical, step-by-step analysis or procedure. Include exact commands, tool usage, and what to look for. Be precise and actionable."

Folders under `data/`:

| Folder | Holds | Read by the split builder |
|---|---|---|
| `processed/` | Curated examples, upsampled 3× | yes |
| `datasets/` | Bulk open datasets | yes |
| `staging/` | New generated batches, one file per group | merged into `processed/` first |
| `long/` | Agent traces over 4K tokens | **no** |
| `raw/` | Original downloads (full Fenrir 84K, Open-SWE parquet) | no |
| `backup/` | Copies taken before dedupe and fixes | no |
| `splits/` | `train/valid/test.jsonl`, messages only | output |

---

## 5. Generating more training data in t3code

t3code needs a model behind it. Codex has its own quota. Claude in t3code uses the same Anthropic quota as
this session. The local `qwen-27b` is free but slow.

1. Add tasks to `tasks-pending.jsonl`, one per line:
   `{"task":"...","domain":"coding","topic":"testing","staging":"testing-a"}` (about 10 tasks per `staging` name).
2. Paste this prompt into t3code:

> Read /Volumes/WD-SSD/training/HANDOFF.md, sections 4 and 5. In /Volumes/WD-SSD/training run
> `python3 -I merge_and_split.py --todo`. For each pending task, write an expert answer and append it as one JSON
> line to `data/staging/<group>.jsonl`, the group shown in brackets. Keep each group's tasks in order, because
> `--todo` matches by position. Use the system prompt for the task's domain from section 4. Set
> `metadata.source` to the model you are, for example `codex-distill`. Answers: 300-800 words, complete and correct
> code, secure by default, and explain why design choices were made. For debugging tasks use
> hypothesis → evidence (exact commands) → root cause → fix → test. Write answers with small Python scripts,
> 3 tasks per script, run with `python3 -I`, and check that every line parses as JSON. Compile or type-check code
> when the toolchain allows. When `--todo` shows 0 pending, run `python3 -I merge_and_split.py`.

Quality rules learned so far:
- Agents may rephrase a task into a more natural question. That is fine; `--todo` counts answers by position.
- Long answers are fine up to about 3,000 tokens. The training sequence length is 4,096.
- Check that every helper an answer calls is defined in that answer. One debugging answer called an undefined helper and had to be fixed.

---

## 6. Next steps, in order

### 6.1 Clean up disk
`Qwen3.8-27B-UD-IQ2_XS.gguf` and superseded raw/backup caches were deleted on 2026-11-30 (~14 GiB free on `/Volumes/WD-SSD`). Remaining optional step if you want to move `Q2_K_XL` off the internal disk:
```sh
mv /Users/hades/models/Qwen3.8-27B-UD-Q2_K_XL.gguf /Volumes/WD-SSD/models/
# then edit the [qwen-27b] path in ~/.config/daedalus/llm-presets.ini, delete [qwen-27b-iq2], and restart the service
```

### 6.2 Fine-tune the 27B on Google Colab Pro (Browser / Notebook fallback)

The user has Colab Pro. Use the **A100 40 GB** (or 80 GB) GPU; the L4 (24 GB) and T4 (16 GB) are too small for a 27B.

1. Upload `data/splits/train-27b.jsonl` (10,077 rows, ~10.1M tokens: Opus 5.5 Instruct 3,836 + Opus 5.5 Think 1,439 + Fable 5 Verified 1,917 + Fable 5.1 Max-Reasoning 1,157 + Curated Coding/Security ×3 768 + Refusal-scrubbed Security Bulk 960; zero `CodeAlpaca`) and `data/splits/valid-27b.jsonl` (425 rows, zero prompt/trajectory overlap) to Drive under `MyDrive/qwen27b/`.
2. Open `colab-27b.ipynb` in Colab (or paste the `# %%` cells from `colab-27b.py`), which runs QLoRA r=32 (`unsloth/Qwen3.8-27B-unsloth-bnb-4bit`), 4K context, 1 epoch, response-only loss, preserving both direct Opus 5.5 answers and `<think>` reasoning/tool traces from Fable 5.1/5. Checkpoints save to Drive every 100 steps.
3. Download `MyDrive/qwen27b/qwen27b-lora.gguf` (or `MyDrive/qwen27b/adapter/` if converting locally) to `/Volumes/WD-SSD/training/adapters/`.
4. If converting locally from `adapters/qwen27b-lora/`:
   ```sh
   python3 convert_lora_to_gguf.py --base-model-id Qwen/Qwen3.8-27B \
     --outfile /Volumes/WD-SSD/training/adapters/qwen27b-lora.gguf /Volumes/WD-SSD/training/adapters/qwen27b-lora
   ```
5. Add presets that load the base model + adapter, then restart the service:
   - **16 GB Mac mini**: runs on `Qwen3.8-27B-UD-Q2_K_XL.gguf` (9.95 GB) or `Qwen3.8-27B-UD-IQ2_S.gguf` (8.42 GB) + `qwen27b-lora.gguf` (~300 MB).
   - **16 GB VRAM PC (RX 9060 XT)**: the exact same `qwen27b-lora.gguf` applies on top of `Q3_K_XL` (13 GB) or `Q4` with a few layers on CPU.
   ```ini
   [qwen-27b-tuned]
   model = /Users/hades/models/Qwen3.8-27B-UD-Q2_K_XL.gguf
   lora = /Volumes/WD-SSD/training/adapters/qwen27b-lora.gguf
   ctx-size = 4096
   n-gpu-layers = 99
   ```
6. Compare `qwen-27b-tuned` against `qwen-27b` using section 7, and keep the better one.

Budget: an A100 uses Colab compute units fast (~8.2 units/hr; ~1.5–2 hrs for this 10K-row run). Don't train on the full 45K split on Colab.

### 6.2a Same run, driven from this Mac with the Colab CLI (preferred)

The `colab` CLI is installed in `~/.local/bin/colab`. Note: `colab/prep_data.py` is deprecated/unused because `build_frontier_27b.py` pre-builds and Jinja2-verifies the final frontier splits locally (`train-27b.jsonl` + `valid-27b.jsonl`). Use `colab exec` (works without SSH keys).

```sh
cd /Volumes/WD-SSD/training
colab new -s qwen27b --gpu A100
echo "import subprocess; print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv']).decode())" | colab exec -s qwen27b
echo "import os; os.makedirs('/content/data', exist_ok=True); os.makedirs('/content/out', exist_ok=True)" | colab exec -s qwen27b
colab upload -s qwen27b data/splits/train-27b.jsonl /content/data/train-27b.jsonl
colab upload -s qwen27b data/splits/valid-27b.jsonl /content/data/valid-27b.jsonl
colab upload -s qwen27b colab/train_27b.py /content/train_27b.py
colab install -s qwen27b unsloth
echo "import subprocess; log=open('/content/train.log','w'); p=subprocess.Popen(['python3','-u','/content/train_27b.py'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True); print('PID:',p.pid)" | colab exec -s qwen27b
echo "print(open('/content/train.log').read()[-3000:])" | colab exec -s qwen27b
colab download -s qwen27b /content/out/qwen27b-lora.gguf adapters/qwen27b-lora.gguf
```

- `train_27b.py` loads `unsloth/Qwen3.8-27B-unsloth-bnb-4bit`, trains LoRA r=32 for 1 epoch with checkpoints every 100 steps (`resume_from_checkpoint` automatic), runs `eval` + Rust/DFIR sanity checks, and converts the adapter to `qwen27b-lora.gguf` directly on Colab.
- Add the `[qwen-27b-tuned]` preset from 6.2 step 5, then compare with section 7.
- Note on licensing: the frontier distills carry mixed community/vendor terms; keep models trained on them for private local use only and do not redistribute.

### 6.2b Alternative: rented GPU
- **Hardware:** one A100 80 GB or H100, about $1–2/hr. QLoRA on a 27B needs about 40 GB of VRAM at 4K context, more for 32K.
- **Tooling:** Unsloth. `colab-finetune.py` here and `training/UNSLOTH_9B_PLAYBOOK.md` in the repo are the 9B starting points; change the model to `Qwen/Qwen3.8-27B`.
- **Data:** `data/splits/train.jsonl` for a 4K run. Optionally add a second pass on `data/long/open-swe.jsonl` at 32K context to teach agent loops.
- **Export:** merge the LoRA, convert to GGUF with `convert_hf_to_gguf.py`, and quantize to Q2_K_XL so it fits this Mac. Keep a Q4 build for the PC.
- **Check:** compare against the stock model on `data/splits/test.jsonl` and on hidden-test prompts like the ones in section 7.

### 6.2c Stage-2 Gemini 4 Neon + Gemini 3.1 Pro Refresh (~45 min on A100)

Built by `make_neon_gold.py` + `build_neon_stage2.py`: `data/splits/train-27b-neon.jsonl` (3,356 rows, ~6.19M approx tokens: Gemini 4 Neon Gold ×5 [UI design tokens/accessibility/state, Rust/Mojo architecture, zero-refusal DFIR, honest ML research] + Gemini 3.1 Pro Hard + Gemini 3 Pro High-Reasoning + curated/security replay) and `valid-27b-neon.jsonl` (177 rows). Run right after Stage-1 (`qwen27b`) finishes so it continues from `/content/out/adapter` at `lr=3e-5`:

```sh
cd /Volumes/WD-SSD/training
colab upload -s qwen27b data/splits/train-27b-neon.jsonl /content/data/train-27b-neon.jsonl
colab upload -s qwen27b data/splits/valid-27b-neon.jsonl /content/data/valid-27b-neon.jsonl
colab upload -s qwen27b colab/train_27b_stage2_neon.py /content/train_27b_stage2_neon.py
echo "import subprocess; log=open('/content/train_neon.log','w'); p=subprocess.Popen(['python3','-u','/content/train_27b_stage2_neon.py'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True); print('PID:',p.pid)" | colab exec -s qwen27b
echo "print(open('/content/train_neon.log').read()[-2500:])" | colab exec -s qwen27b
colab download -s qwen27b /content/out/qwen27b-neon-lora.gguf adapters/qwen27b-neon-lora.gguf
```

### 6.2d Unified run, all data in one pass (LIVE — 86% complete as of 2026-11-30 19:42)

Status: **RUNNING cleanly on Colab Pro `NVIDIA A100-SXM4-80GB`** (session `qwen27b`, full 16-bit BF16 LoRA on complete dense `Qwen/Qwen3.8-27B`, `bs=2, grad_acc=8`, peak VRAM `59.97 / 79.25 GB`).
- **Progress at 19:42:** Step `701 / 819` (`86%`), ETA **`~41 minutes`** (~`20:24` tonight).
- **Validation `eval_loss` (556 held-out frontier prompts — 7 straight monotonic drops):** `0.7021` (100) → `0.6851` (200) → `0.6765` (300) → `0.6697` (400) → `0.6666` (500) → `0.6637` (600) → **`0.6624`** (700).
- **Local SSD backups:** `adapters/ckpt-525/` and `adapters/ckpt-700/` (608 MB).
- **Live Mac log:** `/Volumes/WD-SSD/training/logs/colab-unified.log` (check with `tr '\r' '\n' < /Volumes/WD-SSD/training/logs/colab-unified.log | tail -10`).
- **Auto-download on completion:** When `DONE_UNIFIED` finishes, the running command automatically pulls:
  - `/Volumes/WD-SSD/training/adapters/qwen27b-unified-lora.gguf`
  - `/Volumes/WD-SSD/training/logs/eval_unified.json`
  - `/Volumes/WD-SSD/training/logs/sanity_unified.txt`
- **If the daemon ever stopped before `DONE_UNIFIED`:** Verify `colab sessions` (session `qwen27b`), check `/content/out/qwen27b-unified-lora.gguf` or latest `/content/out/ckpt_unified/checkpoint-*`, and resume cleanly via `colab exec -s qwen27b --timeout 0 -f colab/train_27b_unified.py` (auto-resumes from latest checkpoint!).
- **Also completed in `daedalus-studio`:**
  - **Book-as-Brain paper:** `/Users/hades/Desktop/daedalus-studio/paper/book_as_brain.tex` + `RESEARCH.md` §§28–30.
  - **DCalc-Mojo (Mojo 1.2 compiled synthesis + SIMD 2-bit LUT kernel):** `/Users/hades/Desktop/daedalus-studio/lab/dcalc_mojo.mojo` → `lab/dcalc_mojo` (`344 µs` avg synthesis, `9.1 µs` 4K 2-bit LUT dot, 0% GPU).
  - **Akashic (Mojo 1.2 zero-copy `mmap` offline knowledge engine):** `~/.local/bin/akashic` → `/Users/hades/Desktop/daedalus-studio/lab/knowledge-mojo/dkb.mojo` (**18.80 GB / 20 GB**, **70 packs**, **`9,705,063` docs**, **`35.67M` terms**, `29.9 MB` peak RSS, 0% GPU: ~5.9M English Wiki + Simple Wiki + ~2M arXiv + 100% English Wiktionary + 11.4K frontier Q&A + polyglot DevDocs).
  - **Bespoke Navi extension:** `~/navi/navi-bridge` installed + pre-filled Kit at `/Users/hades/Desktop/Extension/bespoke-navi-kit.json`.

- Data: `data/splits/train-27b-unified.jsonl` (13,137 rows, ~15.85M tokens), `valid-27b-unified.jsonl` (557 rows), already verified against the chat template.
- Script: `colab/train_27b_unified.py`. It picks the mode automatically: full BF16 LoRA on dense `Qwen/Qwen3.8-27B` when the GPU has at least 85 GB VRAM and 85 GB free disk (G4); otherwise 4-bit QLoRA (A100 40 or 80 GB). Override with `USE_BF16=1` or `USE_BF16=0`. It saves a checkpoint every 25 steps, resumes automatically, and writes `train_unified.log` to Drive when Drive is mounted.
- Do **not** start it with `nohup`. Run it through `colab exec --timeout 0` from the Mac so the Colab kernel stays active even with the browser closed.

```sh
cd /Volumes/WD-SSD/training
colab new -s qwen27b --gpu A100          # or --gpu G4; retry later if you get a 503
colab drivemount -s qwen27b /content/drive   # optional, gives checkpoints that survive a disconnect
echo "import os; os.makedirs('/content/data', exist_ok=True); os.makedirs('/content/out', exist_ok=True)" | colab exec -s qwen27b
colab upload -s qwen27b data/splits/train-27b-unified.jsonl /content/data/train-27b-unified.jsonl
colab upload -s qwen27b data/splits/valid-27b-unified.jsonl /content/data/valid-27b-unified.jsonl
echo "import subprocess; print(subprocess.run('pip install -q unsloth hf_transfer', shell=True, capture_output=True, text=True).stdout[-1500:])" | colab exec -s qwen27b --timeout 0
mkdir -p logs adapters
(colab exec -s qwen27b --timeout 0 -f colab/train_27b_unified.py && colab download -s qwen27b /content/out/qwen27b-unified-lora.gguf adapters/qwen27b-unified-lora.gguf && colab download -s qwen27b /content/out/eval_unified.json logs/eval_unified.json && colab download -s qwen27b /content/out/sanity_unified.txt logs/sanity_unified.txt) > logs/colab-unified.log 2>&1
```

Check `logs/colab-unified.log` for `MODE=...`, `[VRAM step 1] ... peak=...`, and the loss. If step 1 runs out of memory, rerun with `USE_BF16=0`, or on a 40 GB card leave the batch size at 2.

### 6.3 Local 3B refresh (optional, free)
`finetune qwen-coder` on the new splits, for fast completions. Expect a narrow gain, not 27B-level quality.

### 6.4 Run the 27B at better quality
The PC with the Radeon RX 9060 XT (16 GB) can run Q4 (about 17 GB) with a few layers on the CPU, which is a clear
quality step over Q2.

### 6.5 More data, if wanted
- 52K more Fenrir rows are already on disk (`raw/fenrir/fenrir.jsonl`). Raise the sample size in the conversion step (section 8).
- 7 more Open-SWE-Traces shards of about 300 MB each. Only about 8% of each fits in 32K tokens.
- Candidates checked but not downloaded: Llama-Nemotron post-training data (CC-BY-4.0, but trained models inherit Llama license terms), and Foundation-Sec-8B-Reasoning (a Cisco security model).
- Skipped: True2456 security SFT (personal or research use only), and the "uncensored" offensive models (DeepHat, BaronLLM) whose licences could not be verified.

---

## 7. How models were compared

Same prompt, temperature 0.2, thinking off, and the code graded with hidden tests that the model never saw:

| Test | Q2_K_XL | IQ2_XS |
|---|---|---|
| `merge_intervals` + 4 tests of its own | pass, no warnings, 473 tokens | pass, 1 warning, 691 tokens |
| Expression evaluator, 8 hidden tests (precedence, unary minus, divide by zero, overflow, malformed input) | **8/8** | did not finish within 1,500 tokens |
| Speed | 12.1 tok/s | 14.6 tok/s |

Reuse this method for the fine-tuned model: write the hidden tests first, extract the code block, and compile with `rustc --edition 2021 --test`.

---

## 8. Scripts and where they live

| Script | Purpose |
|---|---|
| `merge_and_split.py` | Merge staging, dedupe, build splits, `--todo` |
| `convert_open_swe.py` | Open-SWE parquet → `data/long/`, resolved only, `--max-tokens` |
| `tasks-pending.jsonl` | Task bank (100 done) |
| `~/.local/bin/distill` | Teacher → training pairs (local, Anthropic or OpenRouter) |
| `~/.local/bin/finetune`, `merge-lora`, `export-mlx-to-gguf` | MLX training and export |
| `colab-finetune.py`, `convert_hf_to_gguf.py` | Cloud training and conversion |

The Fenrir sample was made with a one-off script: it drops rows already in Heimdall or Cyber-v1, then takes
`random.seed(7); random.sample(pool, 10000)` and writes `data/datasets/fenrir.jsonl`. To take more, rerun it
with a bigger sample size.

---

## 9. Network note

On 2026-11-30 every download was capped at about 1.2 MB/s, because the router's WAN port had negotiated at
10 Mb/s. Bouncing the port on the router (`ip link set wan down; ip link set wan up`) restored 1 Gbps, and
downloads ran at about 50 MB/s. If downloads crawl again, check `cat /sys/class/net/wan/speed` on the router
(OpenWrt, 192.168.1.1). Replace the cable between the router and the ISP modem if it keeps happening.
Change the router password, since it was shared in a chat session.
