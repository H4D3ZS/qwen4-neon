# H4D3ZS / Lord-H4D3ZS — Active A100 Pipeline & Anti-Sabotage Handoff

Generated: 2026-12-01 01:08 (+08)  
Active Colab Session: `a100work` (`gpu-a100-hm-ass1c0-3a8ttm867ecwy`, NVIDIA A100-SXM4-80GB `85.1 GB` VRAM, `167.1 GB` RAM, `~253 GB` disk)

---

## CRITICAL DO-NOT-SABOTAGE RULES (FOR ANY AGENT IN `t3code` / CLAUDE / CODEX)

1. **DO NOT run `colab stop -s a100work` or `colab restart-kernel -s a100work` while `task-1646` (`train_mimo9b_abliterated.py`) is running!**
   Check the Mac log first:
   ```sh
   tail -n 40 /Users/hades/.gemini/antigravity/brain/b7d861ba-0070-41b6-8e35-4c220ba8f184/.system_generated/tasks/task-1646.log
   ```
   Wait until it prints `DONE_MIMO9B_ABLITERATED` (currently at step `651/822`, ~18 min remaining + ~5 min Pliny abliterate/GGUF/upload).
2. **DO NOT run `git add` / upload `.mojo` source files to Hugging Face** (`lab/knowledge-mojo/dkb.mojo`, `lab/dcalc_mojo.mojo` stay local/GitHub-private moat — only compiled binaries `akashic-macos-arm64`, `dcalc-macos-arm64`, and `akashic_proxy.py` go to HF).
3. **DO NOT include ANY AI attribution (`Claude`, `Anthropic`, `Gemini`, `Codex`, `Co-Authored-By:`) in Git commits** (`.githooks/commit-msg` rejects them). Only `H4D3ZS` / `Lord-H4D3ZS` or repo owner's git identity.
4. **DO NOT downgrade `transformers` (`5.17.0`) or install `llama.cpp/requirements/*.txt` before `Mellum2.1` runs.** Only upgrade `transformers>=5.24.0` right before `Inkling-2-Mini`!
5. **Never upload to `/root/...` with `colab upload`** — Colab API returns HTTP 500 outside `/content/...`.
6. **Always stop billing when all runs finish:** `colab stop -s a100work` + kill `caffeinate` (`pkill -f "caffeinate -ims -t 90000"`).

---

## 1. What Is Already Done & Live on Hugging Face

| Repo | Status | Contents Verified |
|---|---|---|
| [`Lord-H4D3ZS/qwen-neon`](https://huggingface.co/Lord-H4D3ZS/qwen-neon) | **DONE** | `qwen27b-unified-lora.gguf` (`0.319 GB`), `adapter_model.safetensors` (`0.638 GB`), `eval_unified.json` (`eval_loss: 0.6621`), `akashic/akashic-macos-arm64`, `akashic/dcalc-macos-arm64` |
| [`Lord-H4D3ZS/qwen-neon-abliterated`](https://huggingface.co/Lord-H4D3ZS/qwen-neon-abliterated) | **DONE** | Dense BF16 `Qwen/Qwen3.8-27B` + verified `merge_and_unload()` (`d0=0.000610, dmid=0.001312`) + abliterated (`COHERENCE_CODE_NLL=0.5767`, `0` probe refusals): **`qwen-neon-abliterated-Q4_K_M.gguf` (`16.742 GB`)**, **`qwen-neon-abliterated-Q2_K.gguf` (`11.066 GB`)**, `abliteration_report.json`, `akashic/akashic-macos-arm64`, `akashic/dcalc-macos-arm64`, `akashic/akashic_proxy.py` |
| [`Lord-H4D3ZS/mimoqwen-neon9b`](https://huggingface.co/Lord-H4D3ZS/mimoqwen-neon9b) | **TRAINING NOW** | Shell has `akashic/` binaries. `task-1646` at **step `651/822`** (`val_loss: 0.8348 -> 0.8117 -> 0.8010`) in **full `bfloat16` (`r=64`, `MAX_LEN=4096`, `bs=4x4`)** + 30 H4D3ZS signature rows + Pliny/OBLITERATUS norm-preserving biprojected abliteration (`pliny_abliterate.py`). Will push `-Q4_K_M.gguf`, `-Q8_0.gguf`, `abliteration_report.json`, `eval_mimo9b.json`, `README.md`, `akashic_proxy.py` + LoRA to `Lord-H4D3ZS/mimoqwen-neon9b-lora`. |
| [`Lord-H4D3ZS/mellum21-neon-moe`](https://huggingface.co/Lord-H4D3ZS/mellum21-neon-moe) | **SCRIPT READY** | `/Volumes/WD-SSD/training/colab/train_mellum_moe_abliterated.py` (`JetBrains/Mellum2.1-12B-A2.5B-Thinking`, 64 experts / 8 active, `24.3 GB` BF16, runs `93–95 tok/s` on Mac). |
| [`Lord-H4D3ZS/inkling2-mini-neon-moe`](https://huggingface.co/Lord-H4D3ZS/inkling2-mini-neon-moe) | **SCRIPT READY** | `/Volumes/WD-SSD/training/colab/train_inkling2_moe_abliterated.py` (`unsloth/Inkling-2-Mini-unsloth-bnb-4bit`, `26.4B / 5.4B` active Looped MoE, 128 experts / 8 active). |

---

## 2. Local Engines & Daemons Running on This Mac

- **Mojo `Akashic` Archive (`/Users/hades/Desktop/daedalus-studio/lab/knowledge-mojo/dkb.mojo` -> `~/.local/bin/akashic`):**
  `9,705,063` docs, `35,665,863` terms across `70` packs (`18.80 GB`), `2.56–3.48 ms` zero-copy POSIX `mmap`, `29.9 MB` RSS, `0% GPU`.
- **Mojo `dcalc` (`/Users/hades/Desktop/daedalus-studio/lab/dcalc_mojo.mojo` -> `lab/dcalc_mojo`):**
  `344 µs` avg 3-hop synthesis, `9.1 µs` 4096-weight 2-bit LUT dot, `0% GPU`.
- **Akashic OpenAI Proxy (`task-1419`, running on `http://127.0.0.1:8891/v1`):**
  `/Users/hades/Desktop/daedalus-studio/lab/knowledge-mojo/akashic_proxy.py --port 8891 --upstream http://127.0.0.1:8890 --top-k 4`
  (Note: `llama-server` on `:8890` is stopped right now; launch `llama-server -m <gguf> --host 127.0.0.1 --port 8890 -c 8192 -ngl 99 --jinja` when you want `:8891` live, OR use the existing `app.daedalus.llm` preset router on `:8888` with `~/.config/daedalus/llm-api-key`.)
- **Mac Keep-Awake (`task-1463`):** `caffeinate -ims -t 90000` is running.

---

## 3. Exact Files Prepared on Disk (`/Volumes/WD-SSD/training/colab/`)

- `pliny_abliterate.py` — Shared **Pliny / `elder-plinius/OBLITERATUS`** module (already uploaded to `/content/pliny_abliterate.py` on Colab):
  - Pulls `BUILTIN_HARMFUL` / `BUILTIN_HARMLESS` (up to 48 pairs) + 20 DFIR/cybersec pairs
  - Top-2 SVD refusal subspace + `remove_harmless_principal_components(pc_count=2)`
  - Frobenius norm-preserving projection (`MAX_NORM_RATIO = 1.10`)
- `merge_and_abliterate_27b.py` — Completed 27B merge + abliterate script (already run & pushed).
- `train_mimo9b_abliterated.py` — Currently running on `a100work` (`task-1646`).
- `train_mellum_moe_abliterated.py` — Next in queue (`JetBrains/Mellum2.1-12B-A2.5B-Thinking`).
- `train_inkling2_moe_abliterated.py` — After Mellum2.1 (`unsloth/Inkling-2-Mini-unsloth-bnb-4bit`).

Datasets already uploaded on Colab VM (`/content/data/`):
- `/content/data/train-27b-unified.jsonl` (`13,185` rows, includes 30 H4D3ZS signature rows)
- `/content/data/valid-27b-unified.jsonl` (`557` rows)
- `/content/.hf_token` (HF write token)
- `/content/out/akashic-macos-arm64`, `/content/out/dcalc-macos-arm64`, `/content/out/akashic_proxy.py`

---

## 4. Exact Next Commands for `t3code` (After `task-1646` Prints `DONE_MIMO9B_ABLITERATED`)

### Step A: Verify `task-1646` Finished & Reset Kernel
```sh
tail -n 25 /Users/hades/.gemini/antigravity/brain/b7d861ba-0070-41b6-8e35-4c220ba8f184/.system_generated/tasks/task-1646.log
# Only AFTER seeing DONE_MIMO9B_ABLITERATED:
colab restart-kernel -s a100work
```

### Step B: Run Mellum 2.1 MoE (`12B-A2.5B`, `93-95 tok/s` local)
```sh
colab exec -s a100work --timeout 0 --env HF_XET_HIGH_PERFORMANCE=1 -f /Volumes/WD-SSD/training/colab/train_mellum_moe_abliterated.py
```
*(If `MellumForCausalLM` hits an `import` issue on `transformers 5.17.0`, run `pip install -q --upgrade transformers` first and retry — that same upgrade also unlocks Inkling 2 Mini!)*

### Step C: Upgrade `transformers>=5.24.0` & Run Inkling 2 Mini Looped MoE (`26.4B / 5.4B` active)
```sh
colab restart-kernel -s a100work
colab exec -s a100work --timeout 0 -c "import subprocess,sys; subprocess.check_call([sys.executable,'-m','pip','install','-q','--upgrade','transformers','unsloth'])"
# (Or put those 2 lines into /tmp/up.py and run: colab exec -s a100work -f /tmp/up.py)
colab exec -s a100work --timeout 0 --env HF_XET_HIGH_PERFORMANCE=1 -f /Volumes/WD-SSD/training/colab/train_inkling2_moe_abliterated.py
```

### Step D: Verify Repos & Stop Colab Billing
```sh
colab stop -s a100work
```

---

## 5. Building Akashic (`dkb.mojo`) & `dcalc_mojo` for Linux & Windows

- **Linux (`x86_64` / `arm64`, zero source edits needed):**
  `dkb.mojo` uses `fopen`, `fileno`, `lseek(fd, 0, 2)`, and POSIX `mmap(..., PROT_READ=1, MAP_PRIVATE=2, ...)` + `munmap`, which match Linux ABI identically. On your Linux/Ubuntu box with Mojo 1.2 installed:
  ```sh
  mojo build /path/to/daedalus-studio/lab/knowledge-mojo/dkb.mojo -o akashic-linux-x86_64
  mojo build /path/to/daedalus-studio/lab/dcalc_mojo.mojo -o dcalc-linux-x86_64
  ```
- **Windows:**
  - **Fastest (zero code edits):** Build & run the Linux binary inside **WSL2 (Ubuntu)**, where POSIX `mmap` works natively over your `.dkb` packs.
  - **Native Win32 `.exe`:** Mojo on Windows does not expose POSIX `mmap`/`munmap`; replace `MappedFile` in `lab/knowledge-mojo/dkb.mojo` (lines 58–100) with Win32 `CreateFileMappingA` / `MapViewOfFile` / `UnmapViewOfFile` (`kernel32`) or a `fread` buffer fallback. `dcalc_mojo.mojo` has no `mmap` dependency.

