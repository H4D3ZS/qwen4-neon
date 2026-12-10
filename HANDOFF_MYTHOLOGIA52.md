# Live Session Handoff — `qwen4-neon-mythologia5.2` & `mimoqwen-neon9b-mythologia5.2`

**Machine:** `DESKTOP-5QSQQLC` (Windows 10, AMD RX 9060 XT 16 GB, Ryzen 9 3900)  
**Colab CLI:** Installed at `C:\Users\HADES\.local\bin\colab.exe` (`google-colab-cli 0.8.1`), already OAuth-authenticated to Colab Pro (`~147 CU`, `9.59 CU/hr`).  
**HF Auth:** Already saved locally (`~/.cache/huggingface/token`) and on the VM (`/content/.hf_token`) as `Lord-H4D3ZS`. *(Remind user to rotate HF token after training finishes.)*

> **Local PC safety rule:** Do **NOT** kill local `llama-server.exe` (PyreEngine on `127.0.0.1:8080`) unless the user asks.

---

## 1. Active Colab Pro A100 Session (`pyre-v4`)

- **Session name:** `pyre-v4` (`NVIDIA A100-SXM4-40GB`, `83 GiB` RAM, `236 GB` disk, `126 GB` free)
- **Measured live telemetry:** Step 1 compile done (`12m05s`, `285 MB` Inductor cache, zero recompiles after Step 1). Post-compile speed: **`~80 sec/step`** (`97%` GPU bursts), peak VRAM **`32.9 / 40.9 GiB`** (`8.0 GiB` headroom, zero OOM).
- **CU budget math (`139.04 CU` left ≈ `14.5 hrs` at `9.59 CU/hr`):** Full `869` steps = `~19.3 hrs` (`~185 CU`). Checkpoints auto-upload every **25 steps** (~33 min) to `Lord-H4D3ZS/qwen4-neon-mythologia5.2-lora`. If user doesn't add CU, reserve **`~30 CU` (`~3.1 hrs`)** around step `~450–475` so we can export `qwen4-neon-mythologia5.2-lora-f16.gguf` AND run `mimoqwen-neon9b-mythologia5.2` (`~1.5–2 hrs ≈ 15–20 CU`) before running `colab stop -s pyre-v4`.
- **Active runner:** `/content/scripts/run_train.py` (`PID 8774`) → `/content/scripts/train_qwen4_unsloth.py` (`PID 8775`)
- **Log file on VM:** `/content/pyre-v4/train.log`
- **Base model:** `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` (Pliny's obliterated Qwen4-35B-A3B, 104 GB already cached on VM disk)
- **Key settings:** `UNSLOTH_FROZEN_TABLE=disk` (`POSTLOAD cuda_alloc=21.0GB`!), `r=16` across all 256 MoE experts + attention (`941.9M` trainable params), `BS=1`, `GRAD_ACC=16`, `MAX_LEN=4096`, `LR=1.5e-5`, `warmup_steps=25`, `NEFTUNE=5`, native `Qwen4ChatEncoder` (`failed=0`)
- **Compiled 5-pillar dataset on VM:** `/content/pyre-v4/data/train-pyre-v4.jsonl` (`13,889` tokenized train rows / `869` steps) & `valid-pyre-v4.jsonl` (`284` rows)
  - CTF / Security (`kimi-cyber`, `ctf-solver`, `Nanhang/ctf`, `vuln_dpo`)
  - Native Qwen4-Max + SWE-smith (`Qwen4Max-Hy4Flash`, `qwen4-max-250x`, `Qwen4-Max-Agentic`, `SWE-smith`)
  - Rust / Tauri + Polyglot SWE (`Magicoder-Rust`, `tauri2-svelte5-rust`, `opc-sft-stage2`)
  - UI/UX Design (`UIGEN-T2`, `Next.js`, `shadcn-codex`, `Flutter`, `landing`, `WCAG 2.2`)
  - Crypto / Math (`Nemotron-SFT-Math-v4`)
- **Outputs (auto-uploaded every 25 steps + final GGUF LoRA):**
  - HF Repo: **`Lord-H4D3ZS/qwen4-neon-mythologia5.2-lora`**
  - Final GGUF LoRA: **`qwen4-neon-mythologia5.2-lora-f16.gguf`**
  - Completion marker in `/content/pyre-v4/train.log`: `ALL_DONE_EXIT_0`

### Quick Monitoring Commands (PowerShell)
```powershell
# Check GPU util, VRAM, active PIDs, and latest training log lines:
colab ssh -s pyre-v4 -- "pgrep -af run_train; pgrep -af train_qwen4; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader; tail -n 50 /content/pyre-v4/train.log | tr '\r' '\n' | tail -n 25"

# Check remaining Colab Pro compute units:
colab usage
```

---

## 2. Queued Back-to-Back Run #2 (`mimoqwen-neon9b-mythologia5.2`)

Already written, syntax-checked, and uploaded to `/content/scripts/train_mimo9b_mythologia.py` (local copy: `c:\Users\HADES\Desktop\ai\qwen4-neon\training\qwen4\train_mimo9b_mythologia.py`).

- **Base:** `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` (9.4B dense)
- **Continues from:** `Lord-H4D3ZS/mimoqwen-neon9b-lora` (`r=64`, `is_trainable=True`, `LR=1e-5`, `BS=2`, `GRAD_ACC=8`)
- **Dataset:** Reuses `/content/pyre-v4/data/train-pyre-v4.jsonl` & `valid-pyre-v4.jsonl`
- **Outputs:** `Lord-H4D3ZS/mimoqwen-neon9b-mythologia5.2-lora` + `mimoqwen-neon9b-mythologia5.2-lora-f16.gguf`
- **Completion marker in `/content/pyre-v4/mimo9b.log`:** `MIMO9B_ALL_DONE_EXIT_0`

### How to launch Run #2 once Run #1 prints `ALL_DONE_EXIT_0` (do NOT run simultaneously on 40 GB VRAM!)
```powershell
colab ssh -s pyre-v4 -- "python3 -c 'import subprocess,sys; f=open(\"/content/pyre-v4/mimo9b.log\",\"wb\"); p=subprocess.Popen([sys.executable,\"-u\",\"/content/scripts/train_mimo9b_mythologia.py\"],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True); print(\"MIMO9B_PID=\",p.pid)'"
```
*(Or inspect `/content/pyre-v4/mimo9b.log` if already auto-chained!)*

### CRITICAL: Stop the VM once BOTH runs finish (saves compute units!)
```powershell
colab stop -s pyre-v4
```

---

## 3. Environment Quirks Already Solved (Do Not Regress)

1. **Exact working VM versions:** `unsloth==2026.12.5`, `unsloth_zoo==2026.12.4`, `transformers==5.27.0`, `torch==2.15.0+cu132`, `bnb==0.50.2`, `datasets==5.2.0`, `xgrammar==0.2.9`.
   - Never run `uv pip install unsloth transformers>=5.26.0` together without `--no-deps` on `unsloth`/`unsloth_zoo`, or `uv` backtracks `unsloth` to `2025.9.5` and downgrades `datasets` to `3.6.0`.
2. **`transformers 5.27.0`:** Removed `warmup_ratio` — use `warmup_steps=25`.
3. **`convert_lora_to_gguf.py`:** Use `--base-model-id <HF_REPO> --trust-remote-code` (NOT `--base`).
4. **PowerShell quoting:** Avoid nested single/double quotes inside `colab ssh --`; upload a `.py` file via `colab upload` and run `colab ssh -s pyre-v4 -- python3 /content/scripts/...`.
5. **Local PyreEngine repo (`c:\Users\HADES\Desktop\ai`):** Already pushed to `https://github.com/H4D3ZS/PyreEngine` (`main`, commit `c4c08dd`). Once GGUF LoRAs finish, download and run locally with:
   ```powershell
   .\pyre.ps1 -Lora .\models\qwen4-neon-mythologia5.2-lora-f16.gguf
   ```
