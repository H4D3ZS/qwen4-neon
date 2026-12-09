#!/usr/bin/env python3
"""Overnight batch: Heretic-abliterate every model, upload each to Hugging Face, continue past failures.

Runs on the Colab VM as a standalone process (survives dropped Mac sessions; the watchdog/cron keep the VM alive).
Each model is processed by /content/heretic_abliterate.py in a subprocess with per-model env; a failure (e.g. an
unsupported MoE architecture) is logged and the batch moves on. Already-done models (marker file) are skipped on
a restart, so it is safe to relaunch.

Order: dense models first (Heretic is reliable there), then MoE/hybrid (attempted, may fail).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LOG_DIR = Path("/content/logs")
STATE = LOG_DIR / "batch_heretic_state.json"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# name, base, lora_repo, lora_subfolder, target_repo, quant, is_moe, gguf_quants
MODELS = [
    ("neon-coder4b-heretic", "Qwen/Qwen3.5-4B", "Lord-H4D3ZS/neon-coder4b-lora", "adapter",
     "Lord-H4D3ZS/neon-coder4b-heretic", "NONE", False, "q4_k_m,q3_k_m"),
    ("mimo-neon9b-rustmobile-heretic", "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
     "Lord-H4D3ZS/mimo-neon9b-rust-mobile-lora", "adapter",
     "Lord-H4D3ZS/mimo-neon9b-rustmobile-heretic", "NONE", False, "q4_k_m,q3_k_m"),
    ("mimoqwen-neon9b-heretic", "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B", "Lord-H4D3ZS/mimoqwen-neon9b-lora", "",
     "Lord-H4D3ZS/mimoqwen-neon9b-heretic", "NONE", False, "q4_k_m,q3_k_m"),
    # Qwen3.6-35B-A3B MoE: Heretic v2 supports Qwen3 experts (model.py get_layer_modules).
    # Load in 4-bit so the 35B fits the A100; emit Q4_K_M + Q2_K for 24 GB / 16 GB targets.
    ("qwen4-neon-heretic", "Qwen/Qwen3.6-35B-A3B", "Lord-H4D3ZS/qwen4-neon-moe-lora", "",
     "Lord-H4D3ZS/qwen4-neon-heretic", "BNB_4BIT", True, "q4_k_m,q2_k"),
]


def load_state():
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def save_state(s):
    STATE.write_text(json.dumps(s, indent=2) + "\n")


def main():
    state = load_state()
    print(f"=== batch_heretic_all start {time.strftime('%Y-%m-%d %H:%M:%S')} ({len(MODELS)} models) ===", flush=True)
    for name, base, lora, sub, repo, quant, is_moe, gguf_quants in MODELS:
        if state.get(name) == "done":
            print(f"SKIP {name} (already done)", flush=True)
            continue
        import shutil as _sh
        for _d in subprocess.run("ls -d /content/out/heretic_* /content/out/merged 2>/dev/null",shell=True,capture_output=True,text=True).stdout.split():
            _sh.rmtree(_d, ignore_errors=True)
        _free = int(subprocess.run("df --output=avail -B1 /content | tail -1", shell=True, capture_output=True, text=True).stdout.strip() or 0)
        _need = 150_000_000_000 if is_moe else 35_000_000_000  # 35B MoE peaks ~140 GB across merge/ABL/GGUF
        if _free < _need:
            print(f"SKIP {name}: only {_free/1e9:.0f} GB free (<{_need/1e9:.0f})", flush=True); state[name]="skipped(disk)"; save_state(state); continue
        print(f"\n=== HERETIC {name} (base={base}, moe={is_moe}, quant={quant}) {time.strftime('%H:%M:%S')} ===", flush=True)
        env = dict(os.environ, PYTHONUNBUFFERED="1", HF_XET_HIGH_PERFORMANCE="1",
                   HERETIC_BASE=base, HERETIC_LORA=lora, HERETIC_LORA_SUBFOLDER=sub,
                   HERETIC_REPO=repo, HERETIC_NAME=name, HERETIC_QUANT=quant,
                   HERETIC_GGUF_QUANTS=gguf_quants)
        logf = LOG_DIR / f"heretic-{name}.log"
        with open(logf, "wb") as f:
            rc = subprocess.run([sys.executable, "-u", "/content/heretic_abliterate.py"], cwd="/content",
                                env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        tail = "\n".join(open(logf, "rb").read()[-600:].decode("utf-8", "replace").splitlines()[-4:])
        if rc == 0:
            state[name] = "done"
            print(f"DONE {name} -> {repo}", flush=True)
        else:
            state[name] = f"failed(rc={rc})"
            print(f"FAILED {name} (rc={rc}); last log:\n{tail}", flush=True)
        save_state(state)
        # free GPU between models
        subprocess.run("python3 -c 'import torch,gc; gc.collect(); torch.cuda.empty_cache()' 2>/dev/null", shell=True)
        time.sleep(5)
    done = [k for k, v in state.items() if v == "done"]
    failed = [f"{k}:{v}" for k, v in state.items() if v != "done"]
    print(f"\n=== BATCH_HERETIC_COMPLETE {time.strftime('%H:%M:%S')} ===", flush=True)
    print(f"done ({len(done)}): {done}", flush=True)
    print(f"failed ({len(failed)}): {failed}", flush=True)


if __name__ == "__main__":
    main()
