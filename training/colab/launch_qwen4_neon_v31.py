# === Qwen4-Neon v3.1 — direct QLoRA SFT of OBLITERATED on A100 (paste as ONE Colab cell) ===
# No distillation, no Heretic: OBLITERATED is already Qwen4-35B-A3B abliterated. This fine-tunes it
# directly on the overthinking-fixed v3.1 mix (effort-controlled reasoning + NEFTune) and auto-uploads
# a LoRA checkpoint every 25 steps so a Colab preemption loses <25 steps.
import os, sys, shutil, subprocess

os.environ["HF_TOKEN"] = "PASTE_YOUR_HF_TOKEN"   # <-- paste token here (rotate it after the run)
HF = os.environ["HF_TOKEN"]
assert HF.startswith("hf_"), "set your HF token"

# 1) deps (match bootstrap_a100_80gb.sh)
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U",
    "transformers>=5.24", "trl", "peft", "bitsandbytes", "accelerate",
    "datasets", "huggingface_hub", "safetensors"], check=True)

# 2) confirm the card (QLoRA 35B-A3B wants ~40GB+, 80GB ideal)
import torch
p = torch.cuda.get_device_properties(0)
print(f"GPU={p.name} VRAM={p.total_memory/1e9:.0f}GB")

# 3) pull v3.1 data + the patched train script from your private HF dataset
from huggingface_hub import snapshot_download
root = snapshot_download("Lord-H4D3ZS/qwen4-neon-v3.1", repo_type="dataset", token=HF,
    local_dir="/content/neon", allow_patterns=["*.jsonl", "*.json", "scripts/*"])
os.makedirs("/content/data", exist_ok=True)
for f in ("train-neon-agentic.jsonl", "valid-neon-agentic.jsonl", "manifest-qwen4-neon-v3.1.json"):
    shutil.copy(f"{root}/{f}", f"/content/data/{f}")
open("/content/.hf_token", "w").write(HF)

# 4) train OBLITERATED directly — QLoRA + NEFTune, effort-controlled data
env = {**os.environ,
    "N4_BASE": "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
    "N4_DATA_DIR": "/content/data",
    "N4_LORA_REPO": "Lord-H4D3ZS/qwen4-neon-v3.1-lora",   # checkpoints + final adapter land here
    "N4_NEFTUNE": "5", "N4_LR": "1e-5", "N4_SAVE_STEPS": "25", "N4_EVAL_STEPS": "250",
}
subprocess.run([sys.executable, "-u", f"{root}/scripts/train_qwen4_neon.py"], env=env, check=True)

# 5) (run on the 80GB box afterward, needs ~70GB RAM) merge adapter -> standalone fine-tuned OBLITERATED:
#   N4_ADAPTER=Lord-H4D3ZS/qwen4-neon-v3.1-lora \
#   N4_MERGED_REPO=Lord-H4D3ZS/Qwen4-35B-A3B-neon HF_TOKEN=... \
#   python scripts/merge_qwen4_neon.py
