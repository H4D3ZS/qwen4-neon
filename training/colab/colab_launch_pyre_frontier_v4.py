r"""One-cell launcher for Pyre-Qwen4-35B Frontier v4 (CTF + Rust/Polyglot SWE + UI Design + Math).

Runs cleanly on a single A100 40GB, L40S 48GB, or A100 80GB (~30-36 GB VRAM via Unsloth
4-bit QLoRA + UNSLOTH_FROZEN_TABLE=disk). Auto-uploads checkpoints every 25 steps and exports
a ~150 MB GGUF LoRA ready for PyreEngine (`.\pyre.ps1 -Lora pyre-qwen4-v4-lora-f16.gguf`).

Base: Pliny's `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`.
Optional post-merge Heretic pass (in tribute to Philipp Emanuel Weidmann / p-e-w):
  Use `training/qwen4/config.heretic.toml` with `p-e-w/heretic` after merging the LoRA if you
  also want Pareto-optimized removal of residual hedging & sycophancy.
"""
import os, sys, subprocess
from pathlib import Path

os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
if not os.environ["HF_TOKEN"]:
    try:
        from google.colab import userdata
        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN") or ""
    except Exception:
        pass
assert os.environ["HF_TOKEN"].startswith("hf_"), "Set HF_TOKEN in Colab Secrets (key icon) or os.environ['HF_TOKEN']"
os.environ["UNSLOTH_FROZEN_TABLE"] = "disk"

WORK = Path("/content/pyre-v4")
WORK.mkdir(parents=True, exist_ok=True)
Path("/content/.hf_token").write_text(os.environ["HF_TOKEN"])

# 1) Install Unsloth (2026.12.5+) + transformers >= 5.26.0 (required for qwen4_moe)
#    Install unsloth/unsloth_zoo with --no-deps after base deps so pip/uv doesn't backtrack to 2025.x
subprocess.run([
    sys.executable, "-m", "pip", "-q", "install", "-U",
    "transformers>=5.26.0", "trl", "peft", "bitsandbytes", "accelerate",
    "datasets", "huggingface_hub", "hf_transfer", "safetensors", "pyarrow",
    "sentencepiece", "json5", "structlog", "diffusers", "tiktoken", "xgrammar",
], check=True)
subprocess.run([
    sys.executable, "-m", "pip", "-q", "install", "-U", "--no-deps",
    "unsloth>=2026.12.5", "unsloth_zoo>=2026.12.4",
], check=True)

# 2) Stream & compile the 5-pillar open dataset mix (~45k rows at scale=1.0; use 0.5 for ~22k fast run)
#    Upload `compile_pyre_frontier_v4.py` and `train_qwen4_unsloth.py` into /content/scripts/ first
DATA_DIR = WORK / "data"
if not (DATA_DIR / "train-pyre-v4.jsonl").is_file():
    subprocess.run([
        sys.executable, "-u", "/content/scripts/compile_pyre_frontier_v4.py",
        "--output-dir", str(DATA_DIR),
        "--scale", "0.75",
    ], check=True)

# 3) Train Qwen4-35B-A3B via Unsloth QLoRA (~30-36 GB VRAM; auto-uses BS=2 on 80GB A100)
import torch
vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 40.0
bs, grad_acc = ("2", "8") if vram_gb >= 70.0 else ("1", "16")
print(f"Detected GPU VRAM={vram_gb:.1f}GB -> N4_BS={bs}, N4_GRAD_ACC={grad_acc}")

env = {
    **os.environ,
    "UNSLOTH_FROZEN_TABLE": "disk",
    "N4_BASE": "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",  # Pliny's obliterated base (zero-refusal security/CTF workflow)
    "N4_DATA_DIR": str(DATA_DIR),
    "N4_TRAIN": "train-pyre-v4.jsonl",
    "N4_VALID": "valid-pyre-v4.jsonl",
    "N4_LORA_REPO": "Lord-H4D3ZS/qwen4-neon-mythologia5.2-lora",
    "N4_MAX_LEN": "4096",
    "N4_BS": bs,
    "N4_GRAD_ACC": grad_acc,
    "N4_RANK": "32",
    "N4_LR": "1.5e-5",
    "N4_NEFTUNE": "5",
    "N4_SAVE_STEPS": "25",
    "N4_OUT": str(WORK / "out"),
}
subprocess.run([sys.executable, "-u", "/content/scripts/train_qwen4_unsloth.py"], env=env, check=True)

# 4) Export LoRA -> GGUF (~150 MB) for instant local use in PyreEngine
llama_dir = Path("/content/llama.cpp")
if not llama_dir.is_dir():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(llama_dir)], check=True)
gguf_lora = WORK / "out" / "qwen4-neon-mythologia5.2-lora-f16.gguf"
subprocess.run([
    sys.executable, str(llama_dir / "convert_lora_to_gguf.py"),
    "--base-model-id", env["N4_BASE"],
    "--trust-remote-code",
    "--outfile", str(gguf_lora),
    "--outtype", "f16",
    str(WORK / "out" / "adapter"),
], check=True)

from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_file(
    path_or_fileobj=str(gguf_lora),
    path_in_repo="qwen4-neon-mythologia5.2-lora-f16.gguf",
    repo_id=env["N4_LORA_REPO"],
    repo_type="model",
)
print(r"DONE! Run locally in PyreEngine: .\pyre.ps1 -Lora .\models\qwen4-neon-mythologia5.2-lora-f16.gguf")
