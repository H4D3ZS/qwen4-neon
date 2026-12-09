#!/usr/bin/env python3
"""Merge the trained Qwen4-Neon LoRA adapter INTO OBLITERATED -> one standalone checkpoint.

This produces "the obliterated itself, fine-tuned": a full-weight Qwen4-35B-A3B model with the
SFT folded in, no separate adapter at serve time. QLoRA + merge is the only path that fits 35B on
one card; the merge itself loads the base in bf16 (needs ~70GB RAM, so run on the 80GB box or a
high-RAM host, not a 40GB A100 GPU alone).

Env:
  N4_BASE        [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED]
  N4_ADAPTER     local adapter dir OR hf repo path (default: Lord-H4D3ZS/qwen4-neon-v1-lora/adapter)
  N4_MERGED_OUT  [/content/out/qwen4-neon-obliterated-merged]
  N4_MERGED_REPO push merged model here if set (e.g. Lord-H4D3ZS/Qwen4-35B-A3B-neon)
  HF_TOKEN
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = os.environ.get("N4_BASE", "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED")
ADAPTER = os.environ.get("N4_ADAPTER", "Lord-H4D3ZS/qwen4-neon-v1-lora")
ADAPTER_SUBDIR = os.environ.get("N4_ADAPTER_SUBDIR", "adapter")
OUT = Path(os.environ.get("N4_MERGED_OUT", "/content/out/qwen4-neon-obliterated-merged"))
REPO = os.environ.get("N4_MERGED_REPO")
HF_TOK = os.environ.get("HF_TOKEN")


def resolve_adapter() -> str:
    p = Path(ADAPTER)
    if (p / "adapter_config.json").is_file():
        return str(p)
    if (p / ADAPTER_SUBDIR / "adapter_config.json").is_file():
        return str(p / ADAPTER_SUBDIR)
    # treat as HF repo
    root = snapshot_download(ADAPTER, allow_patterns=[f"{ADAPTER_SUBDIR}/*"], token=HF_TOK)
    cand = Path(root) / ADAPTER_SUBDIR
    if (cand / "adapter_config.json").is_file():
        return str(cand)
    raise FileNotFoundError(f"no adapter_config.json under {ADAPTER!r}")


def main():
    adapter = resolve_adapter()
    print(f"BASE={BASE}\nADAPTER={adapter}\nOUT={OUT}", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    # bf16 on CPU to avoid the 4-bit dequant mismatch; merge is memory-bound, not compute-bound.
    kw = dict(torch_dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(BASE, **kw)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(BASE, **kw)
    model = PeftModel.from_pretrained(model, adapter)
    print("merging adapter into base weights...", flush=True)
    model = model.merge_and_unload()

    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(OUT)
    print(f"MERGED_SAVED {OUT}", flush=True)

    if REPO and HF_TOK:
        api = HfApi(token=HF_TOK)
        api.create_repo(REPO, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(OUT), repo_id=REPO, repo_type="model")
        print(f"MERGED_PUSHED {REPO}", flush=True)
    print("DONE_MERGE_QWEN4_NEON", flush=True)


if __name__ == "__main__":
    main()
