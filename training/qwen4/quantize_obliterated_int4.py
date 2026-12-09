#!/usr/bin/env python3
"""Quantize OBLITERATED (56B multimodal MoE) to true Int4 with AutoRound, calibrated on v3.1 data.

bitsandbytes can't 4-bit this arch's packed MoE experts, so the bf16 load fills an 80GB card. AutoRound
(and GPTQ) DO quantize the experts -> ~28GB Int4, which then QLoRA-fits an 80GB GPU with room to spare.
AutoRound loads the model in bf16 on CPU (needs ~112GB RAM; the 80GB Colab box has 167GB) and quantizes
block-by-block on the GPU, so it never needs the whole model on the GPU at once.

Env: N4_BASE, GPTQ_OUT [/content/obliterated-int4], GPTQ_REPO, HF_TOKEN,
     QR_BITS [4] QR_GROUP [128] QR_NSAMPLES [512] QR_SEQLEN [2048]
"""
from __future__ import annotations

import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = os.environ.get("N4_BASE", "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED")
OUT = os.environ.get("GPTQ_OUT", "/content/obliterated-int4")
REPO = os.environ.get("GPTQ_REPO", "Lord-H4D3ZS/Qwen4-35B-A3B-OBLITERATED-gptq-int4")
HF = os.environ.get("HF_TOKEN")
BITS = int(os.environ.get("QR_BITS", "4"))
GROUP = int(os.environ.get("QR_GROUP", "128"))
NSAMPLES = int(os.environ.get("QR_NSAMPLES", "512"))
SEQLEN = int(os.environ.get("QR_SEQLEN", "2048"))
DATA = os.environ.get("N4_DATA_DIR", "/content/data")


def calib_texts(tok, n):
    out = []
    path = os.path.join(DATA, "train-neon-agentic.jsonl")
    with open(path, encoding="utf-8") as f:
        for line in f:
            if len(out) >= n:
                break
            try:
                r = json.loads(line)
                msgs = json.loads(r["messages_json"])
            except Exception:
                continue
            # render with the chat template so calibration matches training distribution
            try:
                t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                t = "\n".join((m.get("content") or "") for m in msgs if m.get("content"))
            t = (t or "").strip()
            if len(t) > 200:
                out.append(t)
    return out


def main():
    print(f"BASE={BASE} OUT={OUT} bits={BITS} group={GROUP} nsamples={NSAMPLES}", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    calib = calib_texts(tok, NSAMPLES)
    print(f"calibration samples: {len(calib)}", flush=True)

    kw = dict(torch_dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True, device_map="cpu")
    try:
        model = AutoModelForCausalLM.from_pretrained(BASE, **kw)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(BASE, **kw)
    print("model loaded (cpu, bf16); starting AutoRound", flush=True)

    # This checkpoint is multimodal, so AutoRound routes to its MLLM path which needs a processor.
    # We only want the text LM quantized (vision tower stays bf16), so quant_nontext_module=False.
    common = dict(
        bits=BITS,
        group_size=GROUP,
        nsamples=len(calib),
        seqlen=SEQLEN,
        dataset=calib,
        batch_size=1,  # calib texts vary in length; bs=1 avoids concatenating mismatched seqlens
        device="cuda:0",
    )
    try:
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(BASE, trust_remote_code=True)
    except Exception as e:
        print(f"AutoProcessor load failed: {str(e)[:100]}", flush=True)
        proc = None

    try:
        from auto_round import AutoRoundMLLM

        ar = AutoRoundMLLM(model, tok, processor=proc, quant_nontext_module=False, **common)
    except Exception as e:
        print(f"AutoRoundMLLM path failed ({str(e)[:120]}); falling back to plain AutoRound", flush=True)
        from auto_round import AutoRound

        ar = AutoRound(model, tok, **common)
    ar.quantize_and_save(OUT, format="auto_gptq")
    print("QUANT_DONE", OUT, flush=True)

    if HF:
        from huggingface_hub import HfApi

        api = HfApi(token=HF)
        api.create_repo(REPO, repo_type="model", exist_ok=True, private=True)
        api.upload_folder(folder_path=OUT, repo_id=REPO, repo_type="model")
        print("PUSHED", REPO, flush=True)
    print("DONE_QUANTIZE", flush=True)


if __name__ == "__main__":
    main()
