#!/usr/bin/env python3
"""Unpack Ternary Bonsai 2.5 27B (PrismML's packed MLX release) into a trainable Hugging Face checkpoint.

The packed file stores each matrix as ternary codes with one FP16 scale per 128 weights, in a blockwise
Hadamard-rotated input basis. PrismML publishes the decoder (`runtime/codec.py`, `runtime/runtime.py` in the
MLX repo); this script applies the same arithmetic in PyTorch:

    W_rot  = code * scale + bias                    (bias = -scale, so the values are {-s, 0, +s})
    W_std  = fwht_blockwise(W_rot) * signs          (undoes the rotation the runtime applies to activations)

and writes the result into the stock Qwen3.8-27B layout, keeping that model's vision tower and config. The
output computes the same function as the packed model, so a LoRA trained on it is a LoRA for the ternary model.

Runs on a CUDA machine with about 120 GB RAM and 120 GB free disk.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

PACKED_REPO = "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit"
SKELETON_REPO = "Qwen/Qwen3.8-27B"
GROUP = 128


def fwht_blockwise(x: torch.Tensor, block: int) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard transform over consecutive `block`-wide chunks of the last axis."""
    shape = x.shape
    x = x.reshape(-1, block)
    h = 1
    while h < block:
        x = x.reshape(-1, block // (2 * h), 2, h)
        x = torch.stack((x[:, :, 0] + x[:, :, 1], x[:, :, 0] - x[:, :, 1]), dim=2)
        h *= 2
    return (x.reshape(shape)) / math.sqrt(block)


def dequantize(words: np.ndarray, scales: np.ndarray, biases: np.ndarray, device) -> torch.Tensor:
    """codes (2 bits each, 16 per uint32 word, lane i at bits 2i) -> float32 [rows, width]."""
    rows, n_words = words.shape
    w = torch.from_numpy(words.astype(np.int64)).to(device)
    lanes = torch.arange(16, device=device, dtype=torch.int64) * 2
    codes = ((w.unsqueeze(-1) >> lanes) & 3).reshape(rows, n_words * 16).to(torch.float32)
    s = torch.from_numpy(scales.astype(np.float32)).to(device).repeat_interleave(GROUP, dim=1)
    b = torch.from_numpy(biases.astype(np.float32)).to(device).repeat_interleave(GROUP, dim=1)
    return codes * s + b


def unpack_matrix(handle, name: str, block: int, device, chunk_rows: int = 16384) -> torch.Tensor:
    words, scales, biases = (handle.get_tensor(f"{name}.{suffix}") for suffix in ("weight", "scales", "biases"))
    signs = torch.from_numpy(handle.get_tensor(f"{name}.signs").astype(np.float32)).to(device) if block else None
    out = []
    for start in range(0, words.shape[0], chunk_rows):
        stop = start + chunk_rows
        w = dequantize(words[start:stop], scales[start:stop], biases[start:stop], device)
        if block:
            w = fwht_blockwise(w, block) * signs
        out.append(w.to(torch.float16).cpu())
    return torch.cat(out, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", default=os.environ.get("BONSAI_OUT", "/content/bonsai25_fp16"))
    args = parser.parse_known_args()[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    token = None
    if os.path.isfile("/content/.hf_token"):
        token = open("/content/.hf_token").read().strip()

    packed_dir = Path(snapshot_download(PACKED_REPO, allow_patterns=["model.safetensors", "config.json"], token=token))
    config = json.loads((packed_dir / "config.json").read_text())
    assert config["model_type"] == "prism_hadamard_qwen35" and config["quantization"] == {"bits": 2, "group_size": 128, "mode": "affine"}
    modules = {record["path"]: record for record in config["modules"]}
    print(f"packed modules: {len(modules)}", flush=True)

    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(SKELETON_REPO, dtype=torch.float16, low_cpu_mem_usage=True, token=token)
    state = model.state_dict()

    with safe_open(str(packed_dir / "model.safetensors"), framework="np") as handle:
        keys = list(handle.keys())
        prefix = "language_model." if any(k.startswith("language_model.") for k in keys) else ""

        def hf_name(mlx_name: str) -> str:
            if mlx_name.startswith("lm_head."):
                return mlx_name
            assert mlx_name.startswith("model."), mlx_name
            return "model.language_model." + mlx_name[len("model."):]

        assigned = set()
        # 1) packed matrices
        for path, record in sorted(modules.items()):
            target = hf_name(f"{path}.weight")
            tensor = unpack_matrix(handle, prefix + path, int(record["block"]), device)
            assert target in state and tuple(state[target].shape) == tuple(tensor.shape), (target, tensor.shape)
            state[target].copy_(tensor)
            assigned.add(target)
            if len(assigned) % 40 == 0:
                print(f"unpacked {len(assigned)}/{len(modules)}", flush=True)
        # 2) plain float parameters (norms, conv, SSM terms, ...)
        packed_suffixes = {f"{prefix}{p}.{s}" for p in modules for s in ("weight", "scales", "biases", "signs")}
        for key in keys:
            if key in packed_suffixes:
                continue
            target = hf_name(key[len(prefix):])
            value = torch.from_numpy(np.asarray(handle.get_tensor(key)).astype(np.float32))
            assert target in state, f"no Hugging Face parameter for {key}"
            want = tuple(state[target].shape)
            if tuple(value.shape) != want and value.ndim == 3:  # MLX conv1d is [out, kernel, in]; torch is [out, in, kernel]
                value = value.permute(0, 2, 1)
            assert tuple(value.shape) == want, (key, tuple(value.shape), want)
            state[target].copy_(value.to(torch.float16))
            assigned.add(target)

    language_keys = {k for k in state if k.startswith("model.language_model.") or k.startswith("lm_head.")}
    missing = sorted(language_keys - assigned)
    assert not missing, f"language-model parameters never assigned: {missing[:8]} (+{max(0, len(missing) - 8)})"
    print(f"assigned {len(assigned)} language-model tensors; vision tower kept from {SKELETON_REPO}", flush=True)

    out = Path(args.output_dir)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    for filename in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json",
                     "processor_config.json", "video_preprocessor_config.json", "generation_config.json", "vocab.json", "merges.txt"):
        try:
            source = snapshot_download(SKELETON_REPO, allow_patterns=[filename], token=token)
            if os.path.isfile(os.path.join(source, filename)):
                (out / filename).write_bytes(open(os.path.join(source, filename), "rb").read())
        except Exception as error:
            print(f"note: {filename} not copied ({error})", flush=True)

    # Sanity check: a wrong mapping or head order produces gibberish and a very high loss.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(out)
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number, then explain it in one sentence."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        text = tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        reference = tokenizer("The capital of France is Paris. The capital of Japan is Tokyo. Water freezes at zero degrees Celsius.", return_tensors="pt").to(device)
        loss = model(**reference, labels=reference["input_ids"]).loss.item()
    print("SANITY_GENERATION:", text.replace("\n", " ")[:600], flush=True)
    print(f"SANITY_LOSS: {loss:.3f}", flush=True)
    if not math.isfinite(loss) or loss > 6.0:
        raise SystemExit("Unpacked model does not behave like a language model; do not train on it")
    print("DONE_BONSAI25_UNPACK", flush=True)


if __name__ == "__main__":
    main()
