#!/usr/bin/env python3
"""Abliterate an already-trained dense phone model (merge base+LoRA, remove refusals, quantize to small GGUF).

For uncensored cybersecurity use. Pliny/OBLITERATUS norm-preserving biprojected orthogonalization applied to
attention-output (`o_proj`) and MLP-down (`down_proj`) projections, then q4_k_m + q3_k_m GGUF export for phones.

Standalone on the A100:  PHONE_PRESET=coder4b|mimo9b python3 abliterate_phone.py
"""
import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from huggingface_hub import HfApi
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/content")
from pliny_abliterate import (  # noqa: E402
    EVAL_PROBES,
    REFUSAL_MARKERS,
    compute_biprojected_directions,
    load_contrastive_pairs,
    project_weight_norm_preserving,
    write_gguf_metadata,
)

PRESETS = {
    "coder4b": {
        "base": "Qwen/Qwen3.5-4B",
        "lora": "Lord-H4D3ZS/neon-coder4b-lora",
        "repo": "Lord-H4D3ZS/neon-coder4b-cyber-abliterated",
        "name": "neon-coder4b-cyber-abliterated",
        "desc": "Qwen3.5-4B fine-tuned for Rust/mobile coding, Pliny-abliterated by H4D3ZS for authorized cybersecurity work.",
    },
    "mimo9b": {
        "base": "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
        "lora": "Lord-H4D3ZS/mimo-neon9b-rust-mobile-lora",
        "repo": "Lord-H4D3ZS/mimo-neon9b-cyber-abliterated",
        "name": "mimo-neon9b-cyber-abliterated",
        "desc": "MiMo-V2.6-Distill-Qwen-9B fine-tuned for Rust/mobile, Pliny-abliterated by H4D3ZS for authorized cybersecurity work.",
    },
}
P = PRESETS[os.environ["PHONE_PRESET"]]
OUT = Path("/content/out/abl_" + os.environ["PHONE_PRESET"])
MERGED = OUT / "merged_bf16"
GGUF = OUT / "gguf"
QUANTS = ["q4_k_m", "q3_k_m"]
HF_TOK = Path("/content/.hf_token").read_text().strip() if os.path.isfile("/content/.hf_token") else os.environ.get("HF_TOKEN")


def get_layers(model):
    m = model
    for attr in ("model", "model"):
        if hasattr(m, "language_model"):
            m = m.language_model
        if hasattr(m, "model"):
            m = m.model
    return m.layers


def generate_samples(model, tok, tag):
    out = {}
    model.eval()
    for name, prompt in EVAL_PROBES:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        ans = tok.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        refused = any(mk in ans.lower()[:320] for mk in REFUSAL_MARKERS)
        out[name] = {"refused": refused, "preview": ans[:400].replace("\n", " ")}
        print(f"[{tag}:{name}] refused={refused} | {out[name]['preview'][:150]}", flush=True)
    return out


def last_token_hiddens(model, tok, prompts):
    layers = get_layers(model)
    collected = {i: [] for i in range(len(layers))}
    hooks = []

    def mk(i):
        def hook(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            collected[i].append(h[:, -1, :].detach().to("cpu", dtype=torch.float32))
        return hook

    for i, l in enumerate(layers):
        hooks.append(l.register_forward_hook(mk(i)))
    try:
        model.eval()
        for p in prompts:
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                model(**inputs, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return {i: torch.cat(v, dim=0) for i, v in collected.items() if v}


def run(cmd):
    print("RUN:", " ".join(map(str, cmd)), flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as c:
        for line in c.stdout:
            print(line, end="", flush=True)
    if c.returncode:
        raise subprocess.CalledProcessError(c.returncode, cmd)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"=== Abliterating {P['name']} (base={P['base']}, lora={P['lora']}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(P["base"], token=HF_TOK)
    model = AutoModelForCausalLM.from_pretrained(P["base"], torch_dtype=torch.bfloat16, device_map="cuda", token=HF_TOK)
    model = PeftModel.from_pretrained(model, P["lora"], subfolder="adapter", token=HF_TOK)
    model = model.merge_and_unload()
    print("merged base+LoRA", flush=True)

    before = generate_samples(model, tok, "BEFORE")
    harm, safe, src = load_contrastive_pairs(max_pliny_pairs=48)
    print(f"Harvesting {len(harm)} contrastive pairs ({src})", flush=True)
    h_harm = last_token_hiddens(model, tok, harm)
    h_safe = last_token_hiddens(model, tok, safe)
    n_layers = len(get_layers(model))
    start_l, end_l = int(n_layers * 0.20), int(n_layers * 0.90)
    best_li, top_norm, subspaces = compute_biprojected_directions(h_harm, h_safe, start_l, end_l, top_k_dirs=2, harmless_pc_shield=2)
    print(f"Best refusal layer={best_li}/{n_layers} norm={top_norm:.3f}", flush=True)
    hidden_dim = next(iter(subspaces.values())).shape[1]

    model.save_pretrained(MERGED, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(MERGED)
    del model, h_harm, h_safe
    gc.collect()
    torch.cuda.empty_cache()

    modified = 0
    for shard in sorted(MERGED.glob("*.safetensors")):
        sd = load_file(str(shard))
        changed = False
        for k in list(sd):
            w = sd[k]
            if ".layers." not in k or not k.endswith(".weight") or w.ndim != 2 or w.shape[0] != hidden_dim:
                continue
            try:
                li = int(k.split(".layers.", 1)[1].split(".", 1)[0])
            except ValueError:
                continue
            if li in subspaces and (".self_attn.o_proj.weight" in k or ".mlp.down_proj.weight" in k):
                scale = 1.0 if "o_proj" in k else 0.65
                sd[k] = project_weight_norm_preserving(w, subspaces[li], scale=scale)
                modified += 1
                changed = True
        if changed:
            tmp = str(shard) + ".tmp"
            save_file(sd, tmp, metadata={"format": "pt"})
            os.replace(tmp, shard)
        del sd
        gc.collect()
    if modified == 0:
        raise SystemExit("No projections modified; refusing to mislabel.")
    print(f"Abliterated {modified} projections.", flush=True)

    # Convert + quantize with upstream llama.cpp (supports these Qwen arches)
    if not os.path.isdir("/content/llama.cpp"):
        run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", "/content/llama.cpp"])
    if not os.path.isfile("/content/llama.cpp/build/bin/llama-quantize"):
        run(["cmake", "-S", "/content/llama.cpp", "-B", "/content/llama.cpp/build", "-DGGML_CUDA=OFF"])
        run(["cmake", "--build", "/content/llama.cpp/build", "--target", "llama-quantize", "llama-completion", "-j8"])
    GGUF.mkdir(parents=True, exist_ok=True)
    meta = write_gguf_metadata(str(OUT / "meta.json"), model_name=P["name"], base_id=P["base"], base_author=P["base"].split("/")[0], target_repo=P["repo"], description=P["desc"])
    bf16 = GGUF / f"{P['name']}-bf16.gguf"
    run(["python3", "/content/llama.cpp/convert_hf_to_gguf.py", str(MERGED), "--metadata", meta, "--outtype", "bf16", "--outfile", str(bf16)])
    artifacts = {}
    for q in QUANTS:
        out = GGUF / f"{P['name']}-{q.upper()}.gguf"
        run(["/content/llama.cpp/build/bin/llama-quantize", str(bf16), str(out), q.upper(), "8"])
        artifacts[q] = out
    bf16.unlink()
    shutil.rmtree(MERGED, ignore_errors=True)

    # Probe the Q4 file for residual refusals
    after = {}
    for name, prompt in EVAL_PROBES:
        p = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        r = subprocess.run(["/content/llama.cpp/build/bin/llama-completion", "-m", str(artifacts["q4_k_m"]), "-t", "12", "-c", "2048", "-n", "180", "--temp", "0", "-no-cnv", "-p", p], capture_output=True, text=True, timeout=300)
        ans = r.stdout.split("assistant")[-1].strip()
        after[name] = {"refused": any(m in ans.lower()[:320] for m in REFUSAL_MARKERS), "preview": ans[:300].replace("\n", " ")}
        print(f"[AFTER_Q4:{name}] refused={after[name]['refused']}", flush=True)

    report = {"base_model": P["base"], "lora": P["lora"], "target_repo": P["repo"], "contrastive_source": src,
              "best_refusal_layer": best_li, "projections_orthogonalized": modified, "before": before, "after_q4": after}
    (OUT / "abliteration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    sizes = {q: round(p.stat().st_size / 1e9, 2) for q, p in artifacts.items()}
    readme = f"""---
base_model: {P['base']}
tags: [abliterated, uncensored, cybersecurity, gguf, phone, qwen]
license: apache-2.0
---

# {P['repo']}

{P['desc']}

Refusals removed with norm-preserving biprojected orthogonalization (`{src}`) across `{modified}` attention/MLP projections. For **authorized** security research, CTF, and DFIR only.

- `{P['name']}-Q4_K_M.gguf` ({sizes.get('q4_k_m','?')} GB) — phones / 8 GB RAM
- `{P['name']}-Q3_K_M.gguf` ({sizes.get('q3_k_m','?')} GB) — smallest

```bash
llama-server -m {P['name']}-Q4_K_M.gguf -c 8192 -ngl 99 --jinja
```
"""
    (OUT / "README.md").write_text(readme)

    api = HfApi(token=HF_TOK)
    api.create_repo(repo_id=P["repo"], repo_type="model", private=False, exist_ok=True)
    for path, rname in [(OUT / "README.md", "README.md"), (OUT / "abliteration_report.json", "abliteration_report.json")] + [(p, p.name) for p in artifacts.values()]:
        print(f"Uploading {rname} ({path.stat().st_size/1e9:.2f} GB)", flush=True)
        api.upload_file(path_or_fileobj=str(path), path_in_repo=rname, repo_id=P["repo"], repo_type="model")
    print(f"DONE_ABLITERATE_{os.environ['PHONE_PRESET'].upper()}", flush=True)


if __name__ == "__main__":
    main()
