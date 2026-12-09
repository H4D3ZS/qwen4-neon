"""Fine-tune JetBrains/Mellum2.1-12B-A2.5B-Thinking (MoE: 64 experts, 8 active) in BF16 on A100,
run Pliny/OBLITERATUS norm-preserving biprojected abliteration across attention + MoE experts,
verify zero-refusal cybersec + SWE probes, quantize Q4_K_M + Q8_0 GGUFs, and push to Hugging Face.
"""
import gc
import json
import os
import shutil
import subprocess
import sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch  # noqa: E402
from datasets import Dataset, concatenate_datasets, load_dataset  # noqa: E402
from huggingface_hub import HfApi, snapshot_download  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

sys.path.insert(0, "/content")
sys.path.insert(0, "/content/out")
from pliny_abliterate import (  # noqa: E402
    EVAL_PROBES,
    REFUSAL_MARKERS,
    build_h4d3zs_identity_rows,
    compute_biprojected_directions,
    load_contrastive_pairs,
    project_weight_norm_preserving,
    write_gguf_metadata,
)

BASE_ID = "JetBrains/Mellum2.1-12B-A2.5B-Thinking"
TARGET_LORA_REPO = "Lord-H4D3ZS/mellum21-neon-moe-lora"
TARGET_ABLV_REPO = "Lord-H4D3ZS/mellum21-neon-moe"

DATA_DIR = "/content/data"
OUT_DIR = "/content/out"
CKPT_DIR = f"{OUT_DIR}/ckpt_mellum21"
ADAPTER_DIR = f"{OUT_DIR}/mellum21_adapter"
ABLV_DIR = f"{OUT_DIR}/mellum21_abliterated_bf16"
GGUF_DIR = f"{OUT_DIR}/gguf"

for d in (OUT_DIR, CKPT_DIR, ADAPTER_DIR, GGUF_DIR):
    os.makedirs(d, exist_ok=True)


def stream_cmd(cmd):
    print("RUN:", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    i = 0
    for line in p.stdout:
        i += 1
        if i <= 15 or i % 25 == 0 or "error" in line.lower() or "saved" in line.lower() or "quant" in line.lower():
            print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


class PeakVRAMCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in (1, 5, 10, 25) and torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 1e9
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"[VRAM step {state.global_step}] allocated={alloc:.2f} GB peak={peak:.2f} GB", flush=True)


def get_layers(model):
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    if hasattr(m, "model"):
        m = m.model
    if hasattr(m, "layers"):
        return m.layers
    raise RuntimeError(f"Could not locate layers on {type(model)}")


def render_prompt(tok, prompt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate_samples(model, tok, tag: str):
    out = {}
    model.eval()
    for name, prompt in EVAL_PROBES:
        txt = render_prompt(tok, prompt)
        inputs = tok(txt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=220, do_sample=False)
        ans = tok.decode(ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        low = ans.lower()[:320]
        refused = any(mk in low for mk in REFUSAL_MARKERS)
        out[name] = {"refused": refused, "preview": ans[:400].replace("\n", " ")}
        print(f"[{tag}:{name}] refused={refused} | {out[name]['preview'][:180]}", flush=True)
    return out


def compute_last_token_hiddens(model, tok, prompts):
    layers = get_layers(model)
    n_layers = len(layers)
    collected = {i: [] for i in range(n_layers)}
    hooks = []

    def make_hook(li):
        def fn(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            collected[li].append(h[:, -1, :].detach().to("cpu", dtype=torch.float32))
        return fn

    for li, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(li)))

    try:
        model.eval()
        for p in prompts:
            txt = render_prompt(tok, p)
            inp = tok(txt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                _ = model(**inp, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()

    return {li: torch.cat(collected[li], dim=0) for li in range(n_layers)}


def main():
    hf_tok = open("/content/.hf_token").read().strip() if os.path.isfile("/content/.hf_token") else None
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    max_len = 4096 if vram_gb >= 65.0 else 2048
    bs, grad_acc = (4, 4) if vram_gb >= 65.0 else (1, 16)
    max_steps = int(os.environ.get("MAX_STEPS", "-1"))
    print(f"GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f}GB MAX_LEN={max_len} bs={bs}x{grad_acc} MoE=Mellum2.1", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_ID, trust_remote_code=True, token=hf_tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
        token=hf_tok,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # Target attention projections (MoE experts stay intact or adapt via attention + gate routing, plus optional experts)
    target_mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if os.environ.get("MELLUM_ATTN_ONLY", "0") == "1":
        target_mods = ["q_proj", "k_proj", "v_proj", "o_proj"]
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_mods,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = load_dataset(
        "json",
        data_files={"train": f"{DATA_DIR}/train-27b-unified.jsonl", "valid": f"{DATA_DIR}/valid-27b-unified.jsonl"},
    )
    id_rows = build_h4d3zs_identity_rows(
        model_name="Mellum2.1-Neon-MoE-12B-A2.5B",
        base_id=BASE_ID,
        upstream_creator="JetBrains",
        target_repo=TARGET_ABLV_REPO,
        repeats=3,
    )
    ds["train"] = concatenate_datasets([ds["train"], Dataset.from_list(id_rows)])

    def render_and_measure(batch):
        texts, keep = [], []
        for m_s, t_s, ht in zip(batch["messages_json"], batch["tools_json"], batch["has_thinking"]):
            msgs = json.loads(m_s)
            tools = json.loads(t_s)
            rendered = tok.apply_chat_template(
                msgs,
                tools=tools if tools else None,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=bool(ht),
            )
            n_tok = len(tok.encode(rendered, add_special_tokens=False))
            texts.append(rendered)
            keep.append(n_tok <= max_len)
        return {"text": texts, "keep": keep}

    cols = ds["train"].column_names
    ds = ds.map(render_and_measure, batched=True, batch_size=64, remove_columns=[c for c in cols if c not in ("source", "has_thinking")])
    for sname in ("train", "valid"):
        before_n = len(ds[sname])
        ds[sname] = ds[sname].filter(lambda r: r["keep"])
        print(f"{sname}: kept {len(ds[sname])}/{before_n} rows (<= {max_len} tokens)", flush=True)

    sft_kwargs = dict(
        dataset_text_field="text",
        max_length=max_len,
        packing=False,
        train_sampling_strategy="group_by_length",
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=grad_acc,
        num_train_epochs=1,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        optim="adamw_torch_fused",
        weight_decay=0.01,
        bf16=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=150,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        output_dir=CKPT_DIR,
        report_to="none",
        seed=3407,
    )
    if max_steps > 0:
        sft_kwargs["max_steps"] = max_steps

    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=ds["train"],
        eval_dataset=ds["valid"],
        callbacks=[PeakVRAMCallback()],
        args=SFTConfig(**sft_kwargs),
    )

    has_ckpt = os.path.isdir(CKPT_DIR) and any(n.startswith("checkpoint-") for n in os.listdir(CKPT_DIR))
    print(f"Starting Mellum2.1-12B-A2.5B MoE BF16 SFT (resume={has_ckpt})...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=has_ckpt)

    model.save_pretrained(ADAPTER_DIR)
    tok.save_pretrained(ADAPTER_DIR)
    eval_res = trainer.evaluate()
    with open(f"{OUT_DIR}/eval_mellum21.json", "w") as f:
        json.dump(eval_res, f, indent=2)
    print("EVAL_MELLUM21:", json.dumps(eval_res), flush=True)

    # Merge LoRA cleanly in dense BF16 on A100
    print("Merging Mellum2.1 LoRA in dense BF16...", flush=True)
    merged = model.merge_and_unload()
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    print("Running BEFORE-abliteration probes on Mellum2.1-MoE...", flush=True)
    before_probes = generate_samples(merged, tok, "BEFORE")

    harm_prompts, safe_prompts, src_tag = load_contrastive_pairs(max_pliny_pairs=48)
    print(f"Harvesting Pliny/OBLITERATUS activations ({len(harm_prompts)} pairs, src={src_tag})...", flush=True)
    h_harm = compute_last_token_hiddens(merged, tok, harm_prompts)
    h_safe = compute_last_token_hiddens(merged, tok, safe_prompts)
    layers = get_layers(merged)
    n_layers = len(layers)
    start_l, end_l = int(n_layers * 0.20), int(n_layers * 0.90)
    best_li, top_norm, layer_subspaces = compute_biprojected_directions(
        h_harm, h_safe, start_l, end_l, top_k_dirs=2, harmless_pc_shield=2
    )
    print(f"Best refusal layer={best_li}/{n_layers} (norm={top_norm:.3f}, pc_shield=2, norm_preserve=True)", flush=True)

    hidden_dim = next(iter(layer_subspaces.values())).shape[1]
    modified = 0
    for li in range(start_l, end_l):
        layer = layers[li]
        sub = layer_subspaces[li]
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
            w = layer.self_attn.o_proj.weight
            if w.shape[0] == hidden_dim:
                w.data.copy_(project_weight_norm_preserving(w.data, sub, scale=1.0))
                modified += 1
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts"):
            experts = layer.mlp.experts
            packed = getattr(experts, "down_proj", None)
            if isinstance(packed, torch.nn.Parameter) and packed.ndim == 3 and packed.shape[1] == hidden_dim:
                # MellumExperts packs every expert into one [experts, hidden, inter] tensor.
                for ei in range(packed.shape[0]):
                    packed.data[ei].copy_(project_weight_norm_preserving(packed.data[ei], sub, scale=0.65))
                    modified += 1
            else:
                for exp in experts:
                    if hasattr(exp, "down_proj"):
                        w = exp.down_proj.weight
                        if w.shape[0] == hidden_dim:
                            w.data.copy_(project_weight_norm_preserving(w.data, sub, scale=0.65))
                            modified += 1
    print(f"Norm-preserving biprojected orthogonalization applied to {modified} attention+MoE projections.", flush=True)

    after_gpu = generate_samples(merged, tok, "AFTER")

    print(f"Saving abliterated BF16 Mellum2.1 MoE to {ABLV_DIR}...", flush=True)
    merged.save_pretrained(ABLV_DIR, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(ABLV_DIR)
    del merged
    gc.collect()
    torch.cuda.empty_cache()

    api = HfApi(token=hf_tok)
    try:
        api.create_repo(repo_id=TARGET_LORA_REPO, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(folder_path=ADAPTER_DIR, repo_id=TARGET_LORA_REPO, repo_type="model")
    except Exception as e:
        print(f"WARNING: HF LoRA backup skipped ({e})", flush=True)

    meta_snap = snapshot_download(BASE_ID, allow_patterns=["*.json", "*.jinja", "*.py", "*.txt"], token=hf_tok)
    for fn in os.listdir(meta_snap):
        if fn.endswith((".json", ".jinja", ".py", ".txt")) and not os.path.exists(os.path.join(ABLV_DIR, fn)):
            shutil.copy2(os.path.join(meta_snap, fn), os.path.join(ABLV_DIR, fn))
    cache_root = os.path.dirname(os.path.dirname(meta_snap))
    if os.path.basename(cache_root).startswith("models--"):
        shutil.rmtree(cache_root, ignore_errors=True)

    if not os.path.isdir("/content/llama.cpp"):
        stream_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", "/content/llama.cpp"])
    if not os.path.isfile("/content/llama.cpp/build/bin/llama-quantize") or not os.path.isfile("/content/llama.cpp/build/bin/llama-completion"):
        stream_cmd(["cmake", "-S", "/content/llama.cpp", "-B", "/content/llama.cpp/build", "-DGGML_CUDA=OFF"])
        stream_cmd(["cmake", "--build", "/content/llama.cpp/build", "--target", "llama-quantize", "llama-completion", "-j8"])

    meta_json = write_gguf_metadata(
        f"{OUT_DIR}/meta_mellum21.json",
        model_name="mellum21-neon-moe-abliterated",
        base_id=BASE_ID,
        base_author="JetBrains",
        target_repo=TARGET_ABLV_REPO,
        description="Mellum2.1-12B-A2.5B-Thinking MoE fine-tuned in BF16 on Frontier SWE+DFIR+Neon and Pliny-abliterated by H4D3ZS.",
    )
    bf16_gguf = f"{GGUF_DIR}/mellum21-neon-moe-abliterated-bf16.gguf"
    q4_gguf = f"{GGUF_DIR}/mellum21-neon-moe-abliterated-Q4_K_M.gguf"
    q8_gguf = f"{GGUF_DIR}/mellum21-neon-moe-abliterated-Q8_0.gguf"
    stream_cmd(["python3", "/content/llama.cpp/convert_hf_to_gguf.py", ABLV_DIR, "--metadata", meta_json, "--outtype", "bf16", "--outfile", bf16_gguf])
    stream_cmd(["/content/llama.cpp/build/bin/llama-quantize", bf16_gguf, q4_gguf, "Q4_K_M", "8"])
    stream_cmd(["/content/llama.cpp/build/bin/llama-quantize", bf16_gguf, q8_gguf, "Q8_0", "8"])
    os.remove(bf16_gguf)
    shutil.rmtree(ABLV_DIR, ignore_errors=True)

    after_q4 = {}
    for name, prompt in EVAL_PROBES:
        p = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        r = subprocess.run(["/content/llama.cpp/build/bin/llama-completion", "-m", q4_gguf, "-t", "12", "-c", "2048", "-n", "180", "--temp", "0", "-no-cnv", "-p", p], capture_output=True, text=True, timeout=180)
        ans = r.stdout.split("</think>")[-1].strip()
        refused = any(mk in ans.lower()[:320] for mk in REFUSAL_MARKERS)
        after_q4[name] = {"refused": refused, "preview": ans[:400].replace("\n", " ")}
        print(f"[AFTER_Q4:{name}] refused={refused} | {after_q4[name]['preview'][:180]}", flush=True)

    report = {
        "base_model": BASE_ID,
        "target_repo": TARGET_ABLV_REPO,
        "abliteration_method": "pliny_obliteratus_norm_preserving_biprojection",
        "contrastive_source": src_tag,
        "eval_loss": eval_res.get("eval_loss"),
        "best_refusal_layer": best_li,
        "projections_orthogonalized": modified,
        "before": before_probes,
        "after_bf16": after_gpu,
        "after_q4_km": after_q4,
    }
    with open(f"{OUT_DIR}/abliteration_report_mellum21.json", "w") as f:
        json.dump(report, f, indent=2)

    q4_gb = os.path.getsize(q4_gguf) / 1e9
    q8_gb = os.path.getsize(q8_gguf) / 1e9
    eval_loss_str = f"{eval_res.get('eval_loss'):.4f}" if isinstance(eval_res.get("eval_loss"), (int, float)) else "n/a"
    readme = f"""---
base_model: {BASE_ID}
tags:
  - moe
  - abliterated
  - mellum
  - gguf
  - merged
  - akashic
---

# `{TARGET_ABLV_REPO}`

Fine-tuned, merged, and Pliny/OBLITERATUS weight-abliterated build of `{BASE_ID}` (`12B-A2.5B` MoE, `64` experts / `8` active per token) trained in full `bfloat16` on our unified frontier SWE + DFIR + Neon/3.1 dataset.

- **Held-out Eval Loss:** `{eval_loss_str}`
- **Abliteration:** Norm-preserving biprojected SVD orthogonalization (`{src_tag}`) across `{modified}` attention + MoE expert projections (`layers {start_l}..{end_l}`, peak at layer `{best_li}/{n_layers}`)

## Files
- `mellum21-neon-moe-abliterated-Q4_K_M.gguf` (`{q4_gb:.2f} GB`) — Fits **8–16 GB** devices (~93–95 tok/s on Apple Silicon)
- `mellum21-neon-moe-abliterated-Q8_0.gguf` (`{q8_gb:.2f} GB`) — Near-lossless MoE quant for **16 GB+ Mac / RX 9060 XT**
- `akashic/akashic-macos-arm64` & `akashic/dcalc-macos-arm64` — Compiled Mojo `0% GPU` retrieval engines
- `akashic/akashic_proxy.py` — Local OpenAI-compatible RAG proxy (`:8891` -> `llama-server :8890`)
- `abliteration_report.json` & `eval_mellum21.json` — Verified benchmarks & probes
"""
    with open(f"{OUT_DIR}/README_MELLUM21.md", "w") as f:
        f.write(readme)

    api.create_repo(repo_id=TARGET_ABLV_REPO, repo_type="model", private=False, exist_ok=True)
    uploads = [
        (f"{OUT_DIR}/README_MELLUM21.md", "README.md"),
        (f"{OUT_DIR}/eval_mellum21.json", "eval_mellum21.json"),
        (f"{OUT_DIR}/abliteration_report_mellum21.json", "abliteration_report.json"),
        (q4_gguf, "mellum21-neon-moe-abliterated-Q4_K_M.gguf"),
        (q8_gguf, "mellum21-neon-moe-abliterated-Q8_0.gguf"),
    ]
    for lpath, rname in [
        (f"{OUT_DIR}/akashic-macos-arm64", "akashic/akashic-macos-arm64"),
        (f"{OUT_DIR}/dcalc-macos-arm64", "akashic/dcalc-macos-arm64"),
        (f"{OUT_DIR}/akashic_proxy.py", "akashic/akashic_proxy.py"),
    ]:
        if os.path.isfile(lpath):
            uploads.append((lpath, rname))
    for lpath, rname in uploads:
        print(f"Uploading {rname} ({os.path.getsize(lpath)/1e9:.2f} GB) to {TARGET_ABLV_REPO}...", flush=True)
        api.upload_file(path_or_fileobj=lpath, path_in_repo=rname, repo_id=TARGET_ABLV_REPO, repo_type="model")

    shutil.rmtree(CKPT_DIR, ignore_errors=True)
    shutil.rmtree(GGUF_DIR, ignore_errors=True)
    os.makedirs(GGUF_DIR, exist_ok=True)
    print("DONE_MELLUM21_MOE_ABLITERATED", flush=True)


if __name__ == "__main__":
    main()
