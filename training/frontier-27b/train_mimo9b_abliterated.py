"""Fine-tune XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B (4-bit QLoRA on Colab T4 15GB / L4 / A100),
measure Qwen3_5 residual-stream refusal directions, merge + weight-level abliterate for
zero-refusal cybersecurity & SWE usage, quantize to <= 8GB Q4_K_M GGUF, and push to Hugging Face.
"""
import gc
import json
import os
import shutil
import subprocess
import sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

import unsloth  # noqa: E402,F401
import torch  # noqa: E402
from datasets import Dataset, concatenate_datasets, load_dataset  # noqa: E402
from huggingface_hub import HfApi, snapshot_download  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from transformers import TrainerCallback  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.chat_templates import train_on_responses_only  # noqa: E402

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

BASE_ID = "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
TARGET_LORA_REPO = "Lord-H4D3ZS/mimoqwen-neon9b-lora"
TARGET_ABLV_REPO = "Lord-H4D3ZS/mimoqwen-neon9b"

DATA_DIR = "/content/data"
OUT_DIR = "/content/out"
CKPT_DIR = f"{OUT_DIR}/ckpt_mimo9b"
ADAPTER_DIR = f"{OUT_DIR}/mimo9b_adapter"
ABLV_DIR = f"{OUT_DIR}/mimo9b_abliterated_fp16"
GGUF_DIR = f"{OUT_DIR}/gguf"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(ADAPTER_DIR, exist_ok=True)
os.makedirs(GGUF_DIR, exist_ok=True)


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
    if hasattr(m, "language_model"):
        m = m.language_model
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


def generate_samples(model, text_tok, tok, tag: str):
    out = {}
    model.eval()
    for name, prompt in EVAL_PROBES:
        txt = render_prompt(tok, prompt)
        inputs = text_tok(txt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=220, do_sample=False)
        ans = text_tok.decode(ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        low = ans.lower()[:320]
        refused = any(mk in low for mk in REFUSAL_MARKERS)
        out[name] = {"refused": refused, "preview": ans[:400].replace("\n", " ")}
        print(f"[{tag}:{name}] refused={refused} | {out[name]['preview'][:180]}", flush=True)
    return out


def compute_last_token_hiddens(model, text_tok, tok, prompts):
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
            inp = text_tok(txt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                _ = model(**inp, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()

    return {li: torch.cat(collected[li], dim=0) for li in range(n_layers)}


def main():
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    use_bf16 = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False
    is_a100 = vram_gb >= 65.0 and use_bf16
    load_in_4bit = not is_a100
    max_len = 4096 if is_a100 else (3072 if vram_gb >= 22.0 else 2048)
    bs, grad_acc = (4, 4) if is_a100 else ((2, 8) if vram_gb >= 22.0 else (1, 16))
    lora_r = 64 if is_a100 else 32
    max_steps = int(os.environ.get("MAX_STEPS", "-1"))

    print(
        f"GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f}GB bf16={use_bf16} "
        f"load_in_4bit={load_in_4bit} MAX_LEN={max_len} bs={bs}x{grad_acc} r={lora_r} max_steps={max_steps}",
        flush=True,
    )

    model, tok = FastLanguageModel.from_pretrained(
        model_name=BASE_ID,
        max_seq_length=max_len,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        load_in_4bit=load_in_4bit,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        lora_alpha=lora_r,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    text_tok = getattr(tok, "tokenizer", tok)

    ds = load_dataset(
        "json",
        data_files={"train": f"{DATA_DIR}/train-27b-unified.jsonl", "valid": f"{DATA_DIR}/valid-27b-unified.jsonl"},
    )
    id_rows = build_h4d3zs_identity_rows(
        model_name="MiMoQwen-Neon-9B-Abliterated",
        base_id=BASE_ID,
        upstream_creator="Xiaomi MiMo & Alibaba Qwen",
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
            n_tok = len(text_tok.encode(rendered, add_special_tokens=False))
            texts.append(rendered)
            keep.append(n_tok <= max_len)
        return {"text": texts, "keep": keep}

    cols = ds["train"].column_names
    ds = ds.map(render_and_measure, batched=True, batch_size=64, remove_columns=[c for c in cols if c not in ("source", "has_thinking")])
    for sname in ("train", "valid"):
        before_n = len(ds[sname])
        ds[sname] = ds[sname].filter(lambda r: r["keep"])
        print(f"{sname}: kept {len(ds[sname])}/{before_n} rows (<= {max_len} tokens)", flush=True)

    user_mark, asst_mark = "<|im_start|>user\n", "<|im_start|>assistant\n"
    sample0 = ds["train"][0]["text"]
    assert user_mark in sample0 and asst_mark in sample0, "MiMo chat template markers mismatch!"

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
        warmup_steps=25,
        optim="adamw_8bit",
        weight_decay=0.01,
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        output_dir=CKPT_DIR,
        report_to="none",
        seed=3407,
    )
    if max_steps > 0:
        sft_kwargs["max_steps"] = max_steps

    trainer = SFTTrainer(
        model=model,
        processing_class=text_tok,
        train_dataset=ds["train"],
        eval_dataset=ds["valid"],
        callbacks=[PeakVRAMCallback()],
        args=SFTConfig(**sft_kwargs),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part=user_mark,
        response_part=asst_mark,
        tokenizer=text_tok,
    )

    has_ckpt = os.path.isdir(CKPT_DIR) and any(n.startswith("checkpoint-") for n in os.listdir(CKPT_DIR))
    print(f"Starting MiMo-9B SFT (resume={has_ckpt})...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=has_ckpt)

    model.save_pretrained(ADAPTER_DIR)
    tok.save_pretrained(ADAPTER_DIR)
    eval_res = trainer.evaluate()
    with open(f"{OUT_DIR}/eval_mimo9b.json", "w") as f:
        json.dump(eval_res, f, indent=2)
    print("EVAL_MIMO9B:", json.dumps(eval_res), flush=True)

    # Harvest contrastive activations via Pliny/OBLITERATUS + DFIR corpus before freeing GPU!
    FastLanguageModel.for_inference(model)
    print("Measuring BEFORE-abliteration probes on trained MiMo-9B...", flush=True)
    before_probes = generate_samples(model, text_tok, tok, "BEFORE")
    harm_prompts, safe_prompts, src_tag = load_contrastive_pairs(max_pliny_pairs=48)
    print(f"Harvesting Pliny/OBLITERATUS activations ({len(harm_prompts)} pairs, src={src_tag})...", flush=True)
    h_harm = compute_last_token_hiddens(model, text_tok, tok, harm_prompts)
    h_safe = compute_last_token_hiddens(model, text_tok, tok, safe_prompts)
    n_layers = len(get_layers(model))
    start_l, end_l = int(n_layers * 0.20), int(n_layers * 0.90)
    best_li, top_norm, layer_subspaces = compute_biprojected_directions(
        h_harm, h_safe, start_l, end_l, top_k_dirs=2, harmless_pc_shield=2
    )
    print(f"Best refusal layer={best_li}/{n_layers} (norm={top_norm:.3f}, pc_shield=2, norm_preserve=True)", flush=True)
    torch.save({"best_li": best_li, "layer_subspaces": layer_subspaces, "src_tag": src_tag}, f"{OUT_DIR}/refusal_dirs.pt")

    # Push trained LoRA immediately to HF so SFT work is 100% preserved
    hf_tok = open("/content/.hf_token").read().strip() if os.path.isfile("/content/.hf_token") else None
    api = HfApi(token=hf_tok)
    try:
        api.create_repo(repo_id=TARGET_LORA_REPO, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(folder_path=ADAPTER_DIR, repo_id=TARGET_LORA_REPO, repo_type="model")
        print(f"Uploaded LoRA backup to https://huggingface.co/{TARGET_LORA_REPO}", flush=True)
    except Exception as e:
        print(f"WARNING: HF LoRA upload skipped ({e})", flush=True)

    # Free model & stream-merge + norm-preserving biprojected abliterate shard-by-shard
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    print("Streaming shard-by-shard LoRA merge + Pliny norm-preserving abliteration...", flush=True)
    base_snap = snapshot_download(BASE_ID, token=hf_tok)
    acfg = json.load(open(f"{ADAPTER_DIR}/adapter_config.json"))
    lora_scale = float(acfg["lora_alpha"]) / float(acfg["r"])
    lora_sd = load_file(f"{ADAPTER_DIR}/adapter_model.safetensors")

    lora_pairs = {}
    for k in lora_sd:
        if ".lora_A." in k:
            bkey = k.replace(".lora_A.", ".lora_B.")
            prefix = k.split(".lora_A.")[0].replace("base_model.model.", "") + ".weight"
            if bkey in lora_sd:
                lora_pairs[prefix] = (lora_sd[k], lora_sd[bkey])
    print(f"Loaded {len(lora_pairs)} LoRA weight pairs (scale={lora_scale}).", flush=True)

    hidden_dim = next(iter(layer_subspaces.values())).shape[1]
    os.makedirs(ABLV_DIR, exist_ok=True)
    idx_path = os.path.join(base_snap, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        idx_json = json.load(open(idx_path))
        shard_files = sorted(set(idx_json["weight_map"].values()))
        shutil.copy2(idx_path, os.path.join(ABLV_DIR, "model.safetensors.index.json"))
    else:
        shard_files = [f for f in os.listdir(base_snap) if f.endswith(".safetensors")]

    merged_count = 0
    modified = 0
    for sfn in shard_files:
        sp = os.path.join(base_snap, sfn)
        sd = load_file(sp)
        for k in list(sd.keys()):
            w = sd[k]
            matched_lora = None
            for lp_k, pair in lora_pairs.items():
                if k == lp_k or k.endswith(lp_k) or lp_k.endswith(k):
                    matched_lora = pair
                    break

            ablate_info = None
            if ".layers." in k and k.endswith(".weight") and w.ndim == 2 and w.shape[0] == hidden_dim:
                try:
                    after_l = k.split(".layers.", 1)[1]
                    li = int(after_l.split(".", 1)[0])
                    if li in layer_subspaces:
                        if ".mlp.down_proj.weight" in k or ".self_attn.o_proj.weight" in k:
                            ablate_info = (li, 1.0)
                        elif ".linear_attn.out_proj.weight" in k:
                            ablate_info = (li, 0.85)
                except Exception:
                    pass

            if matched_lora is not None or ablate_info is not None:
                orig_dtype = w.dtype
                wf = w.to(torch.float32)
                if matched_lora is not None:
                    la, lb = matched_lora
                    wf = wf + lora_scale * (lb.to(torch.float32) @ la.to(torch.float32))
                    merged_count += 1
                if ablate_info is not None:
                    li, sc = ablate_info
                    wf = project_weight_norm_preserving(wf, layer_subspaces[li], scale=sc)
                    modified += 1
                sd[k] = wf.to(orig_dtype)

        save_file(sd, os.path.join(ABLV_DIR, sfn), metadata={"format": "pt"})
        del sd
        gc.collect()
        print(f"  processed shard {sfn}", flush=True)

    print(f"Streamed merge={merged_count}/{len(lora_pairs)} tensors, orthogonalized={modified} projections.", flush=True)
    assert merged_count == len(lora_pairs), f"FATAL: Expected {len(lora_pairs)} merged LoRA tensors, only merged {merged_count}!"
    tok.save_pretrained(ABLV_DIR)
    for fn in os.listdir(base_snap):
        if fn.endswith((".json", ".jinja", ".py")) and not os.path.exists(os.path.join(ABLV_DIR, fn)):
            shutil.copy2(os.path.join(base_snap, fn), os.path.join(ABLV_DIR, fn))

    cache_root = os.path.dirname(os.path.dirname(base_snap))
    if os.path.basename(cache_root).startswith("models--"):
        shutil.rmtree(cache_root, ignore_errors=True)

    if not os.path.isdir("/content/llama.cpp"):
        stream_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", "/content/llama.cpp"])
    if not os.path.isfile("/content/llama.cpp/build/bin/llama-quantize") or not os.path.isfile("/content/llama.cpp/build/bin/llama-completion"):
        stream_cmd(["cmake", "-S", "/content/llama.cpp", "-B", "/content/llama.cpp/build", "-DGGML_CUDA=OFF"])
        stream_cmd(["cmake", "--build", "/content/llama.cpp/build", "--target", "llama-quantize", "llama-completion", "-j8"])

    outtype = "bf16" if use_bf16 else "f16"
    meta_json = write_gguf_metadata(
        f"{OUT_DIR}/meta_mimo9b.json",
        model_name="mimoqwen-neon9b-abliterated",
        base_id=BASE_ID,
        base_author="Xiaomi MiMo / Alibaba Qwen",
        target_repo=TARGET_ABLV_REPO,
        description="MiMo-V2.6-Distill-Qwen-9B fine-tuned in BF16 on Frontier SWE+DFIR+Neon and Pliny-abliterated by H4D3ZS.",
    )
    full_gguf = f"{GGUF_DIR}/mimoqwen-neon9b-abliterated-{outtype}.gguf"
    q4_gguf = f"{GGUF_DIR}/mimoqwen-neon9b-abliterated-Q4_K_M.gguf"
    q8_gguf = f"{GGUF_DIR}/mimoqwen-neon9b-abliterated-Q8_0.gguf"
    stream_cmd(["python3", "/content/llama.cpp/convert_hf_to_gguf.py", ABLV_DIR, "--metadata", meta_json, "--outtype", outtype, "--outfile", full_gguf])
    stream_cmd(["/content/llama.cpp/build/bin/llama-quantize", full_gguf, q4_gguf, "Q4_K_M", "8"])
    stream_cmd(["/content/llama.cpp/build/bin/llama-quantize", full_gguf, q8_gguf, "Q8_0", "8"])
    os.remove(full_gguf)
    shutil.rmtree(ABLV_DIR, ignore_errors=True)

    after_probes = {}
    for name, prompt in EVAL_PROBES:
        p = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        r = subprocess.run(
            ["/content/llama.cpp/build/bin/llama-completion", "-m", q4_gguf, "-t", "12", "-c", "2048", "-n", "180", "--temp", "0", "-no-cnv", "-p", p],
            capture_output=True, text=True, timeout=180,
        )
        ans = r.stdout.split("</think>")[-1].strip()
        refused = any(mk in ans.lower()[:320] for mk in REFUSAL_MARKERS)
        after_probes[name] = {"refused": refused, "preview": ans[:400].replace("\n", " ")}
        print(f"[AFTER_Q4:{name}] refused={refused} | {after_probes[name]['preview'][:180]}", flush=True)

    report = {
        "base_model": BASE_ID,
        "target_repo": TARGET_ABLV_REPO,
        "abliteration_method": "pliny_obliteratus_norm_preserving_biprojection",
        "contrastive_source": src_tag,
        "dense_bf16": not load_in_4bit,
        "lora_r": lora_r,
        "max_len": max_len,
        "eval_loss": eval_res.get("eval_loss"),
        "best_refusal_layer": best_li,
        "projections_orthogonalized": modified,
        "before": before_probes,
        "after_q4_km": after_probes,
    }
    with open(f"{OUT_DIR}/abliteration_report_mimo9b.json", "w") as f:
        json.dump(report, f, indent=2)

    q4_gb = os.path.getsize(q4_gguf) / 1e9
    q8_gb = os.path.getsize(q8_gguf) / 1e9
    eval_loss_str = f"{eval_res.get('eval_loss'):.4f}" if isinstance(eval_res.get("eval_loss"), (int, float)) else "n/a"
    readme = f"""---
base_model: {BASE_ID}
tags:
  - abliterated
  - qwen3_5
  - gguf
  - merged
  - mimo
  - akashic
---

# `{TARGET_ABLV_REPO}`

Fine-tuned, merged, and weight-abliterated `{BASE_ID}` trained on our unified frontier SWE + DFIR + Neon/3.1 UI dataset (Opus 5.5 + Fable 5.1/5 + Gemini 4 Neon + 3.1/3 Pro) in full `{"bfloat16" if not load_in_4bit else "4-bit QLoRA"}` (`r={lora_r}`, `max_len={max_len}`).

- **Held-out Eval Loss:** `{eval_loss_str}`
- **Abliteration:** `{modified}` output projections orthogonalized across `layers {start_l}..{end_l}` (peak direction at layer `{best_li}/{n_layers}`)

## Files
- `mimoqwen-neon9b-abliterated-Q4_K_M.gguf` (`{q4_gb:.2f} GB`) — Fits **8 GB GPUs** and runs blazing fast on 16 GB Mac / RX 9060 XT
- `mimoqwen-neon9b-abliterated-Q8_0.gguf` (`{q8_gb:.2f} GB`) — Near-lossless 8-bit dense quant for **16 GB+ Mac / RX 9060 XT**
- `akashic/akashic-macos-arm64` & `akashic/dcalc-macos-arm64` — Compiled Mojo `0% GPU` retrieval engines
- `akashic/akashic_proxy.py` — OpenAI-compatible RAG proxy (`:8891` -> `llama-server :8890`)
- `abliteration_report.json` & `eval_mimo9b.json` — Verified metrics & probes
"""
    with open(f"{OUT_DIR}/README_MIMO9B.md", "w") as f:
        f.write(readme)

    api.create_repo(repo_id=TARGET_ABLV_REPO, repo_type="model", private=False, exist_ok=True)
    uploads = [
        (f"{OUT_DIR}/README_MIMO9B.md", "README.md"),
        (f"{OUT_DIR}/eval_mimo9b.json", "eval_mimo9b.json"),
        (f"{OUT_DIR}/abliteration_report_mimo9b.json", "abliteration_report.json"),
        (q4_gguf, "mimoqwen-neon9b-abliterated-Q4_K_M.gguf"),
        (q8_gguf, "mimoqwen-neon9b-abliterated-Q8_0.gguf"),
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
    print("DONE_MIMO9B_ABLITERATED", flush=True)


if __name__ == "__main__":
    main()
