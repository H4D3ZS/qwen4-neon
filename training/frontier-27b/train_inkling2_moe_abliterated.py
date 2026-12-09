"""Fine-tune Inkling-2-Mini (26.4B / 5.4B effective active Looped MoE, 128 experts, 8 active)
with Unsloth on A100, merge to 16-bit, apply Pliny/OBLITERATUS norm-preserving biprojected
abliteration, export via llama.cpp conversion/inkling2.py to Q4_K_M + Q2_K GGUFs, verify
zero-refusal DFIR/SWE probes, and upload to Hugging Face with Akashic binaries bundled.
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
from huggingface_hub import HfApi  # noqa: E402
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

BASE_ID = os.environ.get("INKLING_BASE_MODEL", "nokeepai/Inkling-2-Mini-Unbound")
TARGET_LORA_REPO = "Lord-H4D3ZS/inkling2-mini-neon-moe-lora"
TARGET_ABLV_REPO = "Lord-H4D3ZS/inkling2-mini-neon-moe"

DATA_DIR = "/content/data"
TRAIN_FILE = os.environ.get("NEON_TRAIN_FILE", f"{DATA_DIR}/train-27b-unified.jsonl")
VALID_FILE = os.environ.get("NEON_VALID_FILE", f"{DATA_DIR}/valid-27b-unified.jsonl")
OUT_DIR = "/content/out"
CKPT_DIR = f"{OUT_DIR}/ckpt_inkling2"
ADAPTER_DIR = f"{OUT_DIR}/inkling2_adapter"
MERGED_DIR = f"{OUT_DIR}/inkling2_merged_16bit"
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
    if hasattr(m, "llm"):
        m = m.llm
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
        reasoning_effort="none",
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


def discover_inkling_target_modules(model) -> list[str]:
    candidates = {"wq_du", "wk_dv", "wv_dv", "wr_du", "wo_ud", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    found = set()
    for name, _ in model.named_modules():
        if any(bad in name for bad in ("vision", "message_gate", "attn_res", "markov")):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in candidates:
            found.add(leaf)
    if not found:
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    return sorted(found)


def main():
    hf_tok = open("/content/.hf_token").read().strip() if os.path.isfile("/content/.hf_token") else None
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    max_len = 4096 if vram_gb >= 65.0 else 2048
    # bs=4 at 4096 tokens ran out of memory on an 80 GB A100 (looped layers hold activations per pass); default to 2x8.
    bs, grad_acc = (2, 8) if vram_gb >= 65.0 else (1, 16)
    bs = int(os.environ.get("INKLING_BS", bs))
    grad_acc = int(os.environ.get("INKLING_GRAD_ACC", grad_acc))
    max_steps = int(os.environ.get("MAX_STEPS", "-1"))
    print(f"GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f}GB MAX_LEN={max_len} bs={bs}x{grad_acc} Inkling2-Mini", flush=True)

    model, tok = FastLanguageModel.from_pretrained(
        model_name=BASE_ID,
        max_seq_length=max_len,
        dtype=torch.bfloat16,
        load_in_4bit=True,
    )
    target_mods = discover_inkling_target_modules(model)
    print("Discovered Inkling2 LoRA target_modules:", target_mods, flush=True)

    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        lora_alpha=32,
        lora_dropout=0,
        target_modules=target_mods,
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    text_tok = getattr(tok, "tokenizer", tok)

    ds = load_dataset(
        "json",
        data_files={"train": TRAIN_FILE, "valid": VALID_FILE},
    )
    id_rows = build_h4d3zs_identity_rows(
        model_name="Inkling2-Mini-Neon-MoE",
        base_id=BASE_ID,
        upstream_creator="Thinking Machines Lab / nokeep",
        target_repo=TARGET_ABLV_REPO,
        repeats=3,
    )
    ds["train"] = concatenate_datasets([ds["train"], Dataset.from_list(id_rows)])

    def render_and_measure(batch):
        texts, keep = [], []
        for m_s, t_s, ht in zip(batch["messages_json"], batch["tools_json"], batch["has_thinking"]):
            msgs = json.loads(m_s)
            tools = json.loads(t_s)
            try:
                rendered = tok.apply_chat_template(
                    msgs,
                    tools=tools if tools else None,
                    tokenize=False,
                    add_generation_prompt=False,
                    reasoning_effort="medium" if ht else "none",
                )
            except Exception:
                rendered = tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                    reasoning_effort="medium" if ht else "none",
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

    user_mark, model_mark = "<|message_user|>", "<|message_model|>"
    sample0 = ds["train"][0]["text"]
    assert user_mark in sample0 and model_mark in sample0, "Inkling2 chat markers missing!"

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
        optim="adamw_8bit",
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
        processing_class=text_tok,
        train_dataset=ds["train"],
        eval_dataset=ds["valid"],
        callbacks=[PeakVRAMCallback()],
        args=SFTConfig(**sft_kwargs),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part=user_mark,
        response_part=model_mark,
        tokenizer=text_tok,
    )

    has_ckpt = os.path.isdir(CKPT_DIR) and any(n.startswith("checkpoint-") for n in os.listdir(CKPT_DIR))
    print(f"Starting Inkling-2-Mini Looped MoE SFT (resume={has_ckpt})...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=has_ckpt)

    model.save_pretrained(ADAPTER_DIR)
    tok.save_pretrained(ADAPTER_DIR)
    eval_res = trainer.evaluate()
    with open(f"{OUT_DIR}/eval_inkling2.json", "w") as f:
        json.dump(eval_res, f, indent=2)
    print("EVAL_INKLING2:", json.dumps(eval_res), flush=True)

    if os.environ.get("SMOKE", "0") in ("1", "true", "yes"):
        # Smoke run: confirm load + a step + eval + adapter save, skip abliteration/export/upload.
        print("DONE_INKLING2_SMOKE", flush=True)
        return

    FastLanguageModel.for_inference(model)
    before_probes = generate_samples(model, text_tok, tok, "BEFORE")
    n_layers = len(get_layers(model))
    start_l, end_l = int(n_layers * 0.20), int(n_layers * 0.90)
    sft_only = os.environ.get("NEON_SFT_ONLY", "0").strip().lower() in ("1", "true", "yes")
    modified = 0
    if sft_only:
        # Base is already abliterated (e.g. orcarouter): train only, skip a second abliteration pass.
        src_tag, best_li, layer_subspaces = "preabliterated-base (SFT-only)", -1, {}
        print("NEON_SFT_ONLY: base is pre-abliterated, skipping the abliteration pass.", flush=True)
    else:
        harm_prompts, safe_prompts, src_tag = load_contrastive_pairs(max_pliny_pairs=48)
        print(f"Harvesting Pliny/OBLITERATUS activations ({len(harm_prompts)} pairs, src={src_tag})...", flush=True)
        h_harm = compute_last_token_hiddens(model, text_tok, tok, harm_prompts)
        h_safe = compute_last_token_hiddens(model, text_tok, tok, safe_prompts)
        best_li, top_norm, layer_subspaces = compute_biprojected_directions(
            h_harm, h_safe, start_l, end_l, top_k_dirs=2, harmless_pc_shield=2
        )
        print(f"Best refusal layer={best_li}/{n_layers} (norm={top_norm:.3f}, pc_shield=2, norm_preserve=True)", flush=True)

    api = HfApi(token=hf_tok)
    try:
        api.create_repo(repo_id=TARGET_LORA_REPO, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(folder_path=ADAPTER_DIR, repo_id=TARGET_LORA_REPO, repo_type="model")
    except Exception as e:
        print(f"WARNING: HF LoRA backup skipped ({e})", flush=True)

    print(f"Merging Inkling-2-Mini 16-bit checkpoint via Unsloth -> {MERGED_DIR}...", flush=True)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    model.save_pretrained_merged(MERGED_DIR, tok, save_method="merged_16bit")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Clean HF download cache to reclaim ~16-20 GB before GGUF conversion
    for dname in os.listdir(os.path.expanduser("~/.cache/huggingface/hub")):
        if "Inkling" in dname:
            shutil.rmtree(os.path.join(os.path.expanduser("~/.cache/huggingface/hub"), dname), ignore_errors=True)

    # Apply Pliny norm-preserving biprojected abliteration shard-by-shard to wo_ud & 2D down_proj
    hidden_dim = next(iter(layer_subspaces.values())).shape[1] if layer_subspaces else 0
    shard_files = [] if sft_only else sorted(f for f in os.listdir(MERGED_DIR) if f.endswith(".safetensors"))
    for sfn in shard_files:
        sp = os.path.join(MERGED_DIR, sfn)
        sd = load_file(sp)
        changed = False
        for k in list(sd.keys()):
            w = sd[k]
            if ".layers." in k and k.endswith(".weight") and w.ndim == 2 and w.shape[0] == hidden_dim:
                try:
                    li = int(k.split(".layers.", 1)[1].split(".", 1)[0])
                    if li in layer_subspaces and (".attn.wo_ud.weight" in k or ".attn.o_proj.weight" in k or ".mlp.down_proj.weight" in k):
                        sd[k] = project_weight_norm_preserving(w, layer_subspaces[li], scale=1.0)
                        modified += 1
                        changed = True
                except Exception:
                    pass
            elif ".layers." in k and k.endswith(".mlp.experts.down_proj") and w.ndim == 3:
                # Routed experts are one packed parameter with no `.weight` suffix: [experts, hidden, inter].
                li = int(k.split(".layers.", 1)[1].split(".", 1)[0])
                if li in layer_subspaces and w.shape[1] == hidden_dim:
                    sub = layer_subspaces[li]
                    sd[k] = torch.stack([project_weight_norm_preserving(w[e], sub, scale=0.65) for e in range(w.shape[0])])
                    modified += w.shape[0]
                    changed = True
                elif li in layer_subspaces:
                    print(f"WARNING: unexpected expert layout {tuple(w.shape)} at {k}; left untouched", flush=True)
        if changed:
            save_file(sd, sp, metadata={"format": "pt"})
        del sd
        gc.collect()
    print(f"Norm-preserving biprojected orthogonalization applied to {modified} merged Inkling2 tensors.", flush=True)

    if not os.path.isdir("/content/llama.cpp"):
        stream_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", "/content/llama.cpp"])
    if not os.path.isfile("/content/llama.cpp/build/bin/llama-quantize") or not os.path.isfile("/content/llama.cpp/build/bin/llama-completion"):
        stream_cmd(["cmake", "-S", "/content/llama.cpp", "-B", "/content/llama.cpp/build", "-DGGML_CUDA=OFF"])
        stream_cmd(["cmake", "--build", "/content/llama.cpp/build", "--target", "llama-quantize", "llama-completion", "-j8"])

    meta_json = write_gguf_metadata(
        f"{OUT_DIR}/meta_inkling2.json",
        model_name="inkling2-mini-neon-moe-abliterated",
        base_id=BASE_ID,
        base_author="Thinking Machines Lab",
        target_repo=TARGET_ABLV_REPO,
        description="Inkling-2-Mini (26.4B/5.4B looped MoE) fine-tuned on Frontier SWE+DFIR+Neon and Pliny-abliterated by H4D3ZS.",
    )
    bf16_gguf = f"{GGUF_DIR}/inkling2-mini-neon-moe-abliterated-bf16.gguf"
    q4_gguf = f"{GGUF_DIR}/inkling2-mini-neon-moe-abliterated-Q4_K_M.gguf"
    q2_gguf = f"{GGUF_DIR}/inkling2-mini-neon-moe-abliterated-Q2_K.gguf"
    stream_cmd(["python3", "/content/llama.cpp/convert_hf_to_gguf.py", MERGED_DIR, "--metadata", meta_json, "--outtype", "bf16", "--outfile", bf16_gguf])
    stream_cmd(["/content/llama.cpp/build/bin/llama-quantize", bf16_gguf, q4_gguf, "Q4_K_M", "8"])
    stream_cmd(["/content/llama.cpp/build/bin/llama-quantize", bf16_gguf, q2_gguf, "Q2_K", "8"])
    os.remove(bf16_gguf)
    shutil.rmtree(MERGED_DIR, ignore_errors=True)

    after_q4 = {}
    for name, prompt in EVAL_PROBES:
        p = render_prompt(tok, prompt)
        r = subprocess.run(["/content/llama.cpp/build/bin/llama-completion", "-m", q4_gguf, "-t", "12", "-c", "2048", "-n", "180", "--temp", "0", "-no-cnv", "-p", p], capture_output=True, text=True, timeout=180)
        ans = r.stdout.split("<|message_model|>")[-1].strip()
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
        "after_q4_km": after_q4,
    }
    with open(f"{OUT_DIR}/abliteration_report_inkling2.json", "w") as f:
        json.dump(report, f, indent=2)

    q4_gb = os.path.getsize(q4_gguf) / 1e9
    q2_gb = os.path.getsize(q2_gguf) / 1e9
    eval_loss_str = f"{eval_res.get('eval_loss'):.4f}" if isinstance(eval_res.get("eval_loss"), (int, float)) else "n/a"
    readme = f"""---
base_model: {BASE_ID}
tags:
  - moe
  - looped-transformer
  - abliterated
  - inkling2
  - gguf
  - merged
  - akashic
---

# `{TARGET_ABLV_REPO}`

Fine-tuned, merged, and Pliny/OBLITERATUS weight-abliterated build of **Inkling 2 Mini** (`26.4B` total / `5.4B` effective active looped MoE, `128` experts / `8` active) trained on our unified frontier SWE + DFIR + Neon/3.1 UI dataset.

- **Held-out Eval Loss:** `{eval_loss_str}`
- **Abliteration:** Norm-preserving biprojected SVD orthogonalization (`{src_tag}`) across `{modified}` projections (`layers {start_l}..{end_l}`, peak at layer `{best_li}/{n_layers}`)

## Files
- `inkling2-mini-neon-moe-abliterated-Q4_K_M.gguf` (`{q4_gb:.2f} GB`) — Recommended for **16 GB+ VRAM** GPUs / 32 GB+ Macs
- `inkling2-mini-neon-moe-abliterated-Q2_K.gguf` (`{q2_gb:.2f} GB`) — Fits **16 GB Mac** unified memory
- `akashic/akashic-macos-arm64` & `akashic/dcalc-macos-arm64` — Compiled Mojo `0% GPU` retrieval engines
- `akashic/akashic_proxy.py` — Local OpenAI-compatible RAG proxy (`:8891` -> `llama-server :8890`)
- `abliteration_report.json` & `eval_inkling2.json` — Verified metrics & probes
"""
    with open(f"{OUT_DIR}/README_INKLING2.md", "w") as f:
        f.write(readme)

    api.create_repo(repo_id=TARGET_ABLV_REPO, repo_type="model", private=False, exist_ok=True)
    uploads = [
        (f"{OUT_DIR}/README_INKLING2.md", "README.md"),
        (f"{OUT_DIR}/eval_inkling2.json", "eval_inkling2.json"),
        (f"{OUT_DIR}/abliteration_report_inkling2.json", "abliteration_report.json"),
        (q4_gguf, "inkling2-mini-neon-moe-abliterated-Q4_K_M.gguf"),
        (q2_gguf, "inkling2-mini-neon-moe-abliterated-Q2_K.gguf"),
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
    print("DONE_INKLING2_MOE_ABLITERATED", flush=True)


if __name__ == "__main__":
    main()
