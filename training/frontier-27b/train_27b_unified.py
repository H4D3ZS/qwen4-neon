"""Unified QLoRA Fine-Tune of Qwen3.8-27B (Opus 5.5 + Fable 5.1/5 + Gemini 4 Neon + 3.1/3 Pro).

Designed to run INSIDE an active Colab Jupyter kernel (`colab exec --timeout 0 -f ...`)
so Colab never treats the VM as idle even if the browser is closed, with checkpoints saved
to Google Drive (/content/drive/MyDrive/qwen27b/ckpt) when mounted.
"""
import json
import os
import shutil
import subprocess

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

import unsloth  # noqa: E402,F401  (must be imported before trl/transformers/peft)
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import TrainerCallback  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.chat_templates import train_on_responses_only  # noqa: E402


class PeakVRAMCallback(TrainerCallback):
    def __init__(self, log_path=None):
        self.log_path = log_path

    def _write_drive_log(self, line):
        if not self.log_path:
            return
        try:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(line.rstrip() + "\n")
                f.flush()
        except Exception:
            pass

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in (1, 10, 25, 101, 105) and torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 1e9
            peak = torch.cuda.max_memory_allocated() / 1e9
            msg = f"[VRAM step {state.global_step}] allocated={alloc:.2f} GB peak={peak:.2f} GB"
            print(msg, flush=True)
            self._write_drive_log(msg)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self._write_drive_log(f"[step {state.global_step}] {json.dumps(logs)}")

DRIVE_DIR = "/content/drive/MyDrive/qwen27b"
USE_DRIVE = os.path.isdir("/content/drive/MyDrive")
DATA_DIR = "/content/data" if os.path.isfile("/content/data/train-27b-unified.jsonl") else DRIVE_DIR
OUT_DIR = "/content/out"
CKPT_DIR = f"{DRIVE_DIR}/ckpt_unified" if USE_DRIVE else f"{OUT_DIR}/ckpt_unified"
ADAPTER_DIR = f"{OUT_DIR}/adapter_unified"
GGUF_OUT = f"{OUT_DIR}/qwen27b-unified-lora.gguf"
MAX_LEN = 4096

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)


def main():
    vram_gb = 0.0
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1e9
        print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)", flush=True)
    free_disk_gb = shutil.disk_usage("/content").free / 1e9
    print(f"USE_DRIVE={USE_DRIVE} DATA_DIR={DATA_DIR} CKPT_DIR={CKPT_DIR} FREE_DISK={free_disk_gb:.1f} GB", flush=True)

    override = os.environ.get("USE_BF16", "").strip().lower()
    if override in ("1", "true", "yes"):
        use_bf16 = True
    elif override in ("0", "false", "no"):
        use_bf16 = False
    else:
        use_bf16 = vram_gb >= 85.0 and free_disk_gb >= 85.0

    if use_bf16:
        mode = "FULL_BF16_DENSE"
        model_name = "Qwen/Qwen3.8-27B"
        load_in_4bit = False
        dtype = torch.bfloat16
        # 80 GB cards (A100-80GB reports ~85.1 GB): bs=1 peaked at 57.91/79.25 GB, so bs=2 uses the ~21 GB headroom
        bs, grad_acc = (2, 8) if vram_gb >= 80.0 else (1, 16)
    else:
        mode = "QLORA_4BIT_DENSE"
        model_name = "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"
        load_in_4bit = True
        dtype = None
        bs, grad_acc = (4, 4) if vram_gb >= 65.0 else (2, 8)
    print(
        f"MODE={mode} MODEL={model_name} VRAM={vram_gb:.1f}GB FREE_DISK={free_disk_gb:.1f}GB "
        f"per_device_train_batch_size={bs} gradient_accumulation_steps={grad_acc}",
        flush=True,
    )

    model, tok = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=MAX_LEN,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        lora_alpha=32,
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
                reasoning_effort="medium",
            )
            n_tok = len(text_tok.encode(rendered, add_special_tokens=False))
            texts.append(rendered)
            keep.append(n_tok <= MAX_LEN)
        return {"text": texts, "keep": keep}

    cols = ds["train"].column_names
    ds = ds.map(render_and_measure, batched=True, batch_size=64, remove_columns=[c for c in cols if c not in ("source", "has_thinking")])
    for sname in ("train", "valid"):
        before = len(ds[sname])
        ds[sname] = ds[sname].filter(lambda r: r["keep"])
        print(f"{sname}: kept {len(ds[sname])}/{before} rows (dropped {before - len(ds[sname])} > {MAX_LEN} tokens)", flush=True)

    user_mark, asst_mark = "<|im_start|>user\n", "<|im_start|>assistant\n"
    sample0 = ds["train"][0]["text"]
    assert user_mark in sample0 and asst_mark in sample0, "Chat template markers mismatch!"

    drive_log = f"{DRIVE_DIR}/train_unified.log" if USE_DRIVE else None
    trainer = SFTTrainer(
        model=model,
        processing_class=text_tok,
        train_dataset=ds["train"],
        eval_dataset=ds["valid"],
        callbacks=[PeakVRAMCallback(log_path=drive_log)],
        args=SFTConfig(
            dataset_text_field="text",
            max_length=MAX_LEN,
            packing=False,
            train_sampling_strategy="group_by_length",
            per_device_train_batch_size=bs,
            gradient_accumulation_steps=grad_acc,
            num_train_epochs=1,
            learning_rate=8e-5,
            lr_scheduler_type="cosine",
            warmup_steps=25,
            optim="adamw_8bit",
            weight_decay=0.01,
            bf16=True,
            logging_steps=5,
            eval_strategy="steps",
            eval_steps=400,
            save_strategy="steps",
            save_steps=25,
            save_total_limit=3,
            output_dir=CKPT_DIR,
            report_to="none",
            seed=3407,
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part=user_mark,
        response_part=asst_mark,
        tokenizer=text_tok,
    )

    has_ckpt = os.path.isdir(CKPT_DIR) and any(n.startswith("checkpoint-") for n in os.listdir(CKPT_DIR))
    print(f"Starting unified training (resume_from_checkpoint={has_ckpt})...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=has_ckpt)

    model.save_pretrained(ADAPTER_DIR)
    tok.save_pretrained(ADAPTER_DIR)
    eval_res = trainer.evaluate()
    with open(f"{OUT_DIR}/eval_unified.json", "w") as f:
        json.dump(eval_res, f, indent=2)
    print("EVAL_UNIFIED:", json.dumps(eval_res), flush=True)

    # 3 Sanity Generations: Tailwind v4 UI, Rust security path confinement, Linux DFIR
    FastLanguageModel.for_inference(model)
    prompts = [
        ("ui_design", "Build a React StatusCard component using Tailwind v4 semantic tokens (bg-surface, text-ink-primary, border-line-subtle) and tabular-nums without raw color scales."),
        ("rust_security", "In Rust, write a helper that validates a relative path under a canonical workspace root to block traversal and symlink escapes."),
        ("dfir_linux", "List exact read-only Linux commands to triage suspected memfd_create fileless execution and LD_PRELOAD hooks without rebooting."),
    ]
    sanity = []
    for tag, prompt in prompts:
        p_txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = text_tok(p_txt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=512, temperature=0.2, do_sample=True)
        ans = text_tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        sanity.append(f"=== {tag} ===\n{ans}\n")
    with open(f"{OUT_DIR}/sanity_unified.txt", "w") as f:
        f.write("\n".join(sanity))

    try:
        if not os.path.isdir("/content/llama.cpp"):
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", "/content/llama.cpp"], check=True)
        subprocess.run(["pip", "install", "-q", "-r", "/content/llama.cpp/requirements/requirements-convert_lora_to_gguf.txt"], check=False)
        subprocess.run(
            ["python3", "/content/llama.cpp/convert_lora_to_gguf.py", "--base-model-id", "Qwen/Qwen3.8-27B", "--outtype", "f16", "--outfile", GGUF_OUT, ADAPTER_DIR],
            check=True,
        )
        print("Saved GGUF adapter:", GGUF_OUT, flush=True)
    except Exception as e:
        print(f"WARNING: GGUF conversion failed ({e}); PEFT adapter saved at {ADAPTER_DIR}", flush=True)

    if USE_DRIVE:
        os.makedirs(DRIVE_DIR, exist_ok=True)
        d_ad = f"{DRIVE_DIR}/adapter_unified"
        if os.path.isdir(d_ad):
            shutil.rmtree(d_ad)
        shutil.copytree(ADAPTER_DIR, d_ad)
        for fn in ("qwen27b-unified-lora.gguf", "eval_unified.json", "sanity_unified.txt"):
            src = f"{OUT_DIR}/{fn}"
            if os.path.isfile(src):
                shutil.copy2(src, f"{DRIVE_DIR}/{fn}")
        print(f"Mirrored all outputs to {DRIVE_DIR}", flush=True)

    print("DONE_UNIFIED", flush=True)


if __name__ == "__main__":
    main()
