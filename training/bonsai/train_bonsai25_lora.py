#!/usr/bin/env python3
"""Train a LoRA on the unpacked Ternary Bonsai 2.5 27B weights (see unpack_bonsai25.py).

The base weights stay frozen and ternary. The adapter is saved separately and converted to a GGUF LoRA, to be
loaded next to the packed Bonsai GGUF with `llama-server --lora`, so nothing has to be rounded back to ternary.

Runs as a standalone process on an 80 GB GPU:
    python3 train_bonsai25_lora.py > /content/logs/bonsai25.log 2>&1

Environment: BONSAI_BASE, BONSAI_TRAIN_FILE, BONSAI_VALID_FILE, BONSAI_MAX_ROWS, BONSAI_MAX_STEPS,
BONSAI_BS, BONSAI_GRAD_ACC, BONSAI_MAX_LEN.
"""
import json
import os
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

BASE = os.environ.get("BONSAI_BASE", "/content/bonsai25_fp16")
TRAIN_FILE = os.environ.get("BONSAI_TRAIN_FILE", "/content/data/train-ui-swe-unified.jsonl")
VALID_FILE = os.environ.get("BONSAI_VALID_FILE", "/content/data/valid-ui-swe-unified.jsonl")
OUT_DIR = "/content/out/bonsai25"
CKPT_DIR = f"{OUT_DIR}/checkpoints"
ADAPTER_DIR = f"{OUT_DIR}/adapter"
GGUF_OUT = f"{OUT_DIR}/bonsai25-neon-lora.gguf"
MAX_LEN = int(os.environ.get("BONSAI_MAX_LEN", "4096"))
MAX_ROWS = int(os.environ.get("BONSAI_MAX_ROWS", "0"))
MAX_STEPS = int(os.environ.get("BONSAI_MAX_STEPS", "-1"))
BS = int(os.environ.get("BONSAI_BS", "2"))
GRAD_ACC = int(os.environ.get("BONSAI_GRAD_ACC", "8"))


class PeakVRAMCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in (1, 5, 10, 25, 100):
            print(
                f"[VRAM step {state.global_step}] allocated={torch.cuda.memory_allocated() / 1e9:.2f} GB "
                f"peak={torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )


def main():
    os.makedirs(CKPT_DIR, exist_ok=True)
    print(f"BASE={BASE} MAX_LEN={MAX_LEN} bs={BS}x{GRAD_ACC} MAX_ROWS={MAX_ROWS or 'all'}", flush=True)
    model, tok = FastLanguageModel.from_pretrained(model_name=BASE, max_seq_length=MAX_LEN, dtype=torch.bfloat16, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        lora_alpha=32,
        lora_dropout=0,
        # Three quarters of the layers use linear attention, so its projections are targeted as well.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    model.print_trainable_parameters()
    text_tok = getattr(tok, "tokenizer", tok)

    ds = load_dataset("json", data_files={"train": TRAIN_FILE, "valid": VALID_FILE})
    if MAX_ROWS and len(ds["train"]) > MAX_ROWS:
        ds["train"] = ds["train"].shuffle(seed=3407).select(range(MAX_ROWS))

    def render_and_measure(batch):
        texts, keep = [], []
        for m_s, t_s, ht in zip(batch["messages_json"], batch["tools_json"], batch["has_thinking"]):
            tools = json.loads(t_s)
            rendered = tok.apply_chat_template(
                json.loads(m_s),
                tools=tools if tools else None,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=bool(ht),
            )
            texts.append(rendered)
            keep.append(len(text_tok.encode(rendered, add_special_tokens=False)) <= MAX_LEN)
        return {"text": texts, "keep": keep}

    cols = ds["train"].column_names
    ds = ds.map(render_and_measure, batched=True, batch_size=64, remove_columns=[c for c in cols if c != "source"])
    for split in ("train", "valid"):
        before = len(ds[split])
        ds[split] = ds[split].filter(lambda r: r["keep"])
        print(f"{split}: kept {len(ds[split])}/{before} rows (<= {MAX_LEN} tokens)", flush=True)

    user_mark, asst_mark = "<|im_start|>user\n", "<|im_start|>assistant\n"
    sample = ds["train"][0]["text"]
    assert user_mark in sample and asst_mark in sample, "chat template markers not found"

    config = dict(
        dataset_text_field="text",
        max_length=MAX_LEN,
        packing=False,
        train_sampling_strategy="group_by_length",
        per_device_train_batch_size=BS,
        gradient_accumulation_steps=GRAD_ACC,
        num_train_epochs=1,
        learning_rate=8e-5,
        lr_scheduler_type="cosine",
        warmup_steps=25,
        optim="adamw_8bit",
        weight_decay=0.01,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        output_dir=CKPT_DIR,
        report_to="none",
        seed=3407,
    )
    if MAX_STEPS > 0:
        config["max_steps"] = MAX_STEPS
    trainer = SFTTrainer(
        model=model,
        processing_class=text_tok,
        train_dataset=ds["train"],
        eval_dataset=ds["valid"],
        callbacks=[PeakVRAMCallback()],
        args=SFTConfig(**config),
    )
    trainer = train_on_responses_only(trainer, instruction_part=user_mark, response_part=asst_mark, tokenizer=text_tok)

    has_ckpt = any(n.startswith("checkpoint-") for n in os.listdir(CKPT_DIR))
    print(f"Starting Bonsai 2.5 LoRA training (resume={has_ckpt})...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=has_ckpt)

    model.save_pretrained(ADAPTER_DIR)
    tok.save_pretrained(ADAPTER_DIR)
    evaluation = trainer.evaluate()
    with open(f"{OUT_DIR}/eval_bonsai25.json", "w") as handle:
        json.dump(evaluation, handle, indent=2)
    print("EVAL_BONSAI25:", json.dumps(evaluation), flush=True)

    FastLanguageModel.for_inference(model)
    samples = []
    for tag, prompt in [
        ("ui", "Build an accessible React pricing card with three tiers using Tailwind v4 semantic tokens, a highlighted recommended tier, and keyboard-focus styles."),
        ("engineering", "Design a small job queue in Rust with retries and exponential backoff. Show the core types and the worker loop."),
    ]:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = text_tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=500, do_sample=False)
        samples.append(f"=== {tag} ===\n{text_tok.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)}\n")
    with open(f"{OUT_DIR}/samples_bonsai25.txt", "w") as handle:
        handle.write("\n".join(samples))

    # The adapter's base_model path is a local folder; point the card and config at the public base instead.
    for name in ("README.md", "adapter_config.json"):
        path = os.path.join(ADAPTER_DIR, name)
        if os.path.isfile(path):
            with open(path) as handle:
                content = handle.read()
            with open(path, "w") as handle:
                handle.write(content.replace(BASE, "Qwen/Qwen3.8-27B"))
    try:
        if not os.path.isdir("/content/llama.cpp"):
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", "/content/llama.cpp"], check=True)
        subprocess.run(
            ["python3", "/content/llama.cpp/convert_lora_to_gguf.py", "--base", BASE, "--outtype", "f16", "--outfile", GGUF_OUT, ADAPTER_DIR],
            check=True,
        )
        print("Saved GGUF adapter:", GGUF_OUT, flush=True)
    except Exception as error:
        print(f"WARNING: GGUF conversion failed ({error}); PEFT adapter is at {ADAPTER_DIR}", flush=True)
    print("DONE_BONSAI25_LORA", flush=True)


if __name__ == "__main__":
    main()
