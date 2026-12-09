"""Stage-2 Continued QLoRA of Qwen3.8-27B on Gemini 4 Neon Gold + Gemini 3.1/3 Pro.

Layers Gemini Neon UI design, clean architecture coding, refusal-free DFIR/security,
and honest research evaluation on top of the Stage-1 adapter (/content/out/adapter),
or trains fresh if Stage-1 adapter is not present.

Run on Colab A100 after Stage-1 completes:
  nohup python3 -u /content/train_27b_stage2_neon.py > /content/train_neon.log 2>&1 < /dev/null &
"""
import json
import os
import subprocess

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from peft import PeftModel  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.chat_templates import train_on_responses_only  # noqa: E402

DATA_DIR = "/content/data"
STAGE1_ADAPTER = "/content/out/adapter"
OUT_DIR = "/content/out"
CKPT_DIR = f"{OUT_DIR}/ckpt_neon"
ADAPTER_OUT = f"{OUT_DIR}/adapter-neon"
GGUF_OUT = f"{OUT_DIR}/qwen27b-neon-lora.gguf"
MAX_LEN = 4096

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)


def main():
    model, tok = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen3.8-27B-unsloth-bnb-4bit",
        max_seq_length=MAX_LEN,
        load_in_4bit=True,
    )
    if os.path.isfile(os.path.join(STAGE1_ADAPTER, "adapter_config.json")):
        print(f"Loading Stage-1 LoRA adapter for continued training: {STAGE1_ADAPTER}", flush=True)
        model = PeftModel.from_pretrained(model, STAGE1_ADAPTER, is_trainable=True)
        FastLanguageModel.for_training(model)
    else:
        print("Stage-1 adapter not found; initializing fresh r=32 LoRA.", flush=True)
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
        data_files={"train": f"{DATA_DIR}/train-27b-neon.jsonl", "valid": f"{DATA_DIR}/valid-27b-neon.jsonl"},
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
        print(f"{sname}: kept {len(ds[sname])}/{before} rows", flush=True)

    user_mark, asst_mark = "<|im_start|>user\n", "<|im_start|>assistant\n"
    assert user_mark in ds["train"][0]["text"] and asst_mark in ds["train"][0]["text"]

    trainer = SFTTrainer(
        model=model,
        processing_class=text_tok,
        train_dataset=ds["train"],
        eval_dataset=ds["valid"],
        args=SFTConfig(
            dataset_text_field="text",
            max_length=MAX_LEN,
            packing=False,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            num_train_epochs=1,
            learning_rate=3e-5,
            lr_scheduler_type="cosine",
            warmup_steps=15,
            optim="adamw_8bit",
            weight_decay=0.01,
            bf16=True,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=50,
            save_strategy="steps",
            save_steps=50,
            save_total_limit=2,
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
    trainer.train(resume_from_checkpoint=has_ckpt)

    model.save_pretrained(ADAPTER_OUT)
    tok.save_pretrained(ADAPTER_OUT)
    eval_res = trainer.evaluate()
    with open(f"{OUT_DIR}/eval_neon.json", "w") as f:
        json.dump(eval_res, f, indent=2)
    print("EVAL_NEON:", json.dumps(eval_res), flush=True)

    # Sanity prompts: coding, Tailwind v4 UI design, DFIR triage
    FastLanguageModel.for_inference(model)
    prompts = [
        ("ui_design", "Build a React StatusCard using Tailwind v4 semantic tokens (bg-surface, text-ink-primary, border-line-subtle) and tabular-nums without raw color scales."),
        ("rust_code", "In Rust, write a helper that validates a relative path under a canonical workspace root to block traversal and symlink escapes."),
        ("dfir", "List exact read-only Linux commands to triage suspected memfd_create fileless execution without rebooting."),
    ]
    sanity = []
    for tag, prompt in prompts:
        p_txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = text_tok(p_txt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=512, temperature=0.2, do_sample=True)
        ans = text_tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        sanity.append(f"=== {tag} ===\n{ans}\n")
    with open(f"{OUT_DIR}/sanity_neon.txt", "w") as f:
        f.write("\n".join(sanity))

    try:
        if not os.path.isdir("/content/llama.cpp"):
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", "/content/llama.cpp"], check=True)
        subprocess.run(["pip", "install", "-q", "-r", "/content/llama.cpp/requirements/requirements-convert_lora_to_gguf.txt"], check=False)
        subprocess.run(
            ["python3", "/content/llama.cpp/convert_lora_to_gguf.py", "--base-model-id", "Qwen/Qwen3.8-27B", "--outtype", "f16", "--outfile", GGUF_OUT, ADAPTER_OUT],
            check=True,
        )
        print("Saved Stage-2 GGUF adapter:", GGUF_OUT, flush=True)
    except Exception as e:
        print(f"WARNING: GGUF conversion failed ({e}); PEFT adapter saved at {ADAPTER_OUT}", flush=True)

    print("DONE_STAGE2_NEON", flush=True)


if __name__ == "__main__":
    main()
