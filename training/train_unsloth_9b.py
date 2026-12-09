#!/usr/bin/env python3
"""
Daedalus Studio — 9B Frontier Distillation Trainer (Unsloth QLoRA + GGUF Export)

Trains Qwen3.5-9B / Qwen2.5-Coder-7B / MiMo-9B on compiler-verified Daedalus SFT
(+ optional DPO preference pairs) exported by `cargo run -p harness-cli -- distill export`.

Usage (Colab A100/L4, Linux CUDA, or Unsloth Studio Python env):
  pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" trl datasets
  python training/train_unsloth_9b.py \
      --base-model unsloth/Qwen3.5-9B \
      --sft-data training/out/daedalus_9b_sft.jsonl \
      --dpo-data training/out/daedalus_9b_dpo.jsonl \
      --output-dir training/out/daedalus-qwen9b-stitch \
      --export-gguf q4_k_m
"""

from __future__ import annotations

import argparse
from pathlib import Path


# Student bases checked on Hugging Face (licence and parameter count) on 2026-11-25.
STUDENTS = {
    "qwen": "unsloth/Qwen3.5-9B",
    "mimo": "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
    "omnicoder": "Tesslate/OmniCoder-9B",
    "gemma": "google/gemma-4-12B-it",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune a 9B coder on Daedalus Stitch + Anti-Slop SFT/DPO")
    p.add_argument(
        "--student",
        choices=sorted(STUDENTS),
        default="qwen",
        help="Student preset: qwen (Qwen3.5-9B, Apache-2.0), mimo (Xiaomi MiMo-V2.6 distilled into Qwen3.5-9B, MIT), "
        "omnicoder (Qwen3.5-9B tuned on agentic coding traces, Apache-2.0), gemma (Gemma 4 12B, Apache-2.0)",
    )
    p.add_argument("--base-model", default="", help="Explicit HF or Unsloth model ID; overrides --student")
    p.add_argument("--sft-data", default="training/out/daedalus_9b_sft.jsonl", help="ChatML JSONL from harness-cli distill")
    p.add_argument("--dpo-data", default="", help="Optional DPO JSONL (prompt/chosen/rejected) for post-SFT alignment")
    p.add_argument("--output-dir", default="training/out/daedalus-9b-lora", help="Checkpoint & GGUF output directory")
    p.add_argument("--max-seq-length", type=int, default=16384, help="Sequence length (16384 covers multi-file Stitch apps)")
    p.add_argument("--lora-rank", type=int, default=32, help="LoRA rank (32 balances UI nuance & generalization on 9B)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--export-gguf", default="q4_k_m", help="GGUF quant to export for 16GB Mac mini (q4_k_m, q3_k_m, q8_0, none)")
    args = p.parse_args()
    if not args.base_model:
        args.base_model = STUDENTS[args.student]
    return args


def main() -> None:
    args = parse_args()
    sft_path = Path(args.sft_data)
    if not sft_path.exists():
        raise SystemExit(
            f"Missing {sft_path}. Run `cargo run -p harness-cli -- distill export` first."
        )

    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only

    print(f"[1/4] Loading base model: {args.base_model} (max_seq_length={args.max_seq_length})")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    raw_ds = load_dataset("json", data_files=str(sft_path), split="train")

    def format_chat(batch: dict) -> dict:
        texts = [
            tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
            )
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    sft_ds = raw_ds.map(format_chat, batched=True, remove_columns=raw_ds.column_names)
    print(f"[2/4] Loaded {len(sft_ds)} compiler-verified SFT trajectories")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=sft_ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,
        args=SFTConfig(
            output_dir=args.output_dir,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            warmup_ratio=0.06,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=3407,
        ),
    )

    # Mask loss on system + user turns so 100% of 9B LoRA capacity learns clean ```file:... generation
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    trainer.train()

    # Optional Stage 2: DPO Anti-Slop & Zero-Compile-Error Alignment
    if args.dpo_data and Path(args.dpo_data).exists():
        print(f"[3/4] Running DPO preference stage on {args.dpo_data}")
        FastLanguageModel.for_training(model)
        dpo_ds = load_dataset("json", data_files=args.dpo_data, split="train")
        dpo_trainer = DPOTrainer(
            model=model,
            ref_model=None,
            tokenizer=tokenizer,
            train_dataset=dpo_ds,
            args=DPOConfig(
                output_dir=f"{args.output_dir}-dpo",
                per_device_train_batch_size=1,
                gradient_accumulation_steps=4,
                num_train_epochs=1,
                learning_rate=5e-6,
                beta=0.1,
                fp16=not is_bfloat16_supported(),
                bf16=is_bfloat16_supported(),
                optim="adamw_8bit",
            ),
        )
        dpo_trainer.train()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir / "lora_adapter"))
    tokenizer.save_pretrained(str(out_dir / "lora_adapter"))

    if args.export_gguf.lower() != "none":
        gguf_dir = out_dir / "gguf"
        print(f"[4/4] Exporting merged GGUF ({args.export_gguf}) -> {gguf_dir}")
        model.save_pretrained_gguf(
            str(gguf_dir),
            tokenizer,
            quantization_method=args.export_gguf,
        )
        print(f"Done! Load {gguf_dir} in Unsloth Studio on http://localhost:8888/v1.")


if __name__ == "__main__":
    main()
