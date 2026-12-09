#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import unsloth  # noqa: E402,F401
import torch  # noqa: E402
from datasets import Dataset, concatenate_datasets, load_dataset  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402
from transformers import TrainerCallback  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.chat_templates import train_on_responses_only  # noqa: E402

BASE_ID = "Qwen/Qwen3.6-35B-A3B"
TEACHER_ID = "Lord-H4D3ZS/qwen-neon"
TARGET_LORA_REPO = "Lord-H4D3ZS/qwen4-neon-moe-lora"


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BF16 LoRA Neon distillation into the Qwen3.6-35B-A3B MoE")
    parser.add_argument("--base-model", default=BASE_ID)
    parser.add_argument(
        "--modelscope",
        action="store_true",
        default=env_flag("NEON_MODELSCOPE"),
        help="Download the base model from ModelScope",
    )
    parser.add_argument("--modelscope-endpoint", default="https://modelscope.ai")
    parser.add_argument("--modelscope-token-file", default="/content/.ms_token")
    parser.add_argument("--modelscope-dir", default="/content/modelscope/Qwen3.6-35B-A3B")
    parser.add_argument("--data-dir", default="/content/data")
    parser.add_argument("--train-file", default="train-neon-distilled.jsonl")
    parser.add_argument("--valid-file", default="valid-neon-distilled.jsonl")
    parser.add_argument("--output-dir", default="/content/out/qwen4-neon")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=int(os.environ.get("NEON_MAX_STEPS", "-1")))
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument(
        "--merge",
        action="store_true",
        default=env_flag("NEON_MERGE"),
        help="Also save a clean merged BF16 checkpoint",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        default=env_flag("NEON_UPLOAD"),
        help="Upload the clean adapter to the public LoRA repository",
    )
    # colab exec runs this file inside a Jupyter kernel, whose own argv must be ignored.
    return parser.parse_known_args()[0]


class PeakVRAMCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in (1, 5, 10, 25) and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"[VRAM step {state.global_step}] allocated={allocated:.2f} GB peak={peak:.2f} GB", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_base_model(args: argparse.Namespace) -> str:
    if not args.modelscope:
        return args.base_model
    from modelscope import snapshot_download

    token_path = Path(args.modelscope_token_file)
    token = token_path.read_text().strip() if token_path.is_file() else None
    print(f"Downloading {args.base_model} from {args.modelscope_endpoint}", flush=True)
    return snapshot_download(
        model_id=args.base_model,
        endpoint=args.modelscope_endpoint,
        token=token,
        local_dir=args.modelscope_dir,
    )


def latest_checkpoint(path: Path) -> str | bool:
    candidates = []
    if path.is_dir():
        for child in path.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-") and (child / "trainer_state.json").is_file():
                try:
                    candidates.append((int(child.name.rsplit("-", 1)[1]), child))
                except ValueError:
                    pass
    return str(max(candidates)[1]) if candidates else False


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Qwen4-Neon BF16 MoE training requires a CUDA GPU")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if vram_gb < 70.0:
        raise SystemExit(f"BF16 MoE LoRA needs approximately 74 GB VRAM; detected {vram_gb:.1f} GB")

    data_dir = Path(args.data_dir)
    train_path = data_dir / args.train_file
    valid_path = data_dir / args.valid_file
    for path in (train_path, valid_path):
        if not path.is_file():
            raise SystemExit(f"Missing dataset: {path}")

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    adapter_dir = output_dir / "adapter"
    merged_dir = output_dir / "merged_clean_bf16"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f}GB "
        f"BASE={args.base_model} MAX_LEN={args.max_seq_length} LORA_R={args.lora_rank}",
        flush=True,
    )
    base_model_path = resolve_base_model(args)
    model, processor = FastLanguageModel.from_pretrained(
        model_name=base_model_path,
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        fast_inference=False,
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.0,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "out_proj",
        ],
        use_gradient_checkpointing=True,
        random_state=3407,
        bias="none",
    )
    model.print_trainable_parameters()
    text_config = getattr(model.config, "text_config", model.config)
    print(
        f"MoE experts={getattr(text_config, 'num_experts', '?')} "
        f"active={getattr(text_config, 'num_experts_per_tok', '?')} "
        f"layers={getattr(text_config, 'num_hidden_layers', '?')} routers=frozen routed_experts=frozen",
        flush=True,
    )

    dataset = load_dataset("json", data_files={"train": str(train_path), "valid": str(valid_path)})
    required = {"messages_json", "tools_json", "source", "has_thinking"}
    for split in ("train", "valid"):
        missing = required - set(dataset[split].column_names)
        if missing:
            raise SystemExit(f"{split} is missing normalized columns: {sorted(missing)}")

    def render_and_measure(batch):
        texts, keep = [], []
        for messages_json, tools_json, has_thinking in zip(
            batch["messages_json"], batch["tools_json"], batch["has_thinking"]
        ):
            messages = json.loads(messages_json)
            tools = json.loads(tools_json)
            rendered = processor.apply_chat_template(
                messages,
                tools=tools or None,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=bool(has_thinking),
                preserve_thinking=True,
            )
            token_count = len(tokenizer.encode(rendered, add_special_tokens=False))
            texts.append(rendered)
            keep.append(token_count <= args.max_seq_length)
        return {"text": texts, "keep": keep}

    original_columns = dataset["train"].column_names
    dataset = dataset.map(
        render_and_measure,
        batched=True,
        batch_size=16,
        remove_columns=[column for column in original_columns if column != "source"],
    )
    for split in ("train", "valid"):
        before = len(dataset[split])
        dataset[split] = dataset[split].filter(lambda row: row["keep"])
        print(f"{split}: kept {len(dataset[split])}/{before} rows <= {args.max_seq_length} tokens", flush=True)
        if len(dataset[split]) == 0:
            raise SystemExit(f"{split} has no rows after sequence-length filtering")

    sample = dataset["train"][0]["text"]
    if "<|im_start|>user\n" not in sample or "<|im_start|>assistant\n" not in sample:
        raise SystemExit("Qwen chat markers were not produced by the model template")

    config_kwargs = dict(
        dataset_text_field="text",
        max_length=args.max_seq_length,
        packing=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim="adamw_8bit",
        weight_decay=0.01,
        bf16=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        output_dir=str(checkpoint_dir),
        report_to="none",
        seed=3407,
    )
    if args.max_steps > 0:
        config_kwargs["max_steps"] = args.max_steps

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["valid"],
        callbacks=[PeakVRAMCallback()],
        args=SFTConfig(**config_kwargs),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        tokenizer=tokenizer,
    )
    resume = latest_checkpoint(checkpoint_dir)
    print(f"Starting Qwen4-Neon MoE distillation (resume={resume or 'no'})...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=resume)

    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    evaluation = trainer.evaluate()
    result = {
        "base_model": args.base_model,
        "teacher_model": TEACHER_ID,
        "target_lora_repo": TARGET_LORA_REPO,
        "eval": evaluation,
        "train_rows": len(dataset["train"]),
        "valid_rows": len(dataset["valid"]),
        "train_sha256": sha256(train_path),
        "valid_sha256": sha256(valid_path),
        "max_seq_length": args.max_seq_length,
        "lora_rank": args.lora_rank,
        "learning_rate": args.learning_rate,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "routers": "frozen",
        "routed_experts": "frozen",
        "modelscope_source": args.base_model if args.modelscope else None,
        "teacher_models": sorted({
            row["source"].split(":", 1)[1]
            for row in dataset["train"]
            if row["source"].startswith("neon-teacher:")
        }),
    }
    (output_dir / "training_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("QWEN4_NEON_EVAL:", json.dumps(evaluation), flush=True)

    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    if args.upload:
        token = os.environ.get("HF_TOKEN")
        token_path = Path("/content/.hf_token")
        if token_path.is_file():
            token = token_path.read_text().strip()
        api = HfApi(token=token)
        api.create_repo(repo_id=TARGET_LORA_REPO, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(folder_path=adapter_dir, repo_id=TARGET_LORA_REPO, repo_type="model")
        api.upload_file(
            path_or_fileobj=output_dir / "training_result.json",
            path_in_repo="training_result.json",
            repo_id=TARGET_LORA_REPO,
            repo_type="model",
        )
        print(f"Uploaded clean adapter to {TARGET_LORA_REPO}", flush=True)

    if args.merge:
        print(f"Saving clean merged BF16 model to {merged_dir}...", flush=True)
        model.save_pretrained_merged(merged_dir, processor, save_method="merged_16bit")
        print("DONE_QWEN4_NEON_CLEAN_MERGE", flush=True)

    print("DONE_QWEN4_NEON_MOE_TRAIN", flush=True)


if __name__ == "__main__":
    main()
