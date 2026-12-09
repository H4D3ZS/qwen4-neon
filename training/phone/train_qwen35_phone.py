#!/usr/bin/env python3
from __future__ import annotations

import collections
import gc
import hashlib
import json
import os
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import unsloth  # noqa: E402,F401
import torch  # noqa: E402
from datasets import concatenate_datasets, load_dataset  # noqa: E402
from huggingface_hub import HfApi, snapshot_download  # noqa: E402
from transformers import TrainerCallback  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402
from unsloth.chat_templates import train_on_responses_only  # noqa: E402

PRESETS = {
    "mimo": {
        "base": "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
        "lora": "Lord-H4D3ZS/mimo-neon9b-rust-mobile-lora",
        "gguf": "Lord-H4D3ZS/mimo-neon9b-rust-mobile",
        "output": "mimo-rust-mobile",
        "load_in_4bit": True,
        "max_seq_length": 3072,
    },
    "qwen4b": {
        "base": "Qwen/Qwen3.5-4B",
        "lora": "Lord-H4D3ZS/neon-coder4b-lora",
        "gguf": "Lord-H4D3ZS/neon-coder4b",
        "output": "neon-coder4b",
        "load_in_4bit": False,
        "max_seq_length": 4096,
    },
}
PRESET = PRESETS[os.environ.get("PHONE_MODEL_PRESET", "mimo")]
BASE_ID = os.environ.get("PHONE_BASE_MODEL", PRESET["base"])
LORA_REPO = os.environ.get("PHONE_LORA_REPO", PRESET["lora"])
GGUF_REPO = os.environ.get("PHONE_GGUF_REPO", PRESET["gguf"])
DATA_DIR = Path(os.environ.get("PHONE_DATA_DIR", "/content/data"))
OUTPUT_DIR = Path(os.environ.get("PHONE_OUTPUT_DIR", f"/content/out/{PRESET['output']}"))
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
ADAPTER_DIR = OUTPUT_DIR / "adapter"
MAX_STEPS = int(os.environ.get("PHONE_MAX_STEPS", "-1"))
MAX_SEQ_LENGTH = int(os.environ.get("PHONE_MAX_SEQ_LENGTH", str(PRESET["max_seq_length"])))
LOAD_IN_4BIT = os.environ.get("PHONE_LOAD_IN_4BIT", str(int(PRESET["load_in_4bit"]))).lower() in {"1", "true", "yes"}
RUST_REPEATS = int(os.environ.get("PHONE_RUST_REPEATS", "3"))
BATCH_SIZE = int(os.environ.get("PHONE_BS", "1"))
GRAD_ACC = int(os.environ.get("PHONE_GRAD_ACC", "8"))
UPLOAD = os.environ.get("PHONE_UPLOAD", "1").lower() in {"1", "true", "yes"}
EXPORT = os.environ.get("PHONE_EXPORT", "1").lower() in {"1", "true", "yes"}
DUAL_USE = os.environ.get("PHONE_DUAL_USE", "1").lower() in {"1", "true", "yes"}
EXCLUDED_SOURCES = set() if DUAL_USE else {"curated-security", "security-bulk", "security-replay"}
RUST_MARKERS = ("rust", "cargo", "rustc", "tokio", "serde", "clippy")


def flag_limit(name: str) -> int:
    return int(os.environ.get(name, "0"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest_local_checkpoint() -> str | None:
    candidates = []
    if CHECKPOINT_DIR.is_dir():
        for child in CHECKPOINT_DIR.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-") and (child / "trainer_state.json").is_file():
                try:
                    candidates.append((int(child.name.rsplit("-", 1)[1]), child))
                except ValueError:
                    pass
    return str(max(candidates)[1]) if candidates else None


def hf_api() -> HfApi:
    token = os.environ.get("HF_TOKEN")
    token_path = Path("/content/.hf_token")
    if token_path.is_file():
        token = token_path.read_text().strip()
    if not token:
        raise SystemExit("Persistent checkpoints require HF_TOKEN or /content/.hf_token; set PHONE_UPLOAD=0 only for a smoke test")
    return HfApi(token=token)


class CheckpointBackup(TrainerCallback):
    def __init__(self, api: HfApi):
        self.api = api

    def on_save(self, args, state, control, **kwargs):
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if not checkpoint.is_dir():
            return
        try:
            self.api.upload_folder(
                folder_path=checkpoint,
                path_in_repo=f"checkpoints/checkpoint-{state.global_step}",
                repo_id=LORA_REPO,
                repo_type="model",
            )
            print(f"BACKED_UP_CHECKPOINT {state.global_step}", flush=True)
        except Exception as exc:
            print(f"WARNING: checkpoint {state.global_step} is local only after upload failed: {exc}", flush=True)


def latest_remote_checkpoint(api: HfApi) -> str | None:
    try:
        entries = list(api.list_repo_tree(LORA_REPO, path_in_repo="checkpoints", repo_type="model"))
    except Exception:
        return None
    steps = []
    for entry in entries:
        name = getattr(entry, "path", "")
        prefix = "checkpoints/checkpoint-"
        if name.startswith(prefix):
            try:
                steps.append(int(name[len(prefix):].split("/", 1)[0]))
            except ValueError:
                pass
    if not steps:
        return None
    step = max(steps)
    root = snapshot_download(
        repo_id=LORA_REPO,
        repo_type="model",
        allow_patterns=[f"checkpoints/checkpoint-{step}/*"],
        local_dir=OUTPUT_DIR / "remote-backup",
    )
    checkpoint = Path(root) / "checkpoints" / f"checkpoint-{step}"
    return str(checkpoint) if (checkpoint / "trainer_state.json").is_file() else None


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Phone coder training requires a CUDA GPU")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if vram_gb < 20.0:
        raise SystemExit(f"BF16 phone coder training needs approximately 20 GB VRAM; detected {vram_gb:.1f} GB")

    train_path = DATA_DIR / os.environ.get("PHONE_TRAIN_FILE", "train-27b-unified.jsonl")
    valid_path = DATA_DIR / os.environ.get("PHONE_VALID_FILE", "valid-27b-unified.jsonl")
    for path in (train_path, valid_path):
        if not path.is_file():
            raise SystemExit(f"Missing dataset: {path}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    api = hf_api() if UPLOAD else None
    if api:
        api.create_repo(repo_id=LORA_REPO, repo_type="model", private=False, exist_ok=True)
        api.create_repo(repo_id=GGUF_REPO, repo_type="model", private=False, exist_ok=True)

    print(
        f"GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f}GB BASE={BASE_ID} "
        f"MAX_LEN={MAX_SEQ_LENGTH} LOAD_IN_4BIT={LOAD_IN_4BIT} RUST_REPEATS={RUST_REPEATS} "
        f"BS={BATCH_SIZE}x{GRAD_ACC} MAX_STEPS={MAX_STEPS} UPLOAD={UPLOAD}",
        flush=True,
    )
    model, processor = FastLanguageModel.from_pretrained(
        model_name=BASE_ID,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=torch.bfloat16,
        load_in_4bit=LOAD_IN_4BIT,
        fast_inference=False,
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
        ],
        use_gradient_checkpointing=True,
        random_state=3407,
        bias="none",
    )
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files={"train": str(train_path), "valid": str(valid_path)})
    for split in ("train", "valid"):
        before = len(dataset[split])
        dataset[split] = dataset[split].filter(lambda row: row["source"] not in EXCLUDED_SOURCES)
        print(f"{split}: kept {len(dataset[split])}/{before} coding/general rows", flush=True)
        limit = flag_limit("PHONE_TRAIN_LIMIT" if split == "train" else "PHONE_VALID_LIMIT")
        if limit > 0:
            dataset[split] = dataset[split].select(range(min(limit, len(dataset[split]))))

    rust_rows = dataset["train"].filter(lambda row: any(marker in row["messages_json"].lower() for marker in RUST_MARKERS))
    if RUST_REPEATS > 1 and len(rust_rows) > 0:
        dataset["train"] = concatenate_datasets([dataset["train"]] + [rust_rows] * (RUST_REPEATS - 1)).shuffle(seed=3407)
    print(f"train: {len(rust_rows)} Rust-related rows, weighted {RUST_REPEATS}x into {len(dataset['train'])} rows", flush=True)

    def render(batch):
        texts, keep = [], []
        for messages_json, tools_json, has_thinking in zip(batch["messages_json"], batch["tools_json"], batch["has_thinking"]):
            rendered = processor.apply_chat_template(
                json.loads(messages_json),
                tools=json.loads(tools_json) or None,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=bool(has_thinking),
                preserve_thinking=True,
            )
            token_count = len(tokenizer.encode(rendered, add_special_tokens=False))
            texts.append(rendered)
            keep.append(token_count <= MAX_SEQ_LENGTH)
        return {"text": texts, "keep": keep}

    columns = dataset["train"].column_names
    dataset = dataset.map(
        render,
        batched=True,
        batch_size=16,
        remove_columns=[column for column in columns if column != "source"],
    )
    for split in ("train", "valid"):
        before = len(dataset[split])
        dataset[split] = dataset[split].filter(lambda row: row["keep"])
        print(f"{split}: kept {len(dataset[split])}/{before} rows <= {MAX_SEQ_LENGTH} tokens", flush=True)
        if len(dataset[split]) == 0:
            raise SystemExit(f"{split} has no rows after filtering")

    callbacks = [CheckpointBackup(api)] if api else []
    config = dict(
        dataset_text_field="text",
        max_length=MAX_SEQ_LENGTH,
        packing=False,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACC,
        num_train_epochs=1.0,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim="adamw_8bit",
        weight_decay=0.01,
        bf16=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        output_dir=str(CHECKPOINT_DIR),
        report_to="none",
        seed=3407,
    )
    if MAX_STEPS > 0:
        config["max_steps"] = MAX_STEPS
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["valid"],
        callbacks=callbacks,
        args=SFTConfig(**config),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        tokenizer=tokenizer,
    )
    resume = latest_local_checkpoint() or (latest_remote_checkpoint(api) if api else None)
    print(f"RESUME={resume or 'no'}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=resume)

    model.save_pretrained(ADAPTER_DIR)
    processor.save_pretrained(ADAPTER_DIR)
    evaluation = trainer.evaluate() if MAX_STEPS <= 0 else {}
    result = {
        "base_model": BASE_ID,
        "eval": evaluation,
        "train_rows": len(dataset["train"]),
        "valid_rows": len(dataset["valid"]),
        "train_by_source": dict(sorted(collections.Counter(dataset["train"]["source"]).items())),
        "valid_by_source": dict(sorted(collections.Counter(dataset["valid"]["source"]).items())),
        "train_sha256": sha256(train_path),
        "valid_sha256": sha256(valid_path),
        "max_seq_length": MAX_SEQ_LENGTH,
        "load_in_4bit": LOAD_IN_4BIT,
        "rust_repeats": RUST_REPEATS,
        "dual_use_security": DUAL_USE,
        "lora_rank": 32,
        "learning_rate": 2e-5,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    result_path = OUTPUT_DIR / "training_result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print("PHONE_EVAL:", json.dumps(evaluation), flush=True)
    if api:
        api.upload_folder(folder_path=ADAPTER_DIR, path_in_repo="adapter", repo_id=LORA_REPO, repo_type="model")
        api.upload_file(path_or_fileobj=result_path, path_in_repo="training_result.json", repo_id=LORA_REPO, repo_type="model")

    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    if EXPORT:
        for quant, directory in (("q4_k_m", OUTPUT_DIR / "gguf-q4"), ("q3_k_m", OUTPUT_DIR / "gguf-q3")):
            print(f"EXPORTING {quant}", flush=True)
            model.save_pretrained_gguf(str(directory), tokenizer, quantization_method=quant)
            if api:
                api.upload_folder(folder_path=directory, path_in_repo=quant, repo_id=GGUF_REPO, repo_type="model")
    print(f"DONE_{BASE_ID.upper().replace('/', '_').replace('-', '_')}_RUST_MOBILE", flush=True)


if __name__ == "__main__":
    main()
