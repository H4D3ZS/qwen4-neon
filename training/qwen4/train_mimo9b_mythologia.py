#!/usr/bin/env python3
"""Continue training Lord-H4D3ZS/mimoqwen-neon9b-lora on the 5-pillar Mythologia 5.2 SFT mix.

Loads XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B in 4-bit via Unsloth, attaches the existing
Lord-H4D3ZS/mimoqwen-neon9b-lora adapter (r=64, trainable=True), trains with assistant-only
loss masking + NEFTune on /content/pyre-v4/data/train-pyre-v4.jsonl, auto-uploads checkpoints
every 50 steps, and exports both the updated PEFT adapter and GGUF LoRA.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import collections
import json
import subprocess
import sys
from pathlib import Path

import unsloth  # noqa: F401
from unsloth import FastLanguageModel

import torch
from datasets import Dataset
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import Trainer, TrainerCallback, TrainingArguments

BASE = os.environ.get("M9_BASE", "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B")
INIT_LORA = os.environ.get("M9_INIT_LORA", "Lord-H4D3ZS/mimoqwen-neon9b-lora")
OUT_REPO = os.environ.get("M9_LORA_REPO", "Lord-H4D3ZS/mimoqwen-neon9b-mythologia5.2-lora")
DATA = Path(os.environ.get("M9_DATA_DIR", "/content/pyre-v4/data"))
TRAIN_FILE = os.environ.get("M9_TRAIN", "train-pyre-v4.jsonl")
VALID_FILE = os.environ.get("M9_VALID", "valid-pyre-v4.jsonl")
MAX_LEN = int(os.environ.get("M9_MAX_LEN", "4096"))
BS = int(os.environ.get("M9_BS", "2"))
GRAD_ACC = int(os.environ.get("M9_GRAD_ACC", "8"))
LR = float(os.environ.get("M9_LR", "1e-5"))
EPOCHS = float(os.environ.get("M9_EPOCHS", "1.0"))
SAVE_STEPS = int(os.environ.get("M9_SAVE_STEPS", "50"))
EVAL_STEPS = int(os.environ.get("M9_EVAL_STEPS", "250"))
NEFTUNE = float(os.environ.get("M9_NEFTUNE", "5"))
OUT = Path(os.environ.get("M9_OUT", "/content/pyre-v4/out-mimo9b"))
CKPT = OUT / "ckpt"

HF_TOK = (
    Path("/content/.hf_token").read_text().strip()
    if os.path.isfile("/content/.hf_token")
    else os.environ.get("HF_TOKEN")
)
api = HfApi(token=HF_TOK) if HF_TOK else None


class CheckpointToHF(TrainerCallback):
    def on_save(self, args, state, control, **kw):
        d = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if api and d.is_dir():
            try:
                api.create_repo(OUT_REPO, repo_type="model", exist_ok=True)
                api.upload_folder(
                    folder_path=str(d),
                    path_in_repo=f"ckpt/checkpoint-{state.global_step}",
                    repo_id=OUT_REPO,
                    repo_type="model",
                )
                print(f"MIMO9B_CKPT_UPLOADED {state.global_step}", flush=True)
            except Exception as e:
                print(f"mimo9b ckpt upload failed: {str(e)[:120]}", flush=True)


def encode_qwen_chat(row: dict, tok) -> tuple[list[int], list[int]]:
    msgs = json.loads(row["messages_json"]) if "messages_json" in row else row["messages"]
    # Format assistant turns with inline <think> if reasoning_content is present
    norm_msgs = []
    for m in msgs:
        role = m.get("role", "")
        content = m.get("content", "") or ""
        if role == "assistant" and m.get("reasoning_content"):
            content = f"<think>\n{m['reasoning_content']}\n</think>\n{content}"
        if role in ("system", "user", "assistant"):
            norm_msgs.append({"role": role, "content": content})
    if len(norm_msgs) < 2 or not any(m["role"] == "assistant" for m in norm_msgs):
        return [], []

    # Build incremental token list with exact assistant-only labels
    input_ids: list[int] = []
    labels: list[int] = []
    im_start = "<|im_start|>"
    im_end = "<|im_end|>\n"
    for m in norm_msgs:
        head = f"{im_start}{m['role']}\n"
        body = f"{m['content']}{im_end}"
        head_ids = tok.encode(head, add_special_tokens=False)
        body_ids = tok.encode(body, add_special_tokens=False)
        input_ids.extend(head_ids)
        input_ids.extend(body_ids)
        if m["role"] == "assistant":
            labels.extend([-100] * len(head_ids))
            labels.extend(body_ids)
        else:
            labels.extend([-100] * (len(head_ids) + len(body_ids)))
    return input_ids, labels


def build_ds(path: Path, tok, max_len: int, split_name: str):
    ids_all, lbl_all, srcs = [], [], []
    total = too_long = failed = no_lbl = 0
    if path.is_file():
        with path.open(encoding="utf-8") as h:
            for line in h:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    row = json.loads(line)
                    ids, lbl = encode_qwen_chat(row, tok)
                except Exception as e:
                    if failed < 3:
                        print(f"M9_ERR ({split_name} #{total}): {e}", flush=True)
                    failed += 1
                    continue
                if not ids or len(ids) > max_len:
                    too_long += 1
                    continue
                if not any(x != -100 for x in lbl):
                    no_lbl += 1
                    continue
                ids_all.append(ids)
                lbl_all.append(lbl)
                srcs.append(row.get("source", path.stem))
    print(f"MIMO9B {split_name}: kept={len(ids_all)}/{total} (too_long={too_long}, failed={failed}, no_lbl={no_lbl})", flush=True)
    return Dataset.from_dict({"input_ids": ids_all, "labels": lbl_all}), collections.Counter(srcs)


class PadSFTCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        ml = max(len(f["input_ids"]) for f in features)
        ii, am, lb = [], [], []
        for f in features:
            ids, lbl = f["input_ids"], f["labels"]
            p = ml - len(ids)
            ii.append(ids + [self.pad_id] * p)
            am.append([1] * len(ids) + [0] * p)
            lb.append(lbl + [-100] * p)
        return {
            "input_ids": torch.tensor(ii, dtype=torch.long),
            "attention_mask": torch.tensor(am, dtype=torch.long),
            "labels": torch.tensor(lb, dtype=torch.long),
        }


def main():
    print(f"=== MIMO9B CONTINUE: base={BASE} init_lora={INIT_LORA} -> {OUT_REPO} ===", flush=True)
    model, tok = FastLanguageModel.from_pretrained(
        model_name=BASE,
        max_seq_length=MAX_LEN,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        token=HF_TOK,
    )
    tok = getattr(tok, "tokenizer", tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = PeftModel.from_pretrained(model, INIT_LORA, is_trainable=True, token=HF_TOK)
    FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
    model.print_trainable_parameters()

    train_ds, train_counts = build_ds(DATA / TRAIN_FILE, tok, MAX_LEN, "train")
    valid_ds, _ = build_ds(DATA / VALID_FILE, tok, MAX_LEN, "valid")

    args = TrainingArguments(
        per_device_train_batch_size=BS,
        per_device_eval_batch_size=BS,
        gradient_accumulation_steps=GRAD_ACC,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        optim="adamw_8bit",
        weight_decay=0.01,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps" if len(valid_ds) > 0 else "no",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        output_dir=str(CKPT),
        report_to="none",
        seed=3407,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        neftune_noise_alpha=NEFTUNE,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=valid_ds if len(valid_ds) > 0 else None,
        data_collator=PadSFTCollator(tok.pad_token_id),
        callbacks=[CheckpointToHF()],
    )
    trainer.train()

    adapter = OUT / "adapter"
    model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    result = {
        "base": BASE,
        "init_lora": INIT_LORA,
        "train_rows": len(train_ds),
        "valid_rows": len(valid_ds),
        "by_source": dict(sorted(train_counts.items())),
    }
    (OUT / "training_result.json").write_text(json.dumps(result, indent=2) + "\n")

    if api:
        api.create_repo(OUT_REPO, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(adapter), path_in_repo="adapter", repo_id=OUT_REPO, repo_type="model")
        api.upload_file(
            path_or_fileobj=str(OUT / "training_result.json"),
            path_in_repo="training_result.json",
            repo_id=OUT_REPO,
            repo_type="model",
        )

    # Export GGUF LoRA
    llama_dir = Path("/content/llama.cpp")
    if not llama_dir.is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(llama_dir)], check=True)
    gguf_lora = OUT / "mimoqwen-neon9b-mythologia5.2-lora-f16.gguf"
    subprocess.run([
        sys.executable, str(llama_dir / "convert_lora_to_gguf.py"),
        "--base-model-id", BASE,
        "--outfile", str(gguf_lora),
        "--outtype", "f16",
        str(adapter),
    ], check=True)
    if api:
        api.upload_file(
            path_or_fileobj=str(gguf_lora),
            path_in_repo="mimoqwen-neon9b-mythologia5.2-lora-f16.gguf",
            repo_id=OUT_REPO,
            repo_type="model",
        )
    print("MIMO9B_ALL_DONE_EXIT_0", flush=True)


if __name__ == "__main__":
    main()
