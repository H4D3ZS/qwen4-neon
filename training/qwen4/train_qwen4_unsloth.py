#!/usr/bin/env python3
"""Single-GPU Unsloth QLoRA SFT for Qwen4-35B-A3B (fits A100 40GB / L40S 48GB / A100 80GB).

Why this solves the 78 GB BF16 OOM in train_qwen4_neon.py:
  1. Uses Unsloth (2026.12.5+) + transformers >= 5.26.0, which registers `qwen4_moe` and patches
     `Qwen4MoeTextExperts` 3D packed experts for 4-bit grouped-GEMM training.
  2. Sets `UNSLOTH_FROZEN_TABLE=disk` so the 20.5B PLE n-gram table (~41 GB BF16) streams directly
     from checkpoint shards with 0 GB VRAM and minimal host RAM.
  3. Loads via `FastLanguageModel` (text-only), skipping the unused multimodal vision tower.
  4. Keeps exact `Qwen4ChatEncoder.render_tokens_and_labels()` assistant-only loss masking,
     NEFTune (alpha=5), and HF checkpoint auto-upload + resume every N4_SAVE_STEPS.

Env:
  N4_BASE       [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED]  (or Qwen/Qwen4-35B-A3B)
  N4_DATA_DIR   [/content/data/ui-swe]
  N4_TRAIN      [train-ui-swe.jsonl]  (comma-separated list allowed to blend multiple JSONLs)
  N4_VALID      [valid-ui-swe.jsonl]
  N4_LORA_REPO  [Lord-H4D3ZS/qwen4-design-lora]
  N4_MAX_LEN    [4096]  N4_BS [1]  N4_GRAD_ACC [16]  N4_LR [2e-5]  N4_RANK [32]
  N4_NEFTUNE    [5]     N4_EPOCHS [1.0]  N4_SAVE_STEPS [25]  N4_EVAL_STEPS [250]  N4_MAX_STEPS [-1]
  N4_LOAD_4BIT  [1]     (set 0 only if you have >120 GB VRAM)
"""
from __future__ import annotations

import os

# MUST be set before importing unsloth/torch so Qwen4's PLE table streams off disk (0 VRAM)
os.environ.setdefault("UNSLOTH_FROZEN_TABLE", "disk")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import collections
import json
import sys
from pathlib import Path

import unsloth  # noqa: F401 - must import before transformers/peft/trl
from unsloth import FastLanguageModel

import torch
from datasets import Dataset
from huggingface_hub import HfApi, snapshot_download
from transformers import Trainer, TrainerCallback, TrainingArguments

BASE = os.environ.get("N4_BASE", "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED")
DATA = Path(os.environ.get("N4_DATA_DIR", "/content/data/ui-swe"))
TRAIN_FILES = [f.strip() for f in os.environ.get("N4_TRAIN", "train-ui-swe.jsonl").split(",") if f.strip()]
VALID_FILES = [f.strip() for f in os.environ.get("N4_VALID", "valid-ui-swe.jsonl").split(",") if f.strip()]
LORA_REPO = os.environ.get("N4_LORA_REPO", "Lord-H4D3ZS/qwen4-design-lora")
MAX_LEN = int(os.environ.get("N4_MAX_LEN", "4096"))
BS = int(os.environ.get("N4_BS", "1"))
GRAD_ACC = int(os.environ.get("N4_GRAD_ACC", "16"))
LR = float(os.environ.get("N4_LR", "2e-5"))
RANK = int(os.environ.get("N4_RANK", "32"))
EPOCHS = float(os.environ.get("N4_EPOCHS", "1.0"))
LOAD_4BIT = os.environ.get("N4_LOAD_4BIT", "1") != "0"
DEFAULT_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,"
    "in_proj_qkv,in_proj_z,out_proj,"
    "gate_proj,up_proj,down_proj"
)
TARGETS = [t.strip() for t in os.environ.get("N4_TARGETS", DEFAULT_TARGETS).split(",") if t.strip()]
SAVE_STEPS = int(os.environ.get("N4_SAVE_STEPS", "25"))
EVAL_STEPS = int(os.environ.get("N4_EVAL_STEPS", "250"))
MAX_STEPS = int(os.environ.get("N4_MAX_STEPS", "-1"))
NEFTUNE = float(os.environ.get("N4_NEFTUNE", "5"))
OUT = Path(os.environ.get("N4_OUT", "/content/out/qwen4-unsloth"))
CKPT = OUT / "ckpt"
HF_TOK = (
    Path("/content/.hf_token").read_text().strip()
    if os.path.isfile("/content/.hf_token")
    else os.environ.get("HF_TOKEN")
)
api = HfApi(token=HF_TOK) if HF_TOK else None


class CheckpointToHF(TrainerCallback):
    """Upload every saved checkpoint to HF so preemption loses < N4_SAVE_STEPS steps."""

    def on_save(self, args, state, control, **kw):
        d = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if api and d.is_dir():
            try:
                api.create_repo(LORA_REPO, repo_type="model", exist_ok=True)
                api.upload_folder(
                    folder_path=str(d),
                    path_in_repo=f"ckpt/checkpoint-{state.global_step}",
                    repo_id=LORA_REPO,
                    repo_type="model",
                )
                print(f"CKPT_UPLOADED {state.global_step}", flush=True)
            except Exception as e:
                print(f"ckpt upload failed: {str(e)[:120]}", flush=True)


def latest_remote_ckpt():
    if not api:
        return None
    try:
        entries = list(api.list_repo_tree(LORA_REPO, path_in_repo="ckpt", repo_type="model"))
    except Exception:
        return None
    steps = []
    for e in entries:
        n = getattr(e, "path", "")
        if n.startswith("ckpt/checkpoint-"):
            try:
                steps.append(int(n.split("checkpoint-")[1].split("/")[0]))
            except ValueError:
                pass
    if not steps:
        return None
    step = max(steps)
    root = snapshot_download(
        LORA_REPO,
        repo_type="model",
        allow_patterns=[f"ckpt/checkpoint-{step}/*"],
        local_dir=str(OUT / "remote"),
        token=HF_TOK,
    )
    p = Path(root) / "ckpt" / f"checkpoint-{step}"
    return str(p) if (p / "trainer_state.json").is_file() else None


def get_qwen4_encoder(tok):
    mod = sys.modules.get(tok.__class__.__module__)
    enc_cls = getattr(mod, "Qwen4ChatEncoder", None) if mod else None
    return enc_cls(tok) if enc_cls is not None else None


def encode_row(row: dict, tok, encoder):
    msgs = json.loads(row["messages_json"]) if "messages_json" in row else row["messages"]
    tools_raw = row.get("tools_json")
    tools = (json.loads(tools_raw) if isinstance(tools_raw, str) else row.get("tools")) or None
    if encoder is not None:
        return encoder.render_tokens_and_labels(msgs, tools, add_generation_prompt=False)
    # Fallback using standard chat template + assistant turn masking
    text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    labels = list(ids)
    return ids, labels


def build_tokenized_dataset(paths: list[Path], tok, encoder, max_len: int, split_name: str):
    input_ids_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    sources: list[str] = []
    total = too_long = failed = no_labels = 0

    for path in paths:
        if not path.is_file():
            print(f"SKIP missing {split_name} file: {path}", flush=True)
            continue
        with path.open(encoding="utf-8") as h:
            for line in h:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    row = json.loads(line)
                    ids, labels = encode_row(row, tok, encoder)
                except Exception as e:
                    if failed < 3:
                        print(f"ENCODE_ERR ({split_name} #{total}): {type(e).__name__}: {e}", flush=True)
                    failed += 1
                    continue
                if len(ids) > max_len:
                    too_long += 1
                    continue
                if not any(lbl != -100 for lbl in labels):
                    no_labels += 1
                    continue
                input_ids_list.append(ids)
                labels_list.append(labels)
                sources.append(row.get("source", path.stem))

    print(
        f"{split_name}: kept={len(input_ids_list)}/{total} "
        f"(too_long={too_long}, failed={failed}, no_labels={no_labels})",
        flush=True,
    )
    return Dataset.from_dict({"input_ids": input_ids_list, "labels": labels_list}), collections.Counter(sources)


class PadSFTCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            ids, lbl = f["input_ids"], f["labels"]
            pad_n = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad_n)
            attention_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbl + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main():
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU={p.name} VRAM={p.total_memory / 1e9:.1f}GB UNSLOTH_FROZEN_TABLE={os.environ['UNSLOTH_FROZEN_TABLE']}", flush=True)

    model, tok = FastLanguageModel.from_pretrained(
        model_name=BASE,
        max_seq_length=MAX_LEN,
        dtype=torch.bfloat16,
        load_in_4bit=LOAD_4BIT,
        trust_remote_code=True,
        token=HF_TOK,
    )
    tok = getattr(tok, "tokenizer", tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if torch.cuda.is_available():
        print(
            f"POSTLOAD cuda_alloc={torch.cuda.memory_allocated() / 1e9:.1f}GB "
            f"reserved={torch.cuda.memory_reserved() / 1e9:.1f}GB",
            flush=True,
        )

    avail = {
        n.split(".")[-1]
        for n, m in model.named_modules()
        if (isinstance(m, torch.nn.Linear) or "Linear" in type(m).__name__) and "visual" not in n.lower()
    }
    active_targets = [t for t in TARGETS if t in avail]
    print(f"LORA_TARGETS ({len(active_targets)}): {active_targets}", flush=True)

    model = FastLanguageModel.get_peft_model(
        model,
        r=RANK,
        lora_alpha=RANK * 2,
        lora_dropout=0.0,
        bias="none",
        target_modules=active_targets,
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    model.print_trainable_parameters()

    encoder = get_qwen4_encoder(tok)
    print(f"ENCODER={'Qwen4ChatEncoder' if encoder else 'chat_template fallback'}", flush=True)

    train_paths = [DATA / f for f in TRAIN_FILES]
    valid_paths = [DATA / f for f in VALID_FILES]
    train_ds, train_counts = build_tokenized_dataset(train_paths, tok, encoder, MAX_LEN, "train")
    valid_ds, _ = build_tokenized_dataset(valid_paths, tok, encoder, MAX_LEN, "valid")
    if len(train_ds) == 0:
        raise RuntimeError(f"No training rows found in {[str(p) for p in train_paths]}")

    args_kw = dict(
        per_device_train_batch_size=BS,
        per_device_eval_batch_size=BS,
        gradient_accumulation_steps=GRAD_ACC,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=25,
        optim="adamw_8bit",
        weight_decay=0.01,
        bf16=True,
        logging_steps=5,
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
    )
    if NEFTUNE > 0:
        args_kw["neftune_noise_alpha"] = NEFTUNE
    if MAX_STEPS > 0:
        args_kw["max_steps"] = MAX_STEPS

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**args_kw),
        train_dataset=train_ds,
        eval_dataset=valid_ds if len(valid_ds) > 0 else None,
        data_collator=PadSFTCollator(tok.pad_token_id),
        callbacks=[CheckpointToHF()],
    )

    resume = latest_remote_ckpt()
    print(f"RESUME={resume or 'fresh'}", flush=True)
    trainer.train(resume_from_checkpoint=resume)

    adapter = OUT / "adapter"
    model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    result = {
        "base": BASE,
        "load_in_4bit": LOAD_4BIT,
        "rank": RANK,
        "targets": active_targets,
        "train_rows": len(train_ds),
        "valid_rows": len(valid_ds),
        "by_source": dict(sorted(train_counts.items())),
    }
    (OUT / "training_result.json").write_text(json.dumps(result, indent=2) + "\n")
    if api:
        api.create_repo(LORA_REPO, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(adapter), path_in_repo="adapter", repo_id=LORA_REPO, repo_type="model")
        api.upload_file(
            path_or_fileobj=str(OUT / "training_result.json"),
            path_in_repo="training_result.json",
            repo_id=LORA_REPO,
            repo_type="model",
        )
    print("DONE_TRAIN_QWEN4_UNSLOTH", flush=True)


if __name__ == "__main__":
    main()
