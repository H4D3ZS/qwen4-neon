#!/usr/bin/env python3
"""QLoRA SFT of a dense decensored Qwen3-14B on the qwen4-neon-v3.1 mix (model-agnostic messages).

Why a dense ~14B: the 56B Qwen4 multimodal MoE can't QLoRA on a single 80GB GPU (bnb won't quantize its
packed experts; GPTQ dequantizes/has no arch port). A dense Qwen3-14B 4-bit is ~8GB -> trains with huge
headroom, and llama.cpp supports Qwen3 so it exports to a fast local GGUF for a 16GB Mac. Same frontier
knowledge (it lives in the SFT data, not the base size).

Encoding: v3.1 rows are {messages_json, tools_json, reasoning_content}. We fold reasoning_content into the
assistant turn as <think>...</think> (Qwen3's native thinking) and render with the Qwen3 chat template,
masking loss to assistant tokens only (via return_assistant_tokens_mask when the template supports it,
else a prefix-diff fallback).

Env: N3_BASE, N3_DATA_DIR [/content/data], N3_LORA_REPO, N3_MAX_LEN [4096], N3_BS [2], N3_GRAD_ACC [8],
     N3_LR [1e-4], N3_NEFTUNE [5], N3_SAVE_STEPS [50], N3_EVAL_STEPS [250], N3_EPOCHS [1]
"""
from __future__ import annotations

import collections
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from datasets import Dataset
from huggingface_hub import HfApi
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

BASE = os.environ.get("N3_BASE", "huihui-ai/Huihui-Qwen3-14B-abliterated-v2")
DATA = Path(os.environ.get("N3_DATA_DIR", "/content/data"))
TRAIN_F = os.environ.get("N3_TRAIN", "train-neon-agentic.jsonl")
VALID_F = os.environ.get("N3_VALID", "valid-neon-agentic.jsonl")
LORA_REPO = os.environ.get("N3_LORA_REPO", "Lord-H4D3ZS/qwen3-14b-neon-v3.1-lora")
MAX_LEN = int(os.environ.get("N3_MAX_LEN", "4096"))
BS = int(os.environ.get("N3_BS", "2"))
GRAD_ACC = int(os.environ.get("N3_GRAD_ACC", "8"))
LR = float(os.environ.get("N3_LR", "1e-4"))
NEFTUNE = float(os.environ.get("N3_NEFTUNE", "5"))
SAVE_STEPS = int(os.environ.get("N3_SAVE_STEPS", "50"))
EVAL_STEPS = int(os.environ.get("N3_EVAL_STEPS", "250"))
EPOCHS = float(os.environ.get("N3_EPOCHS", "1"))
# env-overridable; for MoE bases use attention-only (q,k,v,o) to avoid LoRA-ing every expert.
TARGETS = [t.strip() for t in os.environ.get(
    "N3_TARGETS", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj").split(",") if t.strip()]
OUT = Path(os.environ.get("N3_OUT", "/content/out/qwen3-neon"))
HF_TOK = os.environ.get("HF_TOKEN")
api = HfApi(token=HF_TOK) if HF_TOK else None


class CheckpointToHF(TrainerCallback):
    def on_save(self, args, state, control, **kw):
        d = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if api and d.is_dir():
            try:
                api.create_repo(LORA_REPO, repo_type="model", exist_ok=True, private=True)
                api.upload_folder(folder_path=str(d), path_in_repo=f"ckpt/checkpoint-{state.global_step}",
                                  repo_id=LORA_REPO, repo_type="model")
                print(f"CKPT_UPLOADED {state.global_step}", flush=True)
            except Exception as e:
                print(f"ckpt upload failed: {str(e)[:120]}", flush=True)


def fold_messages(msgs):
    out = []
    for m in msgs:
        role = m.get("role")
        content = m.get("content") or ""
        rc = m.get("reasoning_content")
        if role == "assistant" and rc and rc.strip():
            content = f"<think>\n{rc.strip()}\n</think>\n\n{content}".strip()
        nm = {"role": role, "content": content}
        if m.get("tool_calls"):
            nm["tool_calls"] = m["tool_calls"]
        out.append(nm)
    return out


def encode_row(tok, msgs, tools):
    """Delta-based masking: render the conversation message-by-message (chat templates grow append-only),
    tokenize each message's text delta, and label only the assistant deltas (incl. <think> + tool_calls).
    Robust for templates without {% generation %} tags, and trains every assistant turn."""
    input_ids, labels = [], []
    prev = ""
    for i in range(len(msgs)):
        cur = tok.apply_chat_template(msgs[: i + 1], tools=tools, tokenize=False, add_generation_prompt=False)
        if not cur.startswith(prev):
            return None, None  # non-monotonic render (unexpected); skip row
        delta = cur[len(prev):]
        prev = cur
        if not delta:
            continue
        dids = tok(delta, add_special_tokens=False)["input_ids"]
        input_ids += dids
        labels += dids if msgs[i].get("role") == "assistant" else [-100] * len(dids)
    return input_ids, labels


def build_dataset(tok, path, split):
    ids_list, labels_list, srcs = [], [], []
    total = kept = too_long = failed = no_lbl = 0
    with path.open(encoding="utf-8") as h:
        for line in h:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                row = json.loads(line)
                msgs = fold_messages(json.loads(row["messages_json"]))
                tools = json.loads(row.get("tools_json") or "[]") or None
                ids, labels = encode_row(tok, msgs, tools)
            except Exception:
                failed += 1
                continue
            if ids is None:
                failed += 1
                continue
            if len(ids) > MAX_LEN:
                too_long += 1
                continue
            if not any(l != -100 for l in labels):
                no_lbl += 1
                continue
            ids_list.append(ids)
            labels_list.append(labels)
            srcs.append(row.get("source", "?"))
            kept += 1
    print(f"{split}: kept={kept}/{total} too_long={too_long} failed={failed} no_labels={no_lbl}", flush=True)
    return Dataset.from_dict({"input_ids": ids_list, "labels": labels_list}), collections.Counter(srcs)


def make_training_args(**kw):
    """Build TrainingArguments, auto-dropping kwargs this transformers version doesn't accept."""
    import re
    while True:
        try:
            return TrainingArguments(**kw)
        except TypeError as e:
            m = re.search(r"unexpected keyword argument '(\w+)'", str(e))
            if m and m.group(1) in kw:
                print(f"dropping unsupported TrainingArguments kwarg: {m.group(1)}", flush=True)
                kw.pop(m.group(1))
                continue
            raise


class PadCollator:
    def __init__(self, pad_id):
        self.pad = pad_id

    def __call__(self, feats):
        m = max(len(f["input_ids"]) for f in feats)
        iid, att, lab = [], [], []
        for f in feats:
            n = m - len(f["input_ids"])
            iid.append(f["input_ids"] + [self.pad] * n)
            att.append([1] * len(f["input_ids"]) + [0] * n)
            lab.append(f["labels"] + [-100] * n)
        return {"input_ids": torch.tensor(iid), "attention_mask": torch.tensor(att), "labels": torch.tensor(lab)}


def main():
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, device_map={"": 0},
        torch_dtype=torch.bfloat16, trust_remote_code=True,
        attn_implementation="eager", low_cpu_mem_usage=True,
    )
    print(f"POSTLOAD cuda_alloc={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    avail = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = [t for t in TARGETS if t in avail]
    print(f"LORA_TARGETS {targets}", flush=True)
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", target_modules=targets))
    model.print_trainable_parameters()

    train_ds, counts = build_dataset(tok, DATA / TRAIN_F, "train")
    valid_ds, _ = build_dataset(tok, DATA / VALID_F, "valid")

    args = make_training_args(
        per_device_train_batch_size=BS, per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRAD_ACC, num_train_epochs=EPOCHS,
        learning_rate=LR, lr_scheduler_type="cosine", warmup_steps=20,
        optim="paged_adamw_8bit", weight_decay=0.01, bf16=True, logging_steps=5,
        eval_strategy="steps" if len(valid_ds) else "no", eval_steps=EVAL_STEPS,
        save_strategy="steps", save_steps=SAVE_STEPS, save_total_limit=2,
        output_dir=str(OUT / "ckpt"), report_to="none", seed=3407,
        remove_unused_columns=False, dataloader_num_workers=2,
        neftune_noise_alpha=(NEFTUNE if NEFTUNE > 0 else None),
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=valid_ds if len(valid_ds) else None,
                      data_collator=PadCollator(tok.pad_token_id), callbacks=[CheckpointToHF()])
    trainer.train()

    adapter = OUT / "adapter"
    model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    if api:
        api.create_repo(LORA_REPO, repo_type="model", exist_ok=True, private=True)
        api.upload_folder(folder_path=str(adapter), path_in_repo="adapter", repo_id=LORA_REPO, repo_type="model")
    (OUT / "result.json").write_text(json.dumps({"base": BASE, "targets": targets,
                                                 "train_rows": len(train_ds), "by_source": dict(sorted(counts.items()))}, indent=2))
    print("DONE_TRAIN_QWEN3_NEON", flush=True)


if __name__ == "__main__":
    main()
