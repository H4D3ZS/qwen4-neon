#!/usr/bin/env python3
"""QLoRA SFT of OBLITERATUS/Qwen4-35B-A3B-OBLITERATED on the Qwen4-Neon v3 frontier mix.

Key fixes vs v1:
  - Uses Qwen4's native `Qwen4ChatEncoder.render_tokens_and_labels()` directly instead of flat-string
    rendering + TRL's removed `DataCollatorForCompletionOnlyLM`. That guarantees exact special-token
    boundaries (`<think>`, `</think>`, `<tool_call>`, `<|im_end|>`) and exact assistant-only loss masking
    (`-100` on system/user/tool turns), immune to OBLITERATUS's broken `chat_template.jinja`.
  - Targets ALL Qwen4 language layers: both `indexed_attention` (`q/k/v/o_proj`, 25% of layers) AND
    `linear_attention` (`in_proj_qkv/in_proj_z/out_proj`, 75% of layers) + `shared_expert`
    (`gate_proj/up_proj/down_proj`), while leaving visual encoder & 256 routed experts frozen.
  - Resilient to Colab preemption: uploads every saved checkpoint to HF and auto-resumes on restart.

Env:
  N4_BASE       [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED]
  N4_DATA_DIR   [/content/data]
  N4_TRAIN      [train-neon-agentic.jsonl]
  N4_VALID      [valid-neon-agentic.jsonl]
  N4_LORA_REPO  [Lord-H4D3ZS/qwen4-neon-v1-lora]
  N4_MAX_LEN    [4096]  N4_BS [1]  N4_GRAD_ACC [16]  N4_LR [1e-5]  N4_NEFTUNE [5]
  N4_TARGETS    [q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj,gate_proj,up_proj,down_proj]
  N4_SAVE_STEPS [25]  N4_EVAL_STEPS [250]  N4_MAX_STEPS [-1]  N4_LIST_MODULES=1 (debug)
"""
from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from datasets import Dataset
from huggingface_hub import HfApi, snapshot_download
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

BASE = os.environ.get("N4_BASE", "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED")
DATA = Path(os.environ.get("N4_DATA_DIR", "/content/data"))
TRAIN_F = os.environ.get("N4_TRAIN", "train-neon-agentic.jsonl")
VALID_F = os.environ.get("N4_VALID", "valid-neon-agentic.jsonl")
LORA_REPO = os.environ.get("N4_LORA_REPO", "Lord-H4D3ZS/qwen4-neon-v1-lora")
MAX_LEN = int(os.environ.get("N4_MAX_LEN", "4096"))
BS = int(os.environ.get("N4_BS", "1"))
GRAD_ACC = int(os.environ.get("N4_GRAD_ACC", "16"))
LR = float(os.environ.get("N4_LR", "1e-5"))
DEFAULT_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,"
    "in_proj_qkv,in_proj_z,out_proj,"
    "gate_proj,up_proj,down_proj"
)
TARGETS = [t.strip() for t in os.environ.get("N4_TARGETS", DEFAULT_TARGETS).split(",") if t.strip()]
SAVE_STEPS = int(os.environ.get("N4_SAVE_STEPS", "25"))
EVAL_STEPS = int(os.environ.get("N4_EVAL_STEPS", "250"))
MAX_STEPS = int(os.environ.get("N4_MAX_STEPS", "-1"))
# NEFTune embedding noise heals abliteration damage: cuts hallucination / confident-wrong
# answers and improves instruction following. 0 disables. 5 is the paper default for SFT.
NEFTUNE = float(os.environ.get("N4_NEFTUNE", "5"))
OUT = Path(os.environ.get("N4_OUT", "/content/out/qwen4-neon"))
CKPT = OUT / "ckpt"
HF_TOK = Path("/content/.hf_token").read_text().strip() if os.path.isfile("/content/.hf_token") else os.environ.get("HF_TOKEN")
api = HfApi(token=HF_TOK) if HF_TOK else None


class CheckpointToHF(TrainerCallback):
    """Upload each saved checkpoint to the LoRA repo so a preemption only loses <SAVE_STEPS steps."""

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
    if enc_cls is None:
        raise RuntimeError(
            f"Qwen4ChatEncoder not found on tokenizer module {tok.__class__.__module__!r}; "
            "ensure trust_remote_code=True with Qwen4Tokenizer."
        )
    return enc_cls(tok)


def build_tokenized_dataset(path: Path, encoder, max_len: int, split_name: str):
    input_ids_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    sources: list[str] = []
    total = 0
    too_long = 0
    failed = 0
    no_labels = 0

    with path.open(encoding="utf-8") as h:
        for line in h:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                row = json.loads(line)
                msgs = json.loads(row["messages_json"])
                tools = json.loads(row.get("tools_json") or "[]") or None
                ids, labels = encoder.render_tokens_and_labels(
                    msgs, tools, add_generation_prompt=False
                )
            except Exception:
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
            sources.append(row.get("source", "unknown"))

    print(
        f"{split_name}: kept={len(input_ids_list)}/{total} "
        f"(too_long={too_long}, failed={failed}, no_labels={no_labels})",
        flush=True,
    )
    ds = Dataset.from_dict({"input_ids": input_ids_list, "labels": labels_list})
    return ds, collections.Counter(sources)


class PadSFTCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            ids = f["input_ids"]
            lbl = f["labels"]
            pad_n = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad_n)
            attention_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbl + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _vision_offload_device_map(base_id: str):
    """Keep the (text-only-unused) vision tower on CPU and everything else on GPU 0.

    This 56B multimodal MoE's 4-bit weights are ~28GB, but the bf16 vision tower pushes the
    live footprint past a 40GB card. We never touch the vision tower during text SFT, so we
    pin it to CPU and force the whole quantized LM + all routed experts onto GPU 0 (where
    4-bit modules must live to compute). Falls back to "auto" if the skeleton can't be built.
    """
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(base_id, trust_remote_code=True)
        cfgd = cfg.to_dict()
        if "vision_config" not in cfgd and not hasattr(cfg, "vision_config"):
            return None  # text-only model, nothing to offload
        # This checkpoint lays out as model.language_model / model.visual / lm_head.
        # Pin the vision tower off-GPU; the caller decides cpu vs disk. Most-specific wins,
        # so everything except model.visual stays on GPU 0.
        return {"": 0, "model.visual": "cpu"}
    except Exception as e:
        print(f"device_map build failed ({str(e)[:80]}); using auto+max_memory", flush=True)
        return None


def load_base_model(base_id: str, bnb):
    kwargs = dict(
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="eager",
        low_cpu_mem_usage=True,  # stream shards so CPU-RAM peak stays bounded during load
    )
    gpu_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    if bnb is None:
        # Pre-quantized (GPTQ Int4) base: weights load straight as Int4 (~28GB LM + bf16 vision),
        # no bf16 materialization spike. Everything fits GPU 0 outright with room for training.
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["quantization_config"] = bnb
        # transformers v5 materializes weights in bf16 on the mapped device *before* bnb 4-bit
        # quantizes, so an uncapped {"":0} spikes past 80GB. A max_memory cap bounds the spike.
        if gpu_gb >= 70:
            kwargs["device_map"] = "auto"
            kwargs["max_memory"] = {0: "78GiB", "cpu": "110GiB"}
            kwargs["offload_folder"] = "/content/offload"
            kwargs["offload_state_dict"] = True
        else:
            dmap = _vision_offload_device_map(base_id)
            kwargs["device_map"] = dmap if dmap is not None else "auto"
            if dmap is None:
                kwargs["max_memory"] = {0: "37GiB", "cpu": "150GiB"}
    print(f"GPU={gpu_gb:.0f}GB QUANT={'gptq' if bnb is None else 'bnb'} DEVICE_MAP={kwargs.get('device_map')}", flush=True)
    try:
        return AutoModelForCausalLM.from_pretrained(base_id, **kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(base_id, **kwargs)


def main():
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    encoder = get_qwen4_encoder(tok)

    # If BASE is already GPTQ-quantized (Int4), load it directly (no bnb); otherwise bnb-4bit it.
    try:
        from transformers import AutoConfig

        _bcfg = AutoConfig.from_pretrained(BASE, trust_remote_code=True)
        is_gptq = getattr(_bcfg, "quantization_config", None) is not None
    except Exception:
        is_gptq = ("gptq" in BASE.lower()) or ("int4" in BASE.lower())
    if is_gptq:
        bnb = None
    else:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
    model = load_base_model(BASE, bnb)
    if torch.cuda.is_available():
        import collections

        dt = collections.Counter(str(p.dtype) for p in model.parameters())
        dev = collections.Counter(str(p.device) for p in model.parameters())
        print(
            f"POSTLOAD cuda_alloc={torch.cuda.memory_allocated()/1e9:.1f}GB "
            f"reserved={torch.cuda.memory_reserved()/1e9:.1f}GB dtypes={dict(dt)} devices={dict(dev)}",
            flush=True,
        )
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False

    if os.environ.get("N4_LIST_MODULES") == "1":
        print(
            "LINEAR_SUFFIXES:",
            sorted({n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}),
            flush=True,
        )
        return

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    # Match target suffixes. Include GPTQ QuantLinear (not nn.Linear) so LoRA attaches on an Int4 base;
    # restrict to the language model so we never touch the visual encoder.
    def _is_lora_target(mod):
        return isinstance(mod, torch.nn.Linear) or ("Linear" in type(mod).__name__)
    avail_linear = {
        n.split(".")[-1]
        for n, m in model.named_modules()
        if _is_lora_target(m) and "visual" not in n.lower()
    }
    active_targets = [t for t in TARGETS if t in avail_linear]
    print(f"LORA_TARGETS ({len(active_targets)}): {active_targets}", flush=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=active_targets,
        ),
    )
    model.print_trainable_parameters()

    train_ds, train_counts = build_tokenized_dataset(DATA / TRAIN_F, encoder, MAX_LEN, "train")
    valid_ds, _ = build_tokenized_dataset(DATA / VALID_F, encoder, MAX_LEN, "valid")

    args_kw = dict(
        per_device_train_batch_size=BS,
        per_device_eval_batch_size=BS,
        gradient_accumulation_steps=GRAD_ACC,
        num_train_epochs=1.0,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim="paged_adamw_8bit",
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
    print("DONE_TRAIN_QWEN4_NEON", flush=True)


if __name__ == "__main__":
    main()
