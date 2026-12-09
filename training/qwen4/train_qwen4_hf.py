#!/usr/bin/env python3
"""QLoRA SFT for Qwen4-35B-A3B (qwen4_moe) with plain HF peft+trl — unsloth has no qwen4 support yet.

Trains the already-Heretic-abliterated base on our agentic+knowledge+offsec mix. The offensive-security and
uncensored rows reinforce the abliteration so residual refusals go to ~0; the reasoning rows (OpenThoughts)
help recover any think-mode degradation from the ablation.

Env:
  Q4_BASE        local dir of the abliterated model (output of Heretic)  [required]
  Q4_DATA_DIR    dir with train/valid jsonl (messages_json, tools_json, has_thinking, source)  [/content/data]
  Q4_TRAIN_FILE  [train-neon-agentic.jsonl]   Q4_VALID_FILE [valid-neon-agentic.jsonl]
  Q4_LORA_REPO   HF repo for the adapter       Q4_GGUF_REPO  HF repo for the GGUFs
  Q4_MAX_LEN     [4096]   Q4_BS [1]   Q4_GRAD_ACC [16]   Q4_LR [1e-5]   Q4_MAX_STEPS [-1]
  Q4_TARGETS     LoRA target modules, comma list [q_proj,k_proj,v_proj,o_proj]
                 (attention only by default; targeting 256 experts would explode the adapter)
  Q4_LIST_MODULES=1  print the model's linear module names and exit (to verify targets on the box first)
"""
from __future__ import annotations
import collections, gc, json, os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM

BASE = os.environ["Q4_BASE"]
DATA = Path(os.environ.get("Q4_DATA_DIR", "/content/data"))
TRAIN_F = os.environ.get("Q4_TRAIN_FILE", "train-neon-agentic.jsonl")
VALID_F = os.environ.get("Q4_VALID_FILE", "valid-neon-agentic.jsonl")
LORA_REPO = os.environ.get("Q4_LORA_REPO", "Lord-H4D3ZS/qwen4-neon-v1-lora")
GGUF_REPO = os.environ.get("Q4_GGUF_REPO", "Lord-H4D3ZS/qwen4-neon-v1")
MAX_LEN = int(os.environ.get("Q4_MAX_LEN", "4096"))
BS = int(os.environ.get("Q4_BS", "1"))
GRAD_ACC = int(os.environ.get("Q4_GRAD_ACC", "16"))
LR = float(os.environ.get("Q4_LR", "1e-5"))
MAX_STEPS = int(os.environ.get("Q4_MAX_STEPS", "-1"))
TARGETS = [t for t in os.environ.get("Q4_TARGETS", "q_proj,k_proj,v_proj,o_proj").split(",") if t]
OUT = Path(os.environ.get("Q4_OUT", "/content/out/qwen4-neon"))
HF_TOK = Path("/content/.hf_token").read_text().strip() if os.path.isfile("/content/.hf_token") else os.environ.get("HF_TOKEN")


def main():
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16,
        trust_remote_code=True, attn_implementation="eager")

    if os.environ.get("Q4_LIST_MODULES") == "1":
        names = sorted({n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)})
        print("LINEAR_MODULE_SUFFIXES:", names, flush=True)
        return

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", target_modules=TARGETS))
    model.print_trainable_parameters()

    ds = load_dataset("json", data_files={"train": str(DATA / TRAIN_F), "valid": str(DATA / VALID_F)})

    def render(batch):
        out = []
        for mj, tj, ht in zip(batch["messages_json"], batch["tools_json"], batch["has_thinking"]):
            out.append(tok.apply_chat_template(
                json.loads(mj), tools=json.loads(tj) or None,
                tokenize=False, add_generation_prompt=False))
        return {"text": out}

    cols = ds["train"].column_names
    ds = ds.map(render, batched=True, remove_columns=[c for c in cols if c != "source"])
    for sp in ("train", "valid"):
        before = len(ds[sp])
        ds[sp] = ds[sp].filter(lambda r: len(tok.encode(r["text"])) <= MAX_LEN)
        print(f"{sp}: {len(ds[sp])}/{before} <= {MAX_LEN} tok", flush=True)

    # mask the prompt; train only on assistant turns (Qwen chat markers)
    collator = DataCollatorForCompletionOnlyLM(
        instruction_template="<|im_start|>user\n", response_template="<|im_start|>assistant\n", tokenizer=tok)

    cfg = dict(dataset_text_field="text", max_length=MAX_LEN, packing=False,
               per_device_train_batch_size=BS, gradient_accumulation_steps=GRAD_ACC,
               num_train_epochs=1.0, learning_rate=LR, lr_scheduler_type="cosine",
               warmup_ratio=0.03, optim="paged_adamw_8bit", weight_decay=0.01, bf16=True,
               logging_steps=5, eval_strategy="steps", eval_steps=100,
               save_strategy="steps", save_steps=50, save_total_limit=2,
               output_dir=str(OUT / "ckpt"), report_to="none", seed=3407)
    if MAX_STEPS > 0:
        cfg["max_steps"] = MAX_STEPS
    trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds["train"],
                         eval_dataset=ds["valid"], data_collator=collator, args=SFTConfig(**cfg))
    trainer.train()

    adapter = OUT / "adapter"
    model.save_pretrained(adapter); tok.save_pretrained(adapter)
    result = {"base": BASE, "targets": TARGETS, "train_rows": len(ds["train"]),
              "by_source": dict(sorted(collections.Counter(ds["train"]["source"]).items())),
              "eval": trainer.evaluate() if MAX_STEPS <= 0 else {}}
    (OUT / "training_result.json").write_text(json.dumps(result, indent=2))
    print("Q4_EVAL:", json.dumps(result["eval"]), flush=True)

    api = HfApi(token=HF_TOK) if HF_TOK else None
    if api:
        api.create_repo(LORA_REPO, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(adapter), path_in_repo="adapter", repo_id=LORA_REPO, repo_type="model")
        api.upload_file(path_or_fileobj=str(OUT / "training_result.json"),
                        path_in_repo="training_result.json", repo_id=LORA_REPO, repo_type="model")
    print("DONE_TRAIN_QWEN4 (merge + GGUF handled by orchestrator)", flush=True)
    del trainer; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
