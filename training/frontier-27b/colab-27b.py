# Qwen3.8-27B QLoRA on Google Colab Pro (A100 40 GB / 80 GB).
# Paste each "# %%" block into its own Colab cell, or upload colab-27b.ipynb directly.
# Upload data/splits/train-27b.jsonl and data/splits/valid-27b.jsonl to Google Drive: MyDrive/qwen27b/

# %% 1. Install Unsloth & verify A100 GPU
!pip -q install --upgrade unsloth
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %% 2. Mount Drive (checkpoints survive a disconnect) & verify split files
import os
from google.colab import drive
drive.mount("/content/drive")
D = "/content/drive/MyDrive/qwen27b"
for fn in ("train-27b.jsonl", "valid-27b.jsonl"):
    p = f"{D}/{fn}"
    assert os.path.isfile(p), f"Missing {p}"
    print(fn, sum(1 for _ in open(p)), "rows")

# %% 3. Load Qwen3.8-27B (4-bit) + attach LoRA
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

import json, torch
from unsloth import FastLanguageModel

MAX_LEN = 4096
model, tok = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3.8-27B-unsloth-bnb-4bit",
    max_seq_length=MAX_LEN,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=32, lora_alpha=32, lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)
text_tok = getattr(tok, "tokenizer", tok)

# %% 4. Render frontier dataset with native Qwen3.8 template & verify markers
from datasets import load_dataset

ds = load_dataset("json", data_files={"train": f"{D}/train-27b.jsonl", "valid": f"{D}/valid-27b.jsonl"})

def render_and_measure(batch):
    texts, keep = [], []
    for m_str, t_str, ht in zip(batch["messages_json"], batch["tools_json"], batch["has_thinking"]):
        msgs = json.loads(m_str)
        tools = json.loads(t_str)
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
for split_name in ("train", "valid"):
    before = len(ds[split_name])
    ds[split_name] = ds[split_name].filter(lambda r: r["keep"])
    print(f"{split_name}: kept {len(ds[split_name])}/{before}")

direct = [r for r in ds["train"] if not r["has_thinking"]]
think = [r for r in ds["train"] if r["has_thinking"]]
if direct:
    print("=== SAMPLE DIRECT (OPUS 5.5) ===\n" + direct[0]["text"][:800])
if think:
    print("=== SAMPLE THINKING (FABLE) ===\n" + think[0]["text"][:1000])
assert "<|im_start|>user\n" in ds["train"][0]["text"] and "<|im_start|>assistant\n" in ds["train"][0]["text"]

# %% 5. Train (response-only loss, auto-resumes from Drive checkpoint)
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only

CKPT_DIR = f"{D}/ckpt"
os.makedirs(CKPT_DIR, exist_ok=True)
trainer = SFTTrainer(
    model=model, processing_class=text_tok,
    train_dataset=ds["train"], eval_dataset=ds["valid"],
    args=SFTConfig(
        dataset_text_field="text", max_length=MAX_LEN, packing=False,
        per_device_train_batch_size=1, gradient_accumulation_steps=16,
        num_train_epochs=1, learning_rate=1e-4, lr_scheduler_type="cosine", warmup_steps=20,
        optim="adamw_8bit", weight_decay=0.01, bf16=True,
        logging_steps=10, eval_strategy="steps", eval_steps=100,
        save_strategy="steps", save_steps=100, save_total_limit=2,
        output_dir=CKPT_DIR, report_to="none", seed=3407,
    ),
)
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
    tokenizer=text_tok,
)
has_ckpt = os.path.isdir(CKPT_DIR) and any(n.startswith("checkpoint-") for n in os.listdir(CKPT_DIR))
trainer.train(resume_from_checkpoint=has_ckpt)

# %% 6. Save PEFT adapter, evaluate, and run quick coding + DFIR checks
ADAPTER_DIR = f"{D}/adapter"
model.save_pretrained(ADAPTER_DIR)
tok.save_pretrained(ADAPTER_DIR)
print("EVAL:", trainer.evaluate())

FastLanguageModel.for_inference(model)
for tag, prompt in [
    ("rust", "In Rust, write a function that merges overlapping intervals, with unit tests."),
    ("dfir", "Outline exact Linux commands to detect memfd_create fileless binaries without rebooting."),
]:
    p_txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = text_tok(p_txt, return_tensors="pt").to("cuda")
    out_ids = model.generate(**inputs, max_new_tokens=500, temperature=0.2, do_sample=True)
    print(f"=== {tag} ===\n" + text_tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))

# %% 7. Optional: Convert LoRA adapter to standalone GGUF directly in Drive
import subprocess
try:
    if not os.path.isdir("/content/llama.cpp"):
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", "/content/llama.cpp"], check=True)
    subprocess.run(["pip", "install", "-q", "-r", "/content/llama.cpp/requirements/requirements-convert_lora_to_gguf.txt"], check=False)
    subprocess.run([
        "python3", "/content/llama.cpp/convert_lora_to_gguf.py",
        "--base-model-id", "Qwen/Qwen3.8-27B",
        "--outtype", "f16",
        "--outfile", f"{D}/qwen27b-lora.gguf",
        ADAPTER_DIR,
    ], check=True)
    print("Saved GGUF adapter:", f"{D}/qwen27b-lora.gguf")
except Exception as e:
    print("GGUF conversion skipped/failed (PEFT adapter is still saved in Drive):", e)
