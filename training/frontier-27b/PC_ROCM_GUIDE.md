# Ubuntu 24.04 LTS + RX 9060 XT (16 GB, `gfx1200`) Setup & Pipeline Guide

Clean runbook for running both the **27B `qwen-neon` merge/abliteration** and **`mimoqwen-neon9b` 9B training/abliteration** locally at **\$0 cloud cost** on your Radeon RX 9060 XT PC.

## 1. Before Installing Ubuntu (BIOS + Disk)
- **Disable Secure Boot** in BIOS (otherwise unsigned `amdgpu` DKMS kernel modules fail to load and PyTorch cannot see the GPU).
- Leave at least **~120 GB free NVMe space** for the 27B shard merge + intermediate GGUF conversion (`Q2_K` + `Q4_K_M` clean up intermediates afterward).
- Install **Ubuntu 24.04 LTS** (Desktop minimal or Server + debloated WM).

## 2. Install ROCm 7.2+ & PyTorch (`gfx1200` RDNA 4)
1. Add your user to `render` and `video`, then install AMD's `amdgpu-install` + ROCm 7.2+ package per AMD's official Ubuntu 24.04 repository (`sudo usermod -aG render,video $USER && reboot`).
2. Create a clean Python venv and install PyTorch for ROCm 7.2:
   ```sh
   python3 -m venv ~/ai-venv && source ~/ai-venv/bin/activate
   pip install --upgrade pip
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm7.2
   pip install transformers datasets peft trl accelerate bitsandbytes safetensors huggingface_hub hf_transfer
   ```
3. Verify PyTorch sees your RX 9060 XT:
   ```sh
   python3 -c "import torch; print('ROCm GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'bf16:', torch.cuda.is_bf16_supported())"
   ```
4. Sign in to Hugging Face with your Write token:
   ```sh
   hf auth login
   ```

## 3. Clone Repo Branch & Run Pipelines
```sh
git clone -b air-akashic-book-brain https://github.com/H4D3ZS/Daedalus-Studio.git ~/daedalus-studio
cd ~/daedalus-studio/training/frontier-27b
```

### A) Merge, Weight-Abliterate & Quantize 27B (`Lord-H4D3ZS/qwen-neon-abliterated`)
```sh
python3 pc_rocm_merge_and_abliterate_27b.py
```
- Streams shard-by-shard `safetensors` merge (~8–10 GB RAM), extracts contrastive refusal directions using `device_map="auto"`, orthogonalizes output projections, builds `llama-quantize`, exports **`-Q2_K.gguf`** (~10 GB) + **`-Q4_K_M.gguf`** (~16.5 GB), and pushes them to **`Lord-H4D3ZS/qwen-neon-abliterated`**.

### B) Train, Abliterate & Quantize 9B (`Lord-H4D3ZS/mimoqwen-neon9b`)
Copy `/Volumes/WD-SSD/training/data/splits/train-27b-unified.jsonl` and `valid-27b-unified.jsonl` into `~/daedalus-studio/training/frontier-27b/data/` (or point `--data-dir`), then run:
```sh
python3 pc_rocm_train_mimo9b.py --data-dir ./data
```
- Uses native `bfloat16` 4-bit QLoRA (`bs=1×16`, `MAX_LEN=2048`), saves checkpoints every 50 steps (`--resume` automatic), extracts refusal vectors, streams merge + abliteration, quantizes `mimoqwen-neon9b-abliterated-Q4_K_M.gguf` (~5.4 GB), and uploads directly to **`Lord-H4D3ZS/mimoqwen-neon9b`**.
