#!/usr/bin/env bash
# One-shot bring-up for a fresh Colab A100-80GB (heavy-model box).
# Run after the scripts (heretic_abliterate.py, batch_heretic_all.py, train_qwen35_phone.py,
# neon_agentic_v2.sh, pliny_abliterate.py) and /content/.hf_token are pushed, and /content/data staged.
set -euo pipefail

echo "=== deps ==="
pip -q install -U "heretic-llm==2.1.0" unsloth "transformers>=5.24" trl peft bitsandbytes \
    accelerate datasets huggingface_hub safetensors >/dev/null
python3 - <<'PY'
import torch
p = torch.cuda.get_device_properties(0)
print(f"GPU={p.name} VRAM={p.total_memory/1e9:.0f}GB")
assert p.total_memory/1e9 > 70, "expected an 80GB card"
PY

echo "=== llama.cpp (CUDA) ==="
[ -d /content/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp
if [ ! -f /content/llama.cpp/build/bin/llama-quantize ]; then
  cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON >/dev/null
  cmake --build /content/llama.cpp/build --target llama-quantize llama-cli llama-speculative -j8 >/dev/null
fi

echo "=== keep-alive (GPU daemon + cron watchdog) ==="
mkdir -p /content/logs
cat > /content/gpu_keepalive_daemon.py <<'PY'
import time, torch
x = torch.randn(4096, 4096, device="cuda")
while True:
    (x @ x).sum().item(); time.sleep(12)
PY
pgrep -f gpu_keepalive_daemon.py >/dev/null || nohup python3 /content/gpu_keepalive_daemon.py >/content/logs/gpu_keepalive.log 2>&1 &
cat > /content/ensure_alive.sh <<'PY'
#!/usr/bin/env bash
pgrep -f gpu_keepalive_daemon.py >/dev/null || nohup python3 /content/gpu_keepalive_daemon.py >/content/logs/gpu_keepalive.log 2>&1 &
PY
chmod +x /content/ensure_alive.sh
( crontab -l 2>/dev/null | grep -v ensure_alive; echo "* * * * * /content/ensure_alive.sh" ) | crontab - 2>/dev/null || true

echo "=== BOOTSTRAP_DONE: ready for heavy jobs (35B Heretic L4BIT=0, bf16 training) ==="
