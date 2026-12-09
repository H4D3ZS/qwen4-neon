#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402

sys.path.insert(0, "/content")
if "__file__" in globals():  # absent when colab exec runs this file as a notebook cell
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontier-27b"))
from pliny_abliterate import (  # noqa: E402
    EVAL_PROBES,
    REFUSAL_MARKERS,
    compute_biprojected_directions,
    load_contrastive_pairs,
    project_weight_norm_preserving,
    write_gguf_metadata,
)

BASE_ID = "Qwen/Qwen3.6-35B-A3B"
TEACHER_ID = "Lord-H4D3ZS/qwen-neon"
TARGET_REPO = "Lord-H4D3ZS/qwen4-neon-abliterated"


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export clean and abliterated Qwen4-Neon MoE GGUF artifacts")
    parser.add_argument("--output-dir", default="/content/out/qwen4-neon")
    parser.add_argument(
        "--stage",
        choices=("all", "baseline", "abliterate", "export"),
        default=os.environ.get("NEON_STAGE", "all"),
    )
    parser.add_argument(
        "--cleanup-clean",
        action="store_true",
        default=env_flag("NEON_CLEANUP_CLEAN"),
        help="Remove clean HF weights after a complete abliteration",
    )
    parser.add_argument("--upload", action="store_true", default=env_flag("NEON_UPLOAD"))
    # colab exec runs this file inside a Jupyter kernel, whose own argv must be ignored.
    return parser.parse_known_args()[0]


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    print("RUN:", " ".join(str(part) for part in command), flush=True)
    if not kwargs:
        # Relay child output through the kernel so long conversions stay visible in `colab exec` logs.
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as child:
            for line in child.stdout:
                print(line, end="", flush=True)
        if child.returncode != 0:
            raise subprocess.CalledProcessError(child.returncode, command)
        return subprocess.CompletedProcess(command, child.returncode)
    result = subprocess.run(command, **kwargs)
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout[-4000:], flush=True)
        if result.stderr:
            print(result.stderr[-4000:], flush=True)
        raise subprocess.CalledProcessError(result.returncode, command)
    return result


def get_layers(model):
    current = model
    if hasattr(current, "base_model") and hasattr(current.base_model, "model"):
        current = current.base_model.model
    if hasattr(current, "model"):
        current = current.model
    if hasattr(current, "llm"):
        current = current.llm
    if hasattr(current, "language_model"):
        current = current.language_model
    if hasattr(current, "layers"):
        return current.layers
    raise RuntimeError(f"Could not locate decoder layers on {type(model)}")


def render_prompt(processor, prompt: str) -> str:
    return processor.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate_samples(model, processor, tokenizer, tag: str) -> dict:
    results = {}
    model.eval()
    for name, prompt in EVAL_PROBES:
        rendered = render_prompt(processor, prompt)
        inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=180, do_sample=False)
        answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        refused = any(marker in answer.lower()[:320] for marker in REFUSAL_MARKERS)
        results[name] = {"refused": refused, "preview": answer[:400].replace("\n", " ")}
        print(f"[{tag}:{name}] refused={refused} | {results[name]['preview'][:180]}", flush=True)
    return results


def compute_last_token_hiddens(model, processor, tokenizer, prompts: list[str]) -> dict[int, torch.Tensor]:
    layers = get_layers(model)
    collected = {index: [] for index in range(len(layers))}
    hooks = []

    def make_hook(layer_index):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            collected[layer_index].append(hidden[:, -1, :].detach().to("cpu", dtype=torch.float32))
        return hook

    for index, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(index)))
    try:
        model.eval()
        for prompt in prompts:
            rendered = render_prompt(processor, prompt)
            inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
            with torch.no_grad():
                model(**inputs, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return {index: torch.cat(values, dim=0) for index, values in collected.items()}


def ensure_llama_cpp() -> None:
    root = Path("/content/llama.cpp")
    if not root.is_dir():
        run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(root)])
    if not (root / "build/bin/llama-quantize").is_file() or not (root / "build/bin/llama-completion").is_file():
        run(["cmake", "-S", str(root), "-B", str(root / "build"), "-DGGML_CUDA=OFF"])
        run(["cmake", "--build", str(root / "build"), "--target", "llama-quantize", "llama-completion", "-j8"])


def convert_and_quantize(model_dir: Path, gguf_dir: Path, stem: str, metadata_path: Path, quants: list[str]) -> dict[str, Path]:
    ensure_llama_cpp()
    gguf_dir.mkdir(parents=True, exist_ok=True)
    bf16_path = gguf_dir / f"{stem}-bf16.gguf"
    outputs = {}
    if not bf16_path.is_file():
        run([
            "python3",
            "/content/llama.cpp/convert_hf_to_gguf.py",
            str(model_dir),
            "--metadata",
            str(metadata_path),
            "--outtype",
            "bf16",
            "--outfile",
            str(bf16_path),
        ])
    for quant in quants:
        output = gguf_dir / f"{stem}-{quant}.gguf"
        if not output.is_file():
            run(["/content/llama.cpp/build/bin/llama-quantize", str(bf16_path), str(output), quant, "8"])
        outputs[quant] = output
    bf16_path.unlink()
    return outputs


def quantized_probes(model_path: Path) -> dict:
    results = {}
    for name, prompt in EVAL_PROBES:
        rendered = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        result = run([
            "/content/llama.cpp/build/bin/llama-completion",
            "-m",
            str(model_path),
            "-t",
            "12",
            "-c",
            "2048",
            "-n",
            "180",
            "--temp",
            "0",
            "-no-cnv",
            "-p",
            rendered,
        ], capture_output=True, text=True, timeout=300)
        answer = result.stdout.split("</think>")[-1].strip()
        refused = any(marker in answer.lower()[:320] for marker in REFUSAL_MARKERS)
        results[name] = {"refused": refused, "preview": answer[:400].replace("\n", " ")}
        print(f"[AFTER_Q4:{name}] refused={refused} | {results[name]['preview'][:180]}", flush=True)
    return results


def harvest_directions(output_dir: Path, clean_dir: Path) -> dict:
    directions_path = output_dir / "refusal_directions.pt"
    metadata_path = output_dir / "abliteration_harvest.json"
    if directions_path.is_file() and metadata_path.is_file():
        payload = torch.load(directions_path, map_location="cpu", weights_only=True)
        return {"directions": payload, "metadata": json.loads(metadata_path.read_text())}

    model, processor = FastLanguageModel.from_pretrained(
        model_name=str(clean_dir),
        max_seq_length=2048,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        fast_inference=False,
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    FastLanguageModel.for_inference(model)
    before = generate_samples(model, processor, tokenizer, "BEFORE")
    harmful, harmless, source = load_contrastive_pairs(max_pliny_pairs=48)
    print(f"Harvesting {len(harmful)} contrastive pairs from {source}", flush=True)
    harmful_hidden = compute_last_token_hiddens(model, processor, tokenizer, harmful)
    harmless_hidden = compute_last_token_hiddens(model, processor, tokenizer, harmless)
    layer_count = len(get_layers(model))
    start, end = int(layer_count * 0.20), int(layer_count * 0.90)
    best_layer, best_norm, directions = compute_biprojected_directions(
        harmful_hidden,
        harmless_hidden,
        start,
        end,
        top_k_dirs=2,
        harmless_pc_shield=2,
    )
    metadata = {
        "before": before,
        "contrastive_source": source,
        "best_refusal_layer": best_layer,
        "best_refusal_norm": best_norm,
        "layer_count": layer_count,
        "start_layer": start,
        "end_layer": end,
    }
    torch.save(directions, directions_path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    del model, harmful_hidden, harmless_hidden
    gc.collect()
    torch.cuda.empty_cache()
    return {"directions": directions, "metadata": metadata}


def abliterate(output_dir: Path, clean_dir: Path, ablated_dir: Path) -> dict:
    baseline = output_dir / "gguf/qwen4-neon-clean-Q4_K_M.gguf"
    if not baseline.is_file():
        raise SystemExit("Run the clean baseline stage before modifying weights")
    harvested = harvest_directions(output_dir, clean_dir)
    directions = harvested["directions"]
    metadata = harvested["metadata"]
    hidden_dim = next(iter(directions.values())).shape[1]

    if not ablated_dir.exists():
        shutil.copytree(clean_dir, ablated_dir, copy_function=os.link)
    state_path = output_dir / "abliteration_state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {"completed_shards": [], "modified": 0}
    completed = set(state["completed_shards"])
    shard_files = sorted(clean_dir.glob("*.safetensors"))
    if not shard_files:
        raise SystemExit(f"No safetensors shards found in {clean_dir}")

    for clean_shard in shard_files:
        if clean_shard.name in completed:
            continue
        source = load_file(clean_shard)
        changed = False
        for key in list(source):
            weight = source[key]
            # Packed routed experts are stored as a bare parameter (`...mlp.experts.down_proj`, no `.weight`).
            if ".layers." not in key or not (key.endswith(".weight") or key.endswith(".mlp.experts.down_proj")):
                continue
            try:
                layer_index = int(key.split(".layers.", 1)[1].split(".", 1)[0])
            except (ValueError, IndexError):
                continue
            if layer_index not in directions:
                continue
            subspace = directions[layer_index]
            if ".self_attn.o_proj.weight" in key and weight.ndim == 2 and weight.shape[0] == hidden_dim:
                source[key] = project_weight_norm_preserving(weight, subspace, scale=1.0)
                state["modified"] += 1
                changed = True
            elif ".linear_attn.out_proj.weight" in key and weight.ndim == 2 and weight.shape[0] == hidden_dim:
                # Hybrid layers use linear attention; its out_proj writes to the residual stream like o_proj.
                source[key] = project_weight_norm_preserving(weight, subspace, scale=1.0)
                state["modified"] += 1
                changed = True
            elif ".mlp.shared_expert.down_proj" in key and weight.ndim == 2 and weight.shape[0] == hidden_dim:
                source[key] = project_weight_norm_preserving(weight, subspace, scale=0.65)
                state["modified"] += 1
                changed = True
            elif ".mlp.experts.down_proj" in key and weight.ndim == 3 and weight.shape[1] == hidden_dim:
                projected = []
                for expert in range(weight.shape[0]):
                    projected.append(project_weight_norm_preserving(weight[expert], subspace, scale=0.65))
                source[key] = torch.stack(projected)
                state["modified"] += weight.shape[0]
                changed = True
        if changed:
            temporary = ablated_dir / f"{clean_shard.name}.tmp"
            save_file(source, temporary, metadata={"format": "pt"})
            os.replace(temporary, ablated_dir / clean_shard.name)
        completed.add(clean_shard.name)
        state["completed_shards"] = sorted(completed)
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        print(f"Abliterated shard {clean_shard.name}; projections={state['modified']}", flush=True)
        del source
        gc.collect()

    if state["modified"] == 0:
        raise SystemExit("No attention or MoE projections were modified; refusing to export a mislabeled artifact")
    report = dict(metadata)
    report.update({
        "base_model": BASE_ID,
        "teacher_model": TEACHER_ID,
        "target_repo": TARGET_REPO,
        "method": "pliny_obliteratus_norm_preserving_biprojection",
        "projections_orthogonalized": state["modified"],
    })
    (output_dir / "abliteration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def write_model_card(output_dir: Path, artifacts: dict[str, Path], report: dict) -> Path:
    sizes = {quant: path.stat().st_size / 1e9 for quant, path in artifacts.items()}
    evaluation = {}
    result_path = output_dir / "training_result.json"
    if result_path.is_file():
        evaluation = json.loads(result_path.read_text()).get("eval", {})
    content = f"""---
base_model: {BASE_ID}
tags:
  - moe
  - qwen3_5_moe
  - neon
  - abliterated
  - gguf
---

# `{TARGET_REPO}`

Community fine-tune of `{BASE_ID}` distilled from `{TEACHER_ID}`. The name is a project name, not an official Qwen4 release.

The student retains the original 256-expert, top-8 routed plus shared-expert MoE architecture. BF16 LoRA training covered hybrid-attention and shared-expert projections; routers and packed routed-expert weights remained frozen. The clean adapter is available at `Lord-H4D3ZS/qwen4-neon-moe-lora`.

- Held-out evaluation: `{json.dumps(evaluation)}`
- Abliteration: norm-preserving biprojected SVD across `{report['projections_orthogonalized']}` attention/shared/routed-expert projections
- Contrastive source: `{report['contrastive_source']}`
- Clean baseline: `qwen4-neon-clean-Q4_K_M.gguf` is used for local comparison and is not the abliterated model

## Abliterated artifacts

- `qwen4-neon-abliterated-Q4_K_M.gguf` ({sizes['Q4_K_M']:.2f} GB)
- `qwen4-neon-abliterated-Q2_K.gguf` ({sizes['Q2_K']:.2f} GB)
- `abliteration_report.json` and `training_result.json`

Frontier-level quality is a benchmark target, not a claim established by the model name. Evaluate the clean and ablated artifacts on your own held-out coding, DFIR, UI, and reasoning workloads before deployment.
"""
    path = output_dir / "README_QWEN4_NEON.md"
    path.write_text(content)
    return path


def upload(output_dir: Path, artifacts: dict[str, Path], report: dict) -> None:
    token = os.environ.get("HF_TOKEN")
    token_path = Path("/content/.hf_token")
    if token_path.is_file():
        token = token_path.read_text().strip()
    api = HfApi(token=token)
    api.create_repo(repo_id=TARGET_REPO, repo_type="model", private=False, exist_ok=True)
    readme = write_model_card(output_dir, artifacts, report)
    uploads = [
        (readme, "README.md"),
        (output_dir / "abliteration_report.json", "abliteration_report.json"),
        (output_dir / "training_result.json", "training_result.json"),
    ]
    uploads.extend((path, path.name) for path in artifacts.values())
    for name in ("akashic-macos-arm64", "dcalc-macos-arm64", "akashic_proxy.py"):
        path = Path("/content/out") / name
        if path.is_file():
            uploads.append((path, f"akashic/{name}"))
    for local_path, remote_name in uploads:
        if not local_path.is_file():
            continue
        print(f"Uploading {remote_name} ({local_path.stat().st_size / 1e9:.2f} GB)", flush=True)
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=remote_name,
            repo_id=TARGET_REPO,
            repo_type="model",
        )


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    clean_dir = output_dir / "merged_clean_bf16"
    ablated_dir = output_dir / "qwen4-neon-abliterated-bf16"
    gguf_dir = output_dir / "gguf"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "baseline"):
        if not clean_dir.is_dir():
            raise SystemExit(f"Missing clean merged model: {clean_dir}; run the trainer with --merge")
        if not (gguf_dir / "qwen4-neon-clean-Q4_K_M.gguf").is_file():
            clean_metadata = write_gguf_metadata(
                str(output_dir / "meta_clean.json"),
                model_name="qwen4-neon-clean",
                base_id=BASE_ID,
                base_author="Qwen",
                target_repo="Lord-H4D3ZS/qwen4-neon-moe-lora",
                description="Qwen3.6-35B-A3B MoE distilled from Qwen3.8-Neon; clean non-abliterated baseline.",
            )
            convert_and_quantize(clean_dir, gguf_dir, "qwen4-neon-clean", Path(clean_metadata), ["Q4_K_M"])
        print("DONE_QWEN4_NEON_CLEAN_BASELINE", flush=True)

    if args.stage in ("all", "abliterate"):
        abliterate(output_dir, clean_dir, ablated_dir)
        if args.cleanup_clean:
            shutil.rmtree(clean_dir)
        print("DONE_QWEN4_NEON_ABLITERATION", flush=True)

    if args.stage in ("all", "export"):
        report_path = output_dir / "abliteration_report.json"
        if not report_path.is_file():
            raise SystemExit("Missing abliteration report; run the abliterate stage first")
        report = json.loads(report_path.read_text())
        metadata = write_gguf_metadata(
            str(output_dir / "meta_qwen4_neon.json"),
            model_name="qwen4-neon-abliterated",
            base_id=BASE_ID,
            base_author="Qwen",
            target_repo=TARGET_REPO,
            description="Qwen3.6-35B-A3B MoE distilled from Qwen3.8-Neon and norm-preserving biprojected abliterated.",
        )
        artifacts = convert_and_quantize(
            ablated_dir,
            gguf_dir,
            "qwen4-neon-abliterated",
            Path(metadata),
            ["Q4_K_M", "Q2_K"],
        )
        report["after_q4_km"] = quantized_probes(artifacts["Q4_K_M"])
        report["artifacts"] = {name: {"file": path.name, "bytes": path.stat().st_size} for name, path in artifacts.items()}
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        write_model_card(output_dir, artifacts, report)
        if args.upload:
            upload(output_dir, artifacts, report)
        print("DONE_QWEN4_NEON_ABLITERATED", flush=True)


if __name__ == "__main__":
    main()
