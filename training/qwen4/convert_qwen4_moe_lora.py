#!/usr/bin/env python3
"""Convert Unsloth/PEFT Qwen4-35B-A3B MoE LoRA adapters to llama.cpp GGUF LoRA format.

Handles two gaps in upstream llama.cpp/convert_lora_to_gguf.py for Qwen4-35B-A3B (qwen4exp):
1. Unsloth/PEFT fused 3D MoE expert ParamWrapper tensors (`target_parameters`:
   `mlp.experts.gate_up_proj` + `mlp.experts.down_proj`, stored as nested `.base_layer`
   with `lora_A` grouped_by_expert `[E*R, in]` and `lora_B` rank_major `[out, R*E]`).
   Unpacks them into 3D per-expert LoRA tensors and splits `gate_up_proj` into
   `ffn_gate_exps` + `ffn_up_exps` (plus `ffn_down_exps`).
2. Qwen4Exp shared-input merged linear-attention weights (`blk.{il}.attn_qkv_gate.weight`):
   Base non-FP8 qwen4exp GGUF models merge `in_proj_qkv` + `in_proj_z` into `attn_qkv_gate`.
   This converter merges the two V-reordered LoRAs via exact block-diagonal rank-sum
   factorization with sqrt(r_merged / r_i) scaling on both A and B so llama.cpp's
   per-tensor `scale = alpha / b->ne[0]` reproduces `[dW_qkv ; dW_gate]` exactly.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator, cast

import torch
from torch import Tensor

logger = logging.getLogger("qwen4-moe-lora-to-gguf")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert Unsloth Qwen4 MoE PEFT LoRA to GGUF")
    p.add_argument(
        "--lora-dir",
        type=Path,
        required=True,
        help="Directory containing adapter_config.json and adapter_model.safetensors",
    )
    p.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=Path("llama.cpp"),
        help="Path to llama.cpp checkout containing convert_lora_to_gguf.py and gguf-py/",
    )
    p.add_argument(
        "--base-model-id",
        type=str,
        default=None,
        help="HF base model ID (defaults to base_model_name_or_path in adapter_config.json)",
    )
    p.add_argument(
        "--base-gguf",
        type=Path,
        default=None,
        help="Optional base GGUF (shard 1 if split) to cross-check every LoRA tensor name & shape",
    )
    p.add_argument(
        "--outfile",
        type=Path,
        required=True,
        help="Output GGUF LoRA path",
    )
    p.add_argument(
        "--outtype",
        type=str,
        choices=["f32", "f16", "bf16", "q8_0"],
        default="f16",
        help="Output tensor dtype (default: f16)",
    )
    p.add_argument(
        "--no-merge-qkv-gate",
        action="store_true",
        help="Keep attn_qkv and attn_gate separate (for unmerged FP8 base GGUFs)",
    )
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=True,
        help="Pass trust_remote_code=True when loading HF base config",
    )
    return p.parse_args()


def unpack_fused_expert_lora(
    lora_A: Tensor,
    lora_B: Tensor,
    num_experts: int,
    rank: int,
    lora_A_layout: str = "grouped_by_expert",
    lora_B_layout: str = "rank_major",
) -> tuple[Tensor, Tensor]:
    """Unpack Unsloth/PEFT 2D fused expert LoRA tensors into 3D (E, R, in) & (E, out, R)."""
    if lora_A_layout != "grouped_by_expert":
        raise ValueError(f"Unsupported lora_A_layout: {lora_A_layout!r}")
    if lora_A.ndim != 2 or lora_A.shape[0] != num_experts * rank:
        raise ValueError(
            f"Unexpected fused expert lora_A shape {tuple(lora_A.shape)} for E={num_experts}, R={rank}"
        )
    A_3d = lora_A.reshape(num_experts, rank, lora_A.shape[1]).contiguous()

    if lora_B_layout == "rank_major":
        if lora_B.ndim != 2 or lora_B.shape[1] != rank * num_experts:
            raise ValueError(
                f"Unexpected rank_major lora_B shape {tuple(lora_B.shape)} for E={num_experts}, R={rank}"
            )
        # PEFT / Unsloth rank_major: (out, R, E) -> permute to (E, out, R)
        B_3d = lora_B.reshape(lora_B.shape[0], rank, num_experts).permute(2, 0, 1).contiguous()
    elif lora_B_layout == "grouped_by_expert":
        if lora_B.ndim == 3 and lora_B.shape[1] == num_experts and lora_B.shape[2] == rank:
            B_3d = lora_B.permute(1, 0, 2).contiguous()
        elif lora_B.ndim == 2 and lora_B.shape[1] == num_experts * rank:
            B_3d = lora_B.reshape(lora_B.shape[0], num_experts, rank).permute(1, 0, 2).contiguous()
        else:
            raise ValueError(
                f"Unexpected grouped_by_expert lora_B shape {tuple(lora_B.shape)} for E={num_experts}, R={rank}"
            )
    else:
        raise ValueError(f"Unsupported lora_B_layout: {lora_B_layout!r}")

    return A_3d, B_3d


def merge_shared_input_loras(
    A0: Tensor, B0: Tensor, A1: Tensor, B1: Tensor
) -> tuple[Tensor, Tensor]:
    """Exact block-diagonal merge of two rank-(r0, r1) LoRAs sharing the same input.

    llama.cpp computes `scale = alpha / b->ne[0]` per tensor, where `b->ne[0] = r_m = r0 + r1`.
    Scaling (A0, B0) by sqrt(r_m / r0) and (A1, B1) by sqrt(r_m / r1) ensures:
      (alpha / r_m) * B_m @ A_m = [(alpha / r0) * B0 @ A0 ; (alpha / r1) * B1 @ A1]
    exact for all adapter_scale and alpha, while keeping A and B magnitudes balanced for F16.
    """
    assert A0.ndim == 2 and B0.ndim == 2 and A1.ndim == 2 and B1.ndim == 2
    assert A0.shape[1] == A1.shape[1], f"Input dim mismatch: {A0.shape} vs {A1.shape}"
    r0, r1 = A0.shape[0], A1.shape[0]
    r_m = r0 + r1
    s0 = math.sqrt(r_m / r0)
    s1 = math.sqrt(r_m / r1)

    A_m = torch.cat([A0.float() * s0, A1.float() * s1], dim=0).contiguous()
    B_m = torch.zeros((B0.shape[0] + B1.shape[0], r_m), dtype=torch.float32)
    B_m[: B0.shape[0], :r0] = B0.float() * s0
    B_m[B0.shape[0] :, r0:] = B1.float() * s1
    return A_m, B_m


def run_math_self_tests(alpha: float) -> None:
    """Verify unpack_fused_expert_lora and merge_shared_input_loras against reference math."""
    torch.manual_seed(42)
    E, R, H, I = 8, 4, 16, 12
    A_ref = torch.randn(E, R, H)
    B_ref = torch.randn(E, 2 * I, R)
    A_flat = A_ref.reshape(E * R, H)
    B_flat = B_ref.permute(1, 2, 0).reshape(2 * I, R * E)
    A_unp, B_unp = unpack_fused_expert_lora(A_flat, B_flat, E, R, "grouped_by_expert", "rank_major")
    assert torch.allclose(A_unp, A_ref, atol=0, rtol=0), "A unpack mismatch"
    assert torch.allclose(B_unp, B_ref, atol=0, rtol=0), "B rank_major unpack mismatch"
    for e in range(E):
        b_col_slice = B_flat[:, slice(e, E * R, E)]
        assert torch.allclose(B_unp[e], b_col_slice, atol=0, rtol=0), f"Expert {e} slice mismatch"

    A0, B0 = torch.randn(16, 64) * 0.02, torch.randn(128, 16) * 0.02
    A1, B1 = torch.randn(16, 64) * 0.02, torch.randn(64, 16) * 0.02
    A_m, B_m = merge_shared_input_loras(A0, B0, A1, B1)
    x = torch.randn(64, 5)
    y_ref = torch.cat([(alpha / 16) * (B0 @ (A0 @ x)), (alpha / 16) * (B1 @ (A1 @ x))], dim=0)
    y_got = (alpha / A_m.shape[0]) * (B_m @ (A_m @ x))
    err_f32 = (y_ref - y_got).abs().max().item()
    assert err_f32 < 1e-5, f"Merged LoRA F32 error too large: {err_f32}"

    y_f16 = (alpha / A_m.shape[0]) * (B_m.half().float() @ (A_m.half().float() @ x))
    err_f16 = (y_ref - y_f16).abs().max().item()
    logger.info(
        "Math self-tests PASSED (rank_major exact=0.0, merged_qkv_gate max_err_f32=%.2e, max_err_f16=%.2e)",
        err_f32,
        err_f16,
    )


def verify_against_base_gguf(lora_gguf: Path, base_gguf: Path) -> None:
    """Verify every LoRA tensor pair matches a tensor in the base GGUF shards with exact GGML shapes."""
    import glob
    import gguf

    stem = base_gguf.name
    if "-00001-of-" in stem:
        pattern = str(base_gguf.parent / (stem.split("-00001-of-")[0] + "-*-of-*.gguf"))
        base_files = sorted(glob.glob(pattern))
    else:
        base_files = [str(base_gguf)]

    base_tensors: dict[str, tuple[int, ...]] = {}
    base_arch = None
    for idx, bf in enumerate(base_files):
        r = gguf.GGUFReader(bf)
        if idx == 0:
            base_arch = r.get_field("general.architecture").contents()
        for t in r.tensors:
            base_tensors[t.name] = tuple(int(x) for x in t.shape)

    lr = gguf.GGUFReader(str(lora_gguf))
    lora_arch = lr.get_field("general.architecture").contents()
    lora_type = lr.get_field("adapter.type").contents()
    lora_alpha = lr.get_field("adapter.lora.alpha").contents()
    assert lora_arch == base_arch, f"Arch mismatch: lora={lora_arch!r} vs base={base_arch!r}"
    assert lora_type == "lora", f"Unexpected adapter.type={lora_type!r}"

    pairs: dict[str, dict[str, tuple[int, ...]]] = {}
    for t in lr.tensors:
        shape = tuple(int(x) for x in t.shape)
        if t.name.endswith(".lora_a"):
            pairs.setdefault(t.name[: -len(".lora_a")], {})["a"] = shape
        elif t.name.endswith(".lora_b"):
            pairs.setdefault(t.name[: -len(".lora_b")], {})["b"] = shape
        else:
            raise AssertionError(f"Unexpected LoRA tensor name: {t.name}")

    checked_2d = 0
    checked_3d = 0
    for name, ab in sorted(pairs.items()):
        assert "a" in ab and "b" in ab, f"Incomplete LoRA pair for {name}"
        assert name in base_tensors, f"LoRA tensor {name!r} NOT FOUND in base GGUF!"
        base_ne = base_tensors[name]
        a_ne = ab["a"]
        b_ne = ab["b"]
        assert len(base_ne) == len(a_ne) == len(b_ne), f"Rank mismatch for {name}: base={base_ne} a={a_ne} b={b_ne}"
        assert base_ne[0] == a_ne[0], f"{name}: base ne[0]={base_ne[0]} != a ne[0]={a_ne[0]}"
        assert base_ne[1] == b_ne[1], f"{name}: base ne[1]={base_ne[1]} != b ne[1]={b_ne[1]}"
        assert a_ne[1] == b_ne[0], f"{name}: a ne[1]={a_ne[1]} != b ne[0]={b_ne[0]}"
        if len(base_ne) == 3:
            assert base_ne[2] == a_ne[2] == b_ne[2], f"{name}: expert dim mismatch base={base_ne} a={a_ne} b={b_ne}"
            checked_3d += 1
        else:
            checked_2d += 1

    logger.info(
        "Base GGUF verification PASSED against %d shard(s): arch=%s, alpha=%.1f, %d pairs (%d 2D + %d 3D MoE = %d tensors)",
        len(base_files),
        lora_arch,
        float(lora_alpha),
        len(pairs),
        checked_2d,
        checked_3d,
        len(pairs) * 2,
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    llama_dir = args.llama_cpp_dir.resolve()
    sys.path.insert(0, str(llama_dir))
    sys.path.insert(1, str(llama_dir / "gguf-py"))

    import gguf
    from safetensors.torch import safe_open
    from conversion import ModelType, get_model_architecture, get_model_class
    import convert_lora_to_gguf as clg

    dir_lora = args.lora_dir.resolve()
    lparams: dict[str, Any] = json.loads((dir_lora / "adapter_config.json").read_text(encoding="utf-8"))
    alpha = float(lparams["lora_alpha"])
    rank = int(lparams["r"])

    run_math_self_tests(alpha)

    hf_token_path = Path.home() / ".cache" / "huggingface" / "token"
    if not os.environ.get("HF_TOKEN") and hf_token_path.is_file():
        os.environ["HF_TOKEN"] = hf_token_path.read_text(encoding="utf-8").strip()

    base_model_id = args.base_model_id or lparams["base_model_name_or_path"]
    logger.info("Loading HF base model config: %s", base_model_id)
    hparams, dir_base_model = clg.load_hparams_from_hf(base_model_id, args.trust_remote_code)

    model_arch = get_model_architecture(hparams, ModelType.TEXT)
    model_class = get_model_class(model_arch)
    logger.info("Using llama.cpp model architecture: %s (%s)", model_arch, model_class.__name__)

    text_cfg = hparams.get("text_config", hparams)
    num_experts = int(text_cfg.get("num_experts") or text_cfg.get("num_local_experts"))
    hidden_size = int(text_cfg["hidden_size"])
    moe_inter = int(text_cfg["moe_intermediate_size"])
    logger.info("Base dims: num_experts=%d, hidden=%d, moe_inter=%d, rank=%d, alpha=%.1f",
                num_experts, hidden_size, moe_inter, rank, alpha)

    target_params: list[str] = lparams.get("target_parameters") or []
    fused_meta: dict[str, Any] = (
        lparams.get("unsloth_fused_expert_lora")
        or lparams.get("auto_mapping", {}).get("unsloth_fused_expert_lora")
        or {}
    )
    lora_A_layout = fused_meta.get("lora_A_layout", "grouped_by_expert")
    default_B_layout = fused_meta.get("lora_B_layout", lparams.get("lora_B_layout", "rank_major"))
    param_meta = fused_meta.get("parameters", {})

    class FixedLoraTorchTensor(clg.LoraTorchTensor):
        @property
        def ndim(self) -> int:
            return len(self.shape)

        def __getitem__(self, indices):
            if isinstance(indices, tuple) and any(i is Ellipsis for i in indices):
                n_missing = len(self.shape) - (len(indices) - 1)
                expanded = []
                for idx in indices:
                    if idx is Ellipsis:
                        expanded.extend([slice(None, None)] * n_missing)
                    else:
                        expanded.append(idx)
                indices = tuple(expanded)
            res = super().__getitem__(indices)
            return FixedLoraTorchTensor(res._lora_A, res._lora_B)

        def contiguous(self):
            return FixedLoraTorchTensor(self._lora_A.contiguous(), self._lora_B.contiguous())

        def to(self, *a, **kw):
            return FixedLoraTorchTensor(self._lora_A.to(*a, **kw), self._lora_B.to(*a, **kw))

    input_safetensors = dir_lora / "adapter_model.safetensors"
    if not input_safetensors.is_file():
        raise FileNotFoundError(f"Missing {input_safetensors}")

    ftype_map = {
        "f32": gguf.LlamaFileType.ALL_F32,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "bf16": gguf.LlamaFileType.MOSTLY_BF16,
        "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
    }
    ftype = ftype_map[args.outtype]
    merge_qkv_gate = not args.no_merge_qkv_gate

    expert_param_names = [tp.split(".")[-1] for tp in target_params if "mlp.experts." in tp]
    nesting_to_param: dict[int, str] = {}
    depth = len(expert_param_names)
    for idx, pname in enumerate(expert_param_names):
        nesting_to_param[depth - 1 - idx] = pname
    logger.info("PEFT ParamWrapper expert nesting map (base_layer count -> param): %s", nesting_to_param)

    with torch.inference_mode():
        class Qwen4MoeLoraModel(model_class):  # type: ignore[misc]
            model_arch = model_class.model_arch

            def __init__(self, *a, dir_lora_model: Path, lora_alpha: float, **kw):
                super().__init__(*a, **kw)
                self.dir_model_card = dir_lora_model
                self.lora_alpha = float(lora_alpha)
                self._lora_merge_parts: dict[tuple[int, gguf.MODEL_TENSOR], dict[int, clg.LoraTorchTensor]] = {}
                self._unpacked_experts_count = 0
                self._merged_qkv_gate_count = 0

            def set_vocab(self):
                pass

            def set_type(self):
                self.gguf_writer.add_type(gguf.GGUFType.ADAPTER)
                self.gguf_writer.add_string(gguf.Keys.Adapter.TYPE, "lora")

            def set_gguf_parameters(self):
                self.gguf_writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, self.lora_alpha)

            def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
                return ()

            def get_tensors(self) -> Iterator[tuple[str, Tensor]]:
                key_pairs: dict[str, dict[str, str]] = {}
                with safe_open(str(input_safetensors), framework="pt", device="cpu") as sf:
                    for k in sf.keys():
                        base_name = clg.get_base_tensor_name(k)
                        is_a = ".lora_A.weight" in k
                        is_b = ".lora_B.weight" in k
                        if not is_a and not is_b:
                            raise ValueError(f"Unexpected non-LoRA tensor in adapter: {k}")
                        key_pairs.setdefault(base_name, {})["A" if is_a else "B"] = k

                    for raw_base_name, ab_keys in sorted(key_pairs.items()):
                        assert "A" in ab_keys and "B" in ab_keys, f"Missing A/B for {raw_base_name}"
                        A = sf.get_tensor(ab_keys["A"])
                        B = sf.get_tensor(ab_keys["B"])
                        if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
                            raise ValueError(f"Non-finite values in {raw_base_name}")

                        data_gen = lambda g=A: g  # noqa: E731
                        titem = self.filter_tensors((raw_base_name, data_gen))
                        if titem is None:
                            continue
                        base_name, _ = titem

                        if ".mlp.experts." in base_name and (
                            base_name.endswith(".mlp.experts.weight")
                            or base_name.endswith(".base_layer.weight")
                        ):
                            prefix, _, suffix = base_name.partition(".mlp.experts.")
                            n_base = suffix.split(".").count("base_layer")
                            param_short = nesting_to_param.get(n_base)
                            if param_short is None:
                                raise ValueError(
                                    f"Cannot resolve ParamWrapper nesting depth {n_base} for {base_name}"
                                )
                            if param_short == "gate_up_proj":
                                assert A.shape == (num_experts * rank, hidden_size), (
                                    f"gate_up_proj A shape mismatch: {A.shape}"
                                )
                                assert B.shape == (2 * moe_inter, rank * num_experts), (
                                    f"gate_up_proj B shape mismatch: {B.shape}"
                                )
                            elif param_short == "down_proj":
                                assert A.shape == (num_experts * rank, moe_inter), (
                                    f"down_proj A shape mismatch: {A.shape}"
                                )
                                assert B.shape == (hidden_size, rank * num_experts), (
                                    f"down_proj B shape mismatch: {B.shape}"
                                )
                            else:
                                raise ValueError(f"Unexpected fused expert param: {param_short}")

                            b_layout = param_meta.get(param_short, {}).get("lora_B_layout", default_B_layout)
                            A_3d, B_3d = unpack_fused_expert_lora(
                                A, B, num_experts, rank, lora_A_layout, b_layout
                            )
                            resolved_name = f"{prefix}.mlp.experts.{param_short}.weight"
                            self._unpacked_experts_count += 1
                            yield (resolved_name, cast(Tensor, FixedLoraTorchTensor(A_3d, B_3d)))
                        else:
                            yield (base_name, cast(Tensor, FixedLoraTorchTensor(A, B)))

            def _merge_shared_input(
                self, new_name: str, data: Tensor, bid: int | None
            ) -> Iterable[tuple[str, Tensor]]:
                if merge_qkv_gate and bid is not None and isinstance(data, clg.LoraTorchTensor):
                    layer_types = self.hparams.get("layer_types")
                    if layer_types is None:
                        is_linear = (
                            bid < self.hparams["num_hidden_layers"]
                            and (bid + 1) % self.hparams.get("full_attention_interval", 4) != 0
                        )
                    else:
                        is_linear = bid < len(layer_types) and layer_types[bid] == "linear_attention"

                    if is_linear:
                        parts = (gguf.MODEL_TENSOR.ATTN_QKV, gguf.MODEL_TENSOR.ATTN_GATE)
                        for idx, part in enumerate(parts):
                            if self.match_model_tensor_name(new_name, part, bid):
                                key = (bid, gguf.MODEL_TENSOR.ATTN_QKV_GATE)
                                halves = self._lora_merge_parts.setdefault(key, {})
                                halves[idx] = data
                                if len(halves) == 2:
                                    del self._lora_merge_parts[key]
                                    A0, B0 = halves[0].get_lora_A_B()
                                    A1, B1 = halves[1].get_lora_A_B()
                                    A_m, B_m = merge_shared_input_loras(A0, B0, A1, B1)
                                    self._merged_qkv_gate_count += 1
                                    merged_name = self.format_tensor_name(
                                        gguf.MODEL_TENSOR.ATTN_QKV_GATE, bid, ".weight"
                                    )
                                    yield (merged_name, cast(Tensor, FixedLoraTorchTensor(A_m, B_m)))
                                return

                yield from super()._merge_shared_input(new_name, data, bid)

            def modify_tensors(
                self, data_torch: Tensor, name: str, bid: int | None
            ) -> Iterable[tuple[str, Tensor]]:
                dest = list(super().modify_tensors(data_torch, name, bid))
                for dest_name, dest_data in dest:
                    assert isinstance(dest_data, clg.LoraTorchTensor), (
                        f"Expected LoraTorchTensor for {dest_name}, got {type(dest_data)}"
                    )
                    lora_a, lora_b = dest_data.get_lora_A_B()
                    yield (dest_name + ".lora_a", lora_a)
                    yield (dest_name + ".lora_b", lora_b)

            def prepare_tensors(self):
                super().prepare_tensors()
                if self._lora_merge_parts:
                    raise ValueError(
                        f"Unmerged LoRA attn_qkv/attn_gate halves remaining: {sorted(self._lora_merge_parts)}"
                    )
                logger.info(
                    "Conversion summary: unpacked %d fused MoE expert pairs, merged %d attn_qkv_gate pairs",
                    self._unpacked_experts_count,
                    self._merged_qkv_gate_count,
                )

        args.outfile.parent.mkdir(parents=True, exist_ok=True)
        model_instance = Qwen4MoeLoraModel(
            dir_base_model,
            ftype,
            args.outfile,
            is_big_endian=False,
            use_temp_file=False,
            eager=True,
            dry_run=False,
            dir_lora_model=dir_lora,
            lora_alpha=alpha,
            hparams=hparams,
            remote_hf_model_id=base_model_id,
        )

        logger.info("Writing GGUF LoRA to %s (outtype=%s)...", args.outfile, args.outtype)
        model_instance.write()
        size_mb = args.outfile.stat().st_size / (1024 * 1024)
        logger.info("Successfully exported %s (%.1f MiB)", args.outfile, size_mb)

    if args.base_gguf is not None:
        verify_against_base_gguf(args.outfile, args.base_gguf)


if __name__ == "__main__":
    main()
