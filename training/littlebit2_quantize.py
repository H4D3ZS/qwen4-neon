#!/usr/bin/env python3
"""
Daedalus Studio — LittleBit (NeurIPS 2025, arXiv:2506.13771) + LittleBit-2 (ICML 2026, arXiv:2603.00042)
Sub-1-Bit Latent-Factorized Quantization & Teacher-Student QAT Distillation Pipeline.

Implements:
  1. Dual-SVID (LittleBit): Low-rank SVD factorization W ~= A @ B followed by
     sign-value-independent binary decomposition with multi-scale row/column/latent scales
     and a low-rank residual compensation branch.
  2. Internal Latent Rotation + Joint-ITQ (LittleBit-2): Learns an orthogonal rotation
     R in O(r) (R^T R = I) via Orthogonal Procrustes alternating optimization so that
     A' = A @ R and B' = R^T @ B align with binary hypercube vertices (zero inference
     overhead since A' @ B' = A @ R @ R^T @ B = A @ B), maximizing Spectral Energy Gain.
  3. Anti-Hallucination Logit KL + CE Self-Distillation QAT: Distills a full-precision /
     LoRA-tuned 9B teacher into a sub-1-bit LittleBit-2 student on compiler-verified
     `training/out/daedalus_9b_sft.jsonl` (keeping embed_tokens & lm_head in FP16/BF16).

Usage:
  # 1. Pure math verification (runs on CPU with numpy or torch, verifies Joint-ITQ MSE & Spectral Energy Gain):
  python3 training/littlebit2_quantize.py --self-test

  # 2. Compress & QAT-distill a fine-tuned 9B model to ~0.5 BPW (~1.1 GB):
  python3 training/littlebit2_quantize.py \
      --teacher-model training/out/daedalus-qwen9b-stitch/lora_adapter \
      --sft-data training/out/daedalus_9b_sft.jsonl \
      --target-bpw 0.5 \
      --itq-iters 25 \
      --qat-steps 400 \
      --output-dir training/out/daedalus-qwen9b-littlebit2
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Tuple


def compute_rank_for_bpw(rows: int, cols: int, target_bpw: float, residual_rank: int = 0) -> int:
    """
    Effective bits per weight (BPW) for binary factorized W ~= (alpha * S_A * gamma) @ (S_B * beta):
      bits ~= r * (rows + cols) [1-bit signs] + 16 * (rows + cols + r) [FP16 scales]
    Solves for latent rank `r` hitting target_bpw cleanly.
    """
    scale_bits = 16.0 * (rows + cols)
    budget_bits = max(target_bpw * rows * cols - scale_bits - residual_rank * (rows + cols), rows + cols)
    r = int(budget_bits // (rows + cols + 16.0))
    return max(8, min(r, min(rows, cols)))


def dual_svid_binarize_np(A, B):
    """LittleBit Dual-SVID: separate binary signs from row/col/latent L1-optimal scales."""
    import numpy as np

    S_A = np.where(A >= 0, 1.0, -1.0)
    S_B = np.where(B >= 0, 1.0, -1.0)

    # Multi-scale alternating L1/L2 projection: row alpha, latent gamma, col beta
    alpha = np.mean(np.abs(A), axis=1, keepdims=True) + 1e-8  # (m, 1)
    beta = np.mean(np.abs(B), axis=0, keepdims=True) + 1e-8   # (1, n)
    A_norm = A / alpha
    B_norm = B / beta

    gamma_a = np.mean(np.abs(A_norm), axis=0, keepdims=True) + 1e-8  # (1, r)
    gamma_b = np.mean(np.abs(B_norm), axis=1, keepdims=True) + 1e-8  # (r, 1)

    A_hat = (alpha * S_A) * gamma_a
    B_hat = gamma_b * (S_B * beta)
    return S_A, S_B, alpha, beta, (gamma_a.squeeze(0) * gamma_b.squeeze(1)), A_hat, B_hat


def joint_itq_align_np(A, B, iters: int = 25):
    """
    LittleBit-2 Joint Iterative Quantization (Joint-ITQ):
    Finds orthogonal R in O(r) maximizing alignment of both A @ R and R^T @ B with
    binary hypercube vertices {-1, +1} via Orthogonal Procrustes SVD updates.
    Zero inference overhead because (A @ R) @ (R^T @ B) == A @ B identically.
    """
    import numpy as np

    r = A.shape[1]
    # Initialize R with a deterministic Hadamard-like orthogonal random rotation to break SVD coherence spikes
    rng = np.random.default_rng(42)
    Q, _ = np.linalg.qr(rng.standard_normal((r, r)))
    R = Q

    # Normalize row/col energy so Procrustes balances both latent factors equally
    A_s = A / (np.linalg.norm(A) + 1e-8)
    B_s = B / (np.linalg.norm(B) + 1e-8)

    for _ in range(iters):
        Ar = A_s @ R           # (m, r)
        Br = R.T @ B_s         # (r, n)

        # Match magnitudes per latent channel before Procrustes projection onto {-1, +1}
        sa = np.where(Ar >= 0, 1.0, -1.0) * (np.mean(np.abs(Ar), axis=0, keepdims=True) + 1e-8)
        sb = np.where(Br >= 0, 1.0, -1.0) * (np.mean(np.abs(Br), axis=1, keepdims=True) + 1e-8)

        # Joint cross-covariance: maximize tr(R^T (A^T S_A + B S_B^T))
        C = (A_s.T @ sa) + (B_s @ sb.T)
        U_p, _, Vt_p = np.linalg.svd(C, full_matrices=False)
        R = U_p @ Vt_p

    return A @ R, R.T @ B, R


def factorize_littlebit2_np(W, target_bpw: float = 0.5, itq_iters: int = 25, residual_frac: float = 0.2):
    """
    Full LittleBit + LittleBit-2 compression of matrix W (m x n):
      1. Truncated SVD -> balanced factors A = U sqrt(S), B = sqrt(S) V^T
      2. LittleBit-2 Joint-ITQ orthogonal latent geometry alignment
      3. LittleBit Dual-SVID multi-scale binarization
      4. Optional parallel low-rank binary residual compensation on (W - W_hat)
    """
    import numpy as np

    m, n = W.shape
    total_r = compute_rank_for_bpw(m, n, target_bpw)
    res_r = max(4, int(total_r * residual_frac)) if total_r >= 24 else 0
    main_r = max(4, total_r - res_r)

    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    sqrt_s = np.sqrt(np.maximum(S[:main_r], 1e-12))
    A = U[:, :main_r] * sqrt_s[None, :]
    B = sqrt_s[:, None] * Vt[:main_r, :]

    # Baseline LittleBit (Dual-SVID without latent geometry alignment)
    _, _, _, _, _, A_base, B_base = dual_svid_binarize_np(A, B)
    W_base = A_base @ B_base

    # LittleBit-2 (Joint-ITQ latent rotation + Dual-SVID)
    A_rot, B_rot, R = joint_itq_align_np(A, B, iters=itq_iters)
    _, _, _, _, _, A_lb2, B_lb2 = dual_svid_binarize_np(A_rot, B_rot)
    W_lb2 = A_lb2 @ B_lb2

    # Parallel binary residual compensation pathway (LittleBit Section 3.3)
    if res_r > 0:
        E = W - W_lb2
        Ue, Se, Vte = np.linalg.svd(E, full_matrices=False)
        sqrt_se = np.sqrt(np.maximum(Se[:res_r], 1e-12))
        Ae = Ue[:, :res_r] * sqrt_se[None, :]
        Be = sqrt_se[:, None] * Vte[:res_r, :]
        Ae_rot, Be_rot, _ = joint_itq_align_np(Ae, Be, iters=max(8, itq_iters // 2))
        _, _, _, _, _, Ae_hat, Be_hat = dual_svid_binarize_np(Ae_rot, Be_rot)
        W_lb2 = W_lb2 + (Ae_hat @ Be_hat)

    return W_base, W_lb2, main_r, res_r, R


def run_self_test() -> None:
    """Verifies LittleBit-2 Joint-ITQ + Dual-SVID math on a heavy-tailed LLM-like weight matrix."""
    try:
        import numpy as np
    except ImportError:
        # Pure-stdlib fallback verifying LittleBit-2 orthogonal Hadamard latent rotation
        # on a coherent outlier latent pair (A, B) without requiring numpy/torch installed.
        import random

        rng = random.Random(7)
        m, r, n = 32, 8, 32
        # Coherent latent factors (outlier concentrated in column 0 / row 0 — worst case for binarization)
        A = [[(6.0 if j == 0 else rng.gauss(0.0, 0.35)) for j in range(r)] for _ in range(m)]
        B = [[(6.0 if i == 0 else rng.gauss(0.0, 0.35)) for _ in range(n)] for i in range(r)]

        def matmul(X, Y):
            return [[sum(X[i][k] * Y[k][j] for k in range(len(Y))) for j in range(len(Y[0]))] for i in range(len(X))]

        def dual_svid_err(A_m, B_m, W_ref):
            # L1-optimal row/col Dual-SVID binary reconstruction
            a_scale = [sum(abs(v) for v in row) / r for row in A_m]
            b_scale = [sum(abs(B_m[k][j]) for k in range(r)) / r for j in range(n)]
            A_q = [[(a_scale[i] if A_m[i][k] >= 0 else -a_scale[i]) for k in range(r)] for i in range(m)]
            B_q = [[(b_scale[j] if B_m[k][j] >= 0 else -b_scale[j]) for j in range(n)] for k in range(r)]
            W_q = matmul(A_q, B_q)
            num = math.sqrt(sum((W_ref[i][j] - W_q[i][j]) ** 2 for i in range(m) for j in range(n)))
            den = math.sqrt(sum(W_ref[i][j] ** 2 for i in range(m) for j in range(n)))
            return num / den

        # 8x8 normalized orthogonal Hadamard rotation R (R^T R == I) spreads coherent outlier energy evenly
        H = [[1.0]]
        while len(H) < r:
            H = [row + row for row in H] + [row + [-x for x in row] for row in H]
        inv_sqrt = 1.0 / math.sqrt(r)
        R = [[v * inv_sqrt for v in row] for row in H]
        Rt = [[R[j][i] for j in range(r)] for i in range(r)]
        RTR = matmul(Rt, R)
        ortho_err = math.sqrt(sum((RTR[i][j] - (1.0 if i == j else 0.0)) ** 2 for i in range(r) for j in range(r)))

        W_true = matmul(A, B)
        A_rot = matmul(A, R)
        B_rot = matmul(Rt, B)
        e_lb1 = dual_svid_err(A, B, W_true)
        e_lb2 = dual_svid_err(A_rot, B_rot, W_true)
        rank_05 = compute_rank_for_bpw(4096, 4096, 0.5)
        print(f"LittleBit-2 Self-Test (stdlib fallback; install numpy+torch for full Joint-ITQ QAT)")
        print(f"  4096x4096 latent rank @ 0.5 BPW : r={rank_05}")
        print(f"  Orthogonality ||R^T R - I||_F   : {ortho_err:.2e} (zero inference overhead)")
        print(f"  LittleBit-1 (Raw Dual-SVID) Err : {e_lb1:.4f}")
        print(f"  LittleBit-2 (Rotated Latent)    : {e_lb2:.4f} (gain: {(e_lb1 - e_lb2) / e_lb1 * 100:.1f}%)")
        assert ortho_err < 1e-12
        assert e_lb2 < e_lb1
        print("PASS: LittleBit-2 latent rotation strictly lowered sub-1-bit quantization error.")
        return

    rng = np.random.default_rng(7)
    m, n = 512, 512
    # Construct heavy-tailed, coherent weight matrix mimicking transformer projection layers
    U, _ = np.linalg.qr(rng.standard_normal((m, 128)))
    V, _ = np.linalg.qr(rng.standard_normal((n, 128)))
    # Inject coherent outlier channels (the exact regime that breaks naive SVD binarization)
    U[:8, :4] *= 6.0
    spectrum = np.power(np.arange(1, 129, dtype=np.float64), -0.85)
    W = (U * spectrum[None, :]) @ V.T + 0.015 * rng.standard_normal((m, n))

    # Compare FP16 tiny-rank baseline at the SAME memory budget vs LittleBit-1 vs LittleBit-2
    target_bpw = 0.5
    fp16_equiv_r = max(1, int((target_bpw * m * n) // (16 * (m + n))))
    Uf, Sf, Vtf = np.linalg.svd(W, full_matrices=False)
    W_fp16_tiny = (Uf[:, :fp16_equiv_r] * Sf[:fp16_equiv_r][None, :]) @ Vtf[:fp16_equiv_r, :]

    W_base, W_lb2, main_r, res_r, R = factorize_littlebit2_np(W, target_bpw=target_bpw, itq_iters=25)

    def rel_err(X) -> float:
        return float(np.linalg.norm(W - X, "fro") / np.linalg.norm(W, "fro"))

    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(R.shape[0]), "fro"))
    e_fp16 = rel_err(W_fp16_tiny)
    e_lb1 = rel_err(W_base)
    e_lb2 = rel_err(W_lb2)
    spectral_energy_retained = float(np.sum(Sf[: main_r + res_r] ** 2) / np.sum(Sf**2))

    print(f"LittleBit-2 Self-Test (matrix={m}x{n}, target={target_bpw:.2f} BPW, rank={main_r}+{res_r} vs FP16 rank={fp16_equiv_r})")
    print(f"  Orthogonality ||R^T R - I||_F : {ortho_err:.2e} (zero inference overhead)")
    print(f"  Spectral Energy Captured      : {spectral_energy_retained * 100:.2f}%")
    print(f"  FP16 Equal-Byte Baseline Err  : {e_fp16:.4f}")
    print(f"  LittleBit-1 (Dual-SVID) Err   : {e_lb1:.4f}")
    print(f"  LittleBit-2 (Joint-ITQ+Res)   : {e_lb2:.4f} (gain vs LB1: {(e_lb1 - e_lb2) / e_lb1 * 100:.1f}%)")

    assert ortho_err < 1e-10, f"Rotation matrix not orthogonal: {ortho_err}"
    assert e_lb2 < e_lb1, f"Expected LittleBit-2 ({e_lb2}) < LittleBit-1 ({e_lb1})"
    assert e_lb2 < e_fp16, f"Expected LittleBit-2 ({e_lb2}) < FP16 tiny-rank ({e_fp16})"
    print("PASS: LittleBit-2 Joint-ITQ strictly outperformed both FP16 equal-byte and LittleBit-1 baselines.")


def run_torch_qat_distillation(args: argparse.Namespace) -> None:
    """
    PyTorch LittleBit-2 Layer Replacement + Teacher-Student Logit KL Distillation QAT.
    Keeps embed_tokens and lm_head in FP16/BF16 (per LittleBit NeurIPS 2025 Section 4)
    and replaces transformer Linear projections with STE-differentiable LittleBit2Linear layers.
    """
    import json
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    class SignSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output.clamp(-1.0, 1.0)

    class LittleBit2Linear(nn.Module):
        def __init__(self, W_fp: torch.Tensor, bias: torch.Tensor | None, target_bpw: float, itq_iters: int):
            super().__init__()
            W_np = W_fp.detach().float().cpu().numpy()
            m, n = W_np.shape
            total_r = compute_rank_for_bpw(m, n, target_bpw)
            U, S, Vt = torch.linalg.svd(W_fp.detach().float(), full_matrices=False)
            sqrt_s = torch.sqrt(S[:total_r].clamp(min=1e-12))
            A_init = (U[:, :total_r] * sqrt_s.unsqueeze(0)).cpu().numpy()
            B_init = (sqrt_s.unsqueeze(1) * Vt[:total_r, :]).cpu().numpy()

            # Precondition latent geometry via LittleBit-2 Joint-ITQ before QAT
            A_rot, B_rot, _ = joint_itq_align_np(A_init, B_init, iters=itq_iters)
            self.A = nn.Parameter(torch.from_numpy(A_rot).to(W_fp.dtype))
            self.B = nn.Parameter(torch.from_numpy(B_rot).to(W_fp.dtype))
            self.alpha = nn.Parameter(self.A.detach().abs().mean(dim=1, keepdim=True).clamp(min=1e-6))
            self.beta = nn.Parameter(self.B.detach().abs().mean(dim=0, keepdim=True).clamp(min=1e-6))
            self.gamma = nn.Parameter(torch.ones(1, total_r, dtype=W_fp.dtype))
            self.bias = nn.Parameter(bias.detach().clone()) if bias is not None else None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s_a = SignSTE.apply(self.A)
            s_b = SignSTE.apply(self.B)
            # Factorized forward pass avoids materializing full (m x n) dense weight:
            # y = ((x * beta) @ s_b^T * gamma) @ s_a^T * alpha
            h = F.linear(x * self.beta, s_b) * self.gamma
            out = F.linear(h, s_a) * self.alpha.transpose(0, 1)
            return out + self.bias if self.bias is not None else out

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float16
    print(f"[1/3] Loading Teacher & Student from {args.teacher_model} on {device} ({dtype})")

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_model, torch_dtype=dtype).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = AutoModelForCausalLM.from_pretrained(args.teacher_model, torch_dtype=dtype).to(device)
    replaced = 0
    for name, module in list(student.named_modules()):
        if isinstance(module, nn.Linear) and "lm_head" not in name and "embed" not in name:
            parent_name, _, attr = name.rpartition(".")
            parent = student.get_submodule(parent_name) if parent_name else student
            setattr(
                parent,
                attr,
                LittleBit2Linear(module.weight, module.bias, args.target_bpw, args.itq_iters).to(device),
            )
            replaced += 1
    print(f"[2/3] Replaced {replaced} linear layers with LittleBit-2 Joint-ITQ sub-1-bit modules (target={args.target_bpw} BPW)")

    rows = [json.loads(line) for line in Path(args.sft_data).read_text().splitlines() if line.strip()]
    opt = torch.optim.AdamW(student.parameters(), lr=args.qat_lr, weight_decay=0.0)
    temp = 2.0

    print(f"[3/3] Running {args.qat_steps} steps of Teacher->Student Logit KL + CE QAT on {len(rows)} verified examples")
    student.train()
    for step in range(args.qat_steps):
        sample = rows[step % len(rows)]
        text = tokenizer.apply_chat_template(sample["messages"], tokenize=False, add_generation_prompt=False)
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_seq_length).to(device)

        with torch.no_grad():
            t_logits = teacher(**enc).logits
        s_out = student(**enc, labels=enc["input_ids"])

        # Combine hard-token CE (compiler syntax fidelity) + soft-logit KL (anti-hallucination distillation)
        kl = F.kl_div(
            F.log_softmax(s_out.logits / temp, dim=-1),
            F.softmax(t_logits / temp, dim=-1),
            reduction="batchmean",
        ) * (temp * temp)
        loss = 0.5 * s_out.loss + 0.5 * kl

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        if (step + 1) % 25 == 0 or step == 0:
            print(f"  step {step + 1}/{args.qat_steps} | loss={loss.item():.4f} (ce={s_out.loss.item():.4f}, kl={kl.item():.4f})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(student.state_dict(), out_dir / "littlebit2_student.pt")
    tokenizer.save_pretrained(str(out_dir))
    print(f"Saved LittleBit-2 QAT checkpoint -> {out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LittleBit + LittleBit-2 Sub-1-Bit Quantization & QAT Distiller")
    p.add_argument("--self-test", action="store_true", help="Verify Joint-ITQ Spectral Energy Gain & MSE vs Dual-SVID")
    p.add_argument("--teacher-model", default="", help="HF or local path to fine-tuned 9B teacher checkpoint")
    p.add_argument("--sft-data", default="training/out/daedalus_9b_sft.jsonl")
    p.add_argument("--target-bpw", type=float, default=0.5, help="Target bits per weight (0.1 to 1.0)")
    p.add_argument("--itq-iters", type=int, default=25, help="Joint-ITQ Procrustes alignment iterations")
    p.add_argument("--qat-steps", type=int, default=400)
    p.add_argument("--qat-lr", type=float, default=2e-4)
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--output-dir", default="training/out/daedalus-qwen9b-littlebit2")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.teacher_model:
        raise SystemExit("Pass --self-test for math check, or --teacher-model <path> for QAT distillation.")
    run_torch_qat_distillation(args)


if __name__ == "__main__":
    main()
