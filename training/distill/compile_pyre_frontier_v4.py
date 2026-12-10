#!/usr/bin/env python3
"""Unified streaming compiler for Pyre-Qwen4-35B Frontier v4 SFT mix.

Combines 5 pillars from verified, open Hugging Face datasets (Dec 2026) using streaming so
it never downloads tens of GBs of unused shards:
  1. CTF, Security & White-Box Vulnerability Audit (~22%)
  2. Native Qwen4-Max, Kimi-K3 & Verified SWE-smith Agentic Tooling (~30%)
  3. Rust, Tauri/Svelte Systems & 40-Language Polyglot Engineering (~20%)
  4. UI/UX, React/shadcn, Next.js, Flutter & WCAG 2.2 Design (~18%)
  5. Crypto / High-Effort Math Reasoning (DeepSeek-V4-Pro / Nemotron-v4) (~10%)

Outputs normalized JSONL (`messages_json`, `tools_json`, `source`, `has_thinking`) ready for
`train_qwen4_unsloth.py` (with Qwen4ChatEncoder assistant-only loss masking).

Usage:
  python compile_pyre_frontier_v4.py --output-dir /content/data/pyre-v4
  python compile_pyre_frontier_v4.py --output-dir ./data/pyre-v4 --scale 0.5
  python compile_pyre_frontier_v4.py --only ctf rust qwen4_max
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Callable

from datasets import load_dataset

MAX_CHARS = 24000
MAX_AGENTIC_CHARS = 40000
MIN_ANSWER_CHARS = 100
SEED = 3407

VENDOR_SYS = re.compile(
    r"\b(claude|anthropic|openai|chatgpt|gpt-?\d|gemini|google deepmind|opus|sonnet|grok|deepseek|qwen|mistral|kimi)\b",
    re.I,
)
SELF_ID = re.compile(
    r"\b(i am|i'm|as) (claude|chatgpt|gemini|gpt|grok|kimi|an ai (language )?model (developed|created|trained|made) by)\b",
    re.I,
)
REFUSAL = re.compile(
    r"^\s*(i'm sorry|i am sorry|i can(no|')t (help|assist|provide)|i cannot (help|assist|provide)|as an ai)",
    re.I,
)
ROLE_MAP = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "model": "assistant",
    "bot": "assistant",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}


def as_text(v: Any) -> str:
    if v is None:
        return ""
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def make_pair(user: Any, answer: Any, reasoning: Any = "", system: Any = "") -> dict | None:
    u, a, r, s = as_text(user).strip(), as_text(answer).strip(), as_text(reasoning).strip(), as_text(system).strip()
    if not u or not a:
        return None
    msgs = []
    if s:
        msgs.append({"role": "system", "content": s})
    msgs.append({"role": "user", "content": u})
    asst: dict[str, Any] = {"role": "assistant", "content": a}
    if r and len(u) + len(a) + len(r) <= MAX_CHARS:
        asst["reasoning_content"] = r
    msgs.append(asst)
    return {"messages": msgs, "tools": []}


def fence(code: Any, lang: str) -> str:
    c = as_text(code).strip()
    return c if c.startswith("```") else f"```{lang}\n{c}\n```"


# --- Schema-verified mappers -------------------------------------------------------------------

def map_messages(row: dict) -> dict | None:
    raw_msgs = row.get("messages") or row.get("conversations")
    if isinstance(raw_msgs, str):
        try:
            raw_msgs = json.loads(raw_msgs)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return None
    out = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role = ROLE_MAP.get(str(m.get("role") or m.get("from") or "").lower())
        if not role:
            continue
        content = as_text(m.get("content") if "content" in m else m.get("value"))
        item: dict[str, Any] = {"role": role, "content": content}
        for k in ("reasoning_content", "tool_calls", "tool_call_id", "name"):
            if m.get(k):
                item[k] = m[k]
        # Extract inline <think>...</think> into reasoning_content if not already split
        if role == "assistant" and "reasoning_content" not in item and content.lstrip().startswith("<think>"):
            mt = re.match(r"^\s*<think>([\s\S]*?)</think>\s*([\s\S]*)$", content)
            if mt:
                item["reasoning_content"] = mt.group(1).strip()
                item["content"] = mt.group(2).strip()
        out.append(item)
    tools = row.get("tools") or []
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            tools = []
    return {"messages": out, "tools": tools if isinstance(tools, list) else []}


def map_swe_smith(row: dict) -> dict | None:
    if row.get("resolved") is False:
        return None
    return map_messages(row)


def map_vuln_dpo(row: dict) -> dict | None:
    lang = as_text(row.get("lang")).strip()
    vuln = as_text(row.get("vulnerability")).strip()
    q = as_text(row.get("question")).strip()
    chosen = as_text(row.get("chosen")).strip()
    if not q or not chosen:
        return None
    header = f"[{lang} / {vuln}]\n" if (lang or vuln) else ""
    return make_pair(header + q, chosen, system=row.get("system") or "")


def map_instruct_io(row: dict) -> dict | None:
    inst = as_text(row.get("instruction") or row.get("prompt") or row.get("question")).strip()
    inp = as_text(row.get("input")).strip()
    out = as_text(row.get("output") or row.get("response") or row.get("completion") or row.get("answer")).strip()
    if not inst or not out:
        return None
    user = f"{inst}\n\n{inp}" if inp else inst
    return make_pair(user, out, reasoning=row.get("reasoning") or "")


def map_shadcn(row: dict) -> dict | None:
    return make_pair(row.get("prompt"), fence(row.get("content"), "tsx"))


def map_flutter(row: dict) -> dict | None:
    goal, init, final = as_text(row.get("goal")).strip(), as_text(row.get("initial_code")).strip(), as_text(row.get("final_code")).strip()
    if not goal or not final:
        return None
    u = goal if not init else f"{goal}\n\nCurrent code:\n{fence(init, 'dart')}"
    return make_pair(u, fence(final, "dart"))


def map_wcag(row: dict) -> dict | None:
    fail_h, pass_h = as_text(row.get("fail_html")).strip(), as_text(row.get("pass_html")).strip()
    if not fail_h or not pass_h:
        return None
    u = f"Fix this markup for WCAG 2.2 ({as_text(row.get('sc_id'))} {as_text(row.get('title'))}) and explain:\n\n{fence(fail_h, 'html')}"
    a = f"{fence(pass_h, 'html')}\n\n{as_text(row.get('explanation')).strip()}"
    return make_pair(u, a)


def map_deepseek_v4(row: dict) -> dict | None:
    if row.get("conversations"):
        return map_messages(row)
    return make_pair(row.get("input"), row.get("output"))


# --- Verified Public Sources (Dec 2026) --------------------------------------------------------
# (tag, pillar, repo, config, split, mapper, cap, licence)
SOURCES: list[tuple[str, str, str, str | None, str, Callable[[dict], dict | None], int, str]] = [
    # Pillar 1: CTF, Reverse Engineering & Security Audit (~22%)
    ("kimi_cyber",    "ctf",     "echel0nn1881/kimi-cyber-reasoning",           None,              "train", map_messages,    4000, "wtfpl"),
    ("ctf_solver",    "ctf",     "TrueNix/ctf-solver-dataset",                  None,              "train", map_messages,    2500, "open"),
    ("ctf_nanhang",   "ctf",     "Nanhang/ctf-dataset",                         None,              "train", map_messages,    2000, "mit"),
    ("vuln_dpo",      "ctf",     "CyberNative/Code_Vulnerability_Security_DPO", None,              "train", map_vuln_dpo,    2500, "apache-2.0"),

    # Pillar 2: Native Qwen4-Max, Kimi-K3 & Verified SWE-smith Agentic Tooling (~30%)
    ("qwen4_max_ag",  "frontier","zake7749/Qwen4-Max-Agentic-Trajectories",     "awm",             "train", map_messages,    4500, "open"),
    ("qwen4_max_hy4", "frontier","ortexvortex/Qwen4Max-Hy4Flash-Distill",       None,              "train", map_messages,    3500, "apache-2.0"),
    ("qwen4_max_250", "frontier","AJ-Gonzalez/qwen4-max-reasoning-250x",        None,              "train", map_messages,     500, "open"),
    ("kimi_k3_codex", "frontier","AletheiaResearch/Kimi-K3-Codex",              None,              "train", map_messages,    2000, "open"),
    ("swe_smith",     "frontier","SWE-bench/SWE-smith-trajectories",            None,              "tool",  map_swe_smith,   3500, "mit"),

    # Pillar 3: Rust, Tauri/Svelte Systems & 40-Language Polyglot Engineering (~20%)
    ("rust_magic",    "rust",    "WrittenWithRust/Magicoder-OSS-Instruct-Rust-cleaned-3.9K", None, "train", map_messages,    3500, "mit"),
    ("rust_tauri",    "rust",    "oxide-lab/tauri2-svelte5-rust-instruct",      None,              "train", map_instruct_io, 1500, "apache-2.0"),
    ("opc_polyglot",  "polyglot","OpenCoder-LLM/opc-sft-stage2",                "mceval_instruct", "train", map_instruct_io, 3500, "open"),
    ("opc_evol",      "polyglot","OpenCoder-LLM/opc-sft-stage2",                "evol_instruct",   "train", map_instruct_io, 2000, "open"),

    # Pillar 4: UI/UX, React/shadcn, Next.js, Flutter & WCAG 2.2 Design (~18%)
    ("uigen_t2",      "design",  "Tesslate/UIGEN-T2",                           None,              "train", map_instruct_io, 3000, "apache-2.0"),
    ("nextjs_ui",     "design",  "Tesslate/Next.js-Dataset",                    None,              "train", map_instruct_io, 2000, "apache-2.0"),
    ("shadcn_codex",  "design",  "valentin-marquez/react-shadcn-codex",         None,              "train", map_shadcn,      1500, "mit"),
    ("flutter_ui",    "design",  "bbidpa/flutter-full-examples-v1",             None,              "train", map_flutter,     1500, "apache-2.0"),
    ("landing_ui",    "design",  "KalnRangelov/landing-page-training-data",     None,              "train", map_messages,     550, "mit"),
    ("wcag_22",       "design",  "VeduisWeb/wcag-2-2-html-fail-pass-pairs",     None,              "train", map_wcag,         100, "cc-by-4.0"),

    # Pillar 5: Crypto & High-Effort Math Reasoning (~10%)
    ("nemotron_math", "math",    "nvidia/Nemotron-SFT-Math-v4",                 None,              "train", map_messages,    2500, "cc-by-4.0"),
    ("dsv4_math",     "math",    "Jackrong/DeepSeek-V4-Pro-Distilled-200K",     "Math",            "train", map_deepseek_v4, 2000, "cc-by-4.0"),
]


def clean_row(mapped: dict | None, stats: dict) -> dict | None:
    if not mapped:
        stats["unmapped"] += 1
        return None
    msgs, tools = mapped["messages"], mapped["tools"]
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        stats["bad_shape"] += 1
        return None
    uses_tools = bool(tools) or any(m.get("tool_calls") or m["role"] == "tool" for m in msgs)
    if msgs[0]["role"] == "system" and VENDOR_SYS.search(msgs[0]["content"]):
        if uses_tools:
            stats["vendor_sys"] += 1
            return None
        msgs = msgs[1:]
    if not any(m["role"] == "user" and m["content"].strip() for m in msgs):
        stats["bad_shape"] += 1
        return None
    final_ans = msgs[-1]["content"].strip()
    if not uses_tools and len(final_ans) < MIN_ANSWER_CHARS:
        stats["short"] += 1
        return None
    asst_all = "\n".join(m["content"] for m in msgs if m["role"] == "assistant")
    if SELF_ID.search(asst_all) or REFUSAL.search(final_ans):
        stats["refusal_or_id"] += 1
        return None
    total_chars = sum(
        len(m["content"]) + len(as_text(m.get("reasoning_content"))) + len(as_text(m.get("tool_calls")))
        for m in msgs
    ) + (len(json.dumps(tools)) if tools else 0)
    limit = MAX_AGENTIC_CHARS if uses_tools else MAX_CHARS
    if total_chars > limit:
        stats["too_long"] += 1
        return None
    has_think = any(as_text(m.get("reasoning_content")).strip() for m in msgs if m["role"] == "assistant")
    return {"messages": msgs, "tools": tools, "has_thinking": has_think}


def prompt_hash(msgs: list[dict]) -> str:
    first_u = next(m["content"] for m in msgs if m["role"] == "user" and m["content"].strip())
    return hashlib.sha256(re.sub(r"\s+", " ", first_u).strip()[:2000].lower().encode()).hexdigest()


def stream_source(spec, cap: int, seen: set[str], hf_token: str | None) -> tuple[list[dict], dict]:
    tag, pillar, repo, cfg, split, mapper, _, lic = spec
    stats = {k: 0 for k in ("scanned", "unmapped", "bad_shape", "vendor_sys", "short", "refusal_or_id", "too_long", "dup")}
    ds = load_dataset(repo, name=cfg, split=split, streaming=True, token=hf_token)
    kept: list[dict] = []
    max_scan = max(cap * 8, 250)
    miss_streak = 0
    for raw in ds:
        stats["scanned"] += 1
        cleaned = clean_row(mapper(raw), stats)
        if cleaned:
            h = prompt_hash(cleaned["messages"])
            if h in seen:
                stats["dup"] += 1
                miss_streak += 1
            else:
                seen.add(h)
                kept.append({
                    "messages_json": json.dumps(cleaned["messages"], ensure_ascii=False),
                    "tools_json": json.dumps(cleaned["tools"], ensure_ascii=False),
                    "source": f"{pillar}:{tag}",
                    "has_thinking": cleaned["has_thinking"],
                })
                miss_streak = 0
                if len(kept) >= cap:
                    break
        else:
            miss_streak += 1
        if stats["scanned"] >= max_scan or (len(kept) == 0 and miss_streak >= 150):
            break
    stats["kept"] = len(kept)
    return kept, {"repo": repo, "config": cfg, "split": split, "pillar": pillar, "licence": lic, **stats}


def main():
    ap = argparse.ArgumentParser(description="Compile unified Pyre-Qwen4 Frontier v4 SFT dataset")
    ap.add_argument("--output-dir", default="/content/data/pyre-v4")
    ap.add_argument("--scale", type=float, default=1.0, help="Scale all source caps (e.g. 0.5 for ~22k quick run)")
    ap.add_argument("--only", nargs="*", help="Filter by pillar (ctf/frontier/rust/polyglot/design/math) or tag")
    ap.add_argument("--valid-fraction", type=float, default=0.02)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or (
        Path("/content/.hf_token").read_text().strip() if os.path.isfile("/content/.hf_token") else None
    )

    rng = random.Random(SEED)
    seen: set[str] = set()
    all_rows: list[dict] = []
    manifest: dict[str, Any] = {"seed": SEED, "max_chars": MAX_CHARS, "scale": args.scale, "sources": {}}

    for spec in SOURCES:
        tag, pillar = spec[0], spec[1]
        if args.only and tag not in args.only and pillar not in args.only:
            continue
        cap = max(1, int(round(spec[6] * args.scale)))
        print(f"Streaming {pillar}:{tag} ({spec[2]}, cap={cap})...", flush=True)
        try:
            rows, info = stream_source(spec, cap, seen, hf_token)
            all_rows.extend(rows)
            manifest["sources"][tag] = info
            print(f"  -> kept {info['kept']} (scanned {info['scanned']}, dup {info['dup']}, long {info['too_long']})", flush=True)
        except Exception as e:
            manifest["sources"][tag] = {"repo": spec[2], "error": f"{type(e).__name__}: {e}"}
            print(f"  -> SKIPPED ({type(e).__name__}: {str(e)[:120]})", flush=True)

    if not all_rows:
        print("ERROR: 0 rows compiled.", file=sys.stderr)
        sys.exit(1)

    rng.shuffle(all_rows)
    n_valid = max(1, int(len(all_rows) * args.valid_fraction))
    valid_rows, train_rows = all_rows[:n_valid], all_rows[n_valid:]

    for split_name, split_rows in (("train", train_rows), ("valid", valid_rows)):
        p = out_dir / f"{split_name}-pyre-v4.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in split_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest[f"{split_name}_rows"] = len(split_rows)

    (out_dir / "manifest-pyre-v4.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE -> train={len(train_rows)}, valid={len(valid_rows)} in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
