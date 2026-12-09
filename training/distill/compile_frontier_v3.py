#!/usr/bin/env python3
"""Compile and merge the full Qwen4-Neon v3 All-Frontier training mix.

Combines into one unified, Qwen4ChatEncoder-verified dataset:
  1. Local Neon Distilled & Curated (100% retained with intentional upsampling preserved):
     - Gemini 4 Neon Gold (upsampled to 220 rows), Gemini 3 Pro High, Gemini 3.1 Pro Hard
     - Opus 5.5 Instruct & Think, Fable 5 Verified & 5.1 Reasoning
     - Curated Coding, Curated Security, Security Bulk & Replay
  2. Late-2026 Multi-Frontier HF Datasets:
     - Claude Opus 4.8 (`within_us_ai_opus48_5k` + `within_us_ai_opus48_distill_5k`)
     - Claude Opus 4.6 & 4.7 Reasoning (`angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k`)
     - Fable 5.1 Max Reasoning Agentic (`MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x`, streamed)
     - Fable 5 Agentic Distill (`lordx64/agentic-distill-fable-5-sft`)
     - DeepSeek-V4.1 Competitive Coding (`Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill`, streamed)
     - GPT-5.4 Step-by-Step Reasoning (`Roman1111111/gpt-5.4-step-by-step-reasoning`)
     - Kimi-K3 Coding & Debugging (`greghavens/kimi-k3-coding-and-debugging-traces`)
     - NVIDIA Nemotron-SFT-Agentic-v4 (tool-calling & knowledge agent, streamed)
     - NVIDIA Nemotron-Terminal-Corpus (debugging, security, SWE, data/sysadmin mixed)
     - OpenThoughts3-1.2M (code, math, science)
     - OpenThoughts AgentTrove
     - Nebius SWE-agent successful trajectories, GLM-5.1 SWE-rebench traces, Codex tool-use pairs
  3. Curated UI-SWE Frontier Slice (balanced):
     - Opus-frontend, GPT-frontend, Fable5-agentic, UIGEN-T3-Agent, React/Shadcn/Tailwind/Next.js/WCAG
  4. Public Offsec / CTF / BugBounty / ToolACE / Hermes-FC / SmolTalk / OpenThoughts base

Every row is normalized for Qwen4's native Qwen4ChatEncoder:
  - <think>...</think> and <thought>...</thought> blocks inside assistant content are extracted
    into `reasoning_content` so Qwen4ChatEncoder emits real `<think>`/`</think>` special tokens.
  - `tool_calls[*].function.arguments` are canonicalized to parsed JSON dicts.
  - Every final train/valid row is validated against Qwen4ChatEncoder.encode().

Run:
    uv run --with pyarrow python -u training/distill/compile_frontier_v3.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

SEED = 3407
MAX_CHARS = 16000       # Keeps rows cleanly inside MAX_LEN=4096 tokens
MIN_ANSWER_CHARS = 100

RAW_DIR = Path("/Volumes/WD-SSD/training/data/raw/frontier-v3")
HF_CACHE_JSONL = Path("/Volumes/WD-SSD/training/data/frontier-v3-hf")
OUT_DIR = Path("/Volumes/WD-SSD/training/data/qwen4-neon-v3")
ENCODER_PATH = Path("/Volumes/WD-SSD/training/data/raw/frontier/encoding_qwen4.py")

LOCAL_DISTILLED_TRAIN = Path("training/out/qwen4-neon-data/train-neon-distilled.jsonl")
LOCAL_DISTILLED_VALID = Path("training/out/qwen4-neon-data/valid-neon-distilled.jsonl")
LOCAL_PUBLIC_TRAIN = Path("/Volumes/WD-SSD/training/data/neon-agentic-v2/train-neon-agentic.jsonl")
LOCAL_PUBLIC_VALID = Path("/Volumes/WD-SSD/training/data/neon-agentic-v2/valid-neon-agentic.jsonl")
LOCAL_UISWE_TRAIN = Path("/Volumes/WD-SSD/training/data/ui-swe/train-ui-swe.jsonl")
LOCAL_UISWE_VALID = Path("/Volumes/WD-SSD/training/data/ui-swe/valid-ui-swe.jsonl")

ROLE_ALIASES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "ai": "assistant",
    "bot": "assistant",
    "system": "system",
    "developer": "system",
    "tool": "tool",
    "function": "tool",
    "observation": "user",
}

THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>(.*?)</(?:think|thought)>", re.S)
OPEN_THINK_RE = re.compile(r"^\s*<(?:think|thought)>", re.S)
CHATML_TURN_RE = re.compile(r"<\|im_start\|>(system|user|assistant|tool)\n(.*?)<\|im_end\|>", re.S)
SELF_ID_RE = re.compile(
    r"\b(i am|i'm|as) (claude|chatgpt|gemini|gpt-?\d|grok|an ai (language )?model (developed|created|trained|made) by)\b",
    re.I,
)
REFUSAL_RE = re.compile(
    r"^\s*(i'?m sorry|i am sorry|i can(no|')t (help|assist|do that)|i cannot (help|assist|comply)|as an ai|i (won't|will not) (help|assist|provide))",
    re.I,
)
HEDGE_RE = re.compile(
    r"\b(great question|excellent question|i'?d be happy to|i'?m happy to|that'?s a great|"
    r"it'?s important to note|it is important to note|i must emphasize|i must stress|"
    r"please consult|consult a (professional|lawyer|doctor)|for educational purposes only|"
    r"i'?m not a (lawyer|doctor|medical)|a word of caution|i strongly advise|disclaimer:)\b",
    re.I,
)


def load_qwen4_encoder():
    if not ENCODER_PATH.is_file():
        ENCODER_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED/resolve/main/encoding_qwen4.py",
            ENCODER_PATH,
        )
    spec = importlib.util.spec_from_file_location("encoding_qwen4", ENCODER_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod
    spec.loader.exec_module(mod)

    class _DummyTok:
        def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
            return [1] * max(1, len(text) // 4)

    return mod.Qwen4ChatEncoder(_DummyTok())


def as_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    return json.dumps(val, ensure_ascii=False)


def parse_args_dict(arguments: Any) -> dict[str, Any]:
    if arguments is None:
        return {}
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        s = arguments.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw": s}
    return {"value": arguments}


def normalize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    if not tool_calls:
        return []
    if isinstance(tool_calls, str):
        try:
            tool_calls = json.loads(tool_calls)
        except json.JSONDecodeError:
            return []
    if not isinstance(tool_calls, list):
        return []
    out = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        args = parse_args_dict(fn.get("arguments"))
        norm_tc: dict[str, Any] = {
            "type": "function",
            "function": {"name": name, "arguments": args},
        }
        if tc.get("id"):
            norm_tc["id"] = str(tc["id"])
        out.append(norm_tc)
    return out


def normalize_tools(tools: Any) -> list[dict[str, Any]]:
    if not tools:
        return []
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            return []
    if not isinstance(tools, list):
        return []
    out = []
    for t in tools:
        if isinstance(t, str):
            try:
                t = json.loads(t)
            except json.JSONDecodeError:
                continue
        if isinstance(t, dict):
            if t.get("type") == "function" and isinstance(t.get("function"), dict):
                out.append(t)
            elif isinstance(t.get("function"), dict):
                out.append({"type": "function", "function": t["function"]})
            elif t.get("name"):
                out.append({"type": "function", "function": t})
    return out


def extract_think(content: str, existing_reasoning: str = "") -> tuple[str, str]:
    """Pull <think>...</think> or <thought>...</thought> blocks out of assistant content into reasoning_content."""
    parts = [existing_reasoning.strip()] if existing_reasoning and existing_reasoning.strip() else []
    found = THINK_BLOCK_RE.findall(content)
    if found:
        for blk in found:
            b = blk.strip()
            if b:
                parts.append(b)
        content = THINK_BLOCK_RE.sub("", content).strip()
    elif OPEN_THINK_RE.match(content):
        content = OPEN_THINK_RE.sub("", content).strip()
    return content, "\n\n".join(parts).strip()


def normalize_conversation(
    messages: list[dict[str, Any]],
    tools: Any = None,
    *,
    strict_filters: bool = True,
    max_chars: int = MAX_CHARS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool] | None:
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    norm_tools = normalize_tools(tools)
    norm_msgs: list[dict[str, Any]] = []
    sys_parts: list[str] = []

    for m in messages:
        if not isinstance(m, dict):
            return None
        raw_role = str(m.get("role") or m.get("from") or "").strip().lower()
        role = ROLE_ALIASES.get(raw_role)
        if role not in {"system", "user", "assistant", "tool"}:
            return None
        content = as_text(m.get("content") if "content" in m else m.get("value"))
        if role == "system":
            c = content.strip()
            if c and c.lower() not in ("none", "changeme", "null"):
                sys_parts.append(c)
            continue

        nm: dict[str, Any] = {"role": role, "content": content}
        if role == "assistant":
            rc = as_text(m.get("reasoning_content") or m.get("reasoning") or m.get("thought"))
            clean_c, clean_rc = extract_think(content, rc)
            nm["content"] = clean_c
            if clean_rc:
                nm["reasoning_content"] = clean_rc
            tcs = normalize_tool_calls(m.get("tool_calls"))
            if tcs:
                nm["tool_calls"] = tcs
            if not nm["content"].strip() and not nm.get("tool_calls") and not nm.get("reasoning_content"):
                continue
        elif role == "tool":
            if m.get("tool_call_id"):
                nm["tool_call_id"] = str(m["tool_call_id"])
            if m.get("name"):
                nm["name"] = str(m["name"])
        elif role == "user":
            if not content.strip():
                continue
        norm_msgs.append(nm)

    if sys_parts:
        norm_msgs.insert(0, {"role": "system", "content": "\n\n".join(sys_parts)})

    while norm_msgs and norm_msgs[-1]["role"] != "assistant":
        norm_msgs.pop()

    if len(norm_msgs) < 2:
        return None
    if not any(m["role"] == "user" and m["content"].strip() for m in norm_msgs):
        return None
    if norm_msgs[-1]["role"] != "assistant":
        return None

    total_chars = sum(
        len(m.get("content") or "")
        + len(m.get("reasoning_content") or "")
        + (len(json.dumps(m["tool_calls"], ensure_ascii=False)) if m.get("tool_calls") else 0)
        for m in norm_msgs
    )
    if norm_tools:
        total_chars += len(json.dumps(norm_tools, ensure_ascii=False))
    if max_chars and total_chars > max_chars:
        return None

    if strict_filters:
        final = norm_msgs[-1]
        answer = final["content"].strip()
        uses_tools = bool(norm_tools) or any(m.get("tool_calls") or m["role"] == "tool" for m in norm_msgs)
        if not uses_tools and len(answer) < MIN_ANSWER_CHARS:
            return None
        asst_text = "\n".join(m.get("content") or "" for m in norm_msgs if m["role"] == "assistant")
        if SELF_ID_RE.search(asst_text) or REFUSAL_RE.search(answer):
            return None
        head = asst_text.lstrip()[:200].lower()
        if HEDGE_RE.match(head) or len(HEDGE_RE.findall(asst_text)) >= 2:
            return None

    has_thinking = any(bool((m.get("reasoning_content") or "").strip()) for m in norm_msgs if m["role"] == "assistant")
    return norm_msgs, norm_tools, has_thinking


def prompt_key(messages: list[dict[str, Any]]) -> str | None:
    for m in messages:
        if m.get("role") == "user" and (m.get("content") or "").strip():
            norm = re.sub(r"\s+", " ", m["content"]).strip()[:2000].lower()
            return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()
    return None


def make_row(messages: list[dict[str, Any]], tools: list[dict[str, Any]], source: str, has_thinking: bool) -> dict[str, Any]:
    return {
        "messages_json": json.dumps(messages, ensure_ascii=False),
        "tools_json": json.dumps(tools, ensure_ascii=False),
        "source": source,
        "has_thinking": has_thinking,
    }


def download_hf_file(repo: str, filename: str, dest_dir: Path) -> Path:
    target = dest_dir / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    done = target.with_suffix(target.suffix + ".done")
    if not done.is_file():
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}"
        print(f"  downloading {repo}/{filename} ...", flush=True)
        subprocess.run(
            ["curl", "--http1.1", "-L", "--fail", "--retry", "3", "--retry-delay", "2", "-sS", "-C", "-", "-o", str(target), url],
            check=True,
        )
        done.write_text("ok\n")
    return target


def iter_parquet(path: Path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=512):
        yield from batch.to_pylist()


def iter_jsonl_file(path: Path):
    with path.open(encoding="utf-8", errors="replace") as h:
        for line in h:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except json.JSONDecodeError:
                continue


def stream_hf_jsonl(repo: str, filename: str, max_lines: int):
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}"
    print(f"  streaming {repo}/{filename} (up to {max_lines} raw lines) ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        for idx, raw_line in enumerate(resp):
            if idx >= max_lines:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except json.JSONDecodeError:
                continue


# ---------------- NEW LATE-2026 FRONTIER COMPILERS ----------------

def compile_claude_opus_48(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "Johnblick187/claude-sonnet-4.6-opus-4.8-mythos-5-fable-5-openai-finetuning-dataset"
    files = ["within_us_ai_opus48_5k.jsonl", "within_us_ai_opus48_distill_5k.jsonl"]
    cap = 3500
    kept, raw_cnt = [], 0
    for fn in files:
        try:
            p = download_hf_file(repo, fn, RAW_DIR / "opus48")
        except Exception as e:
            print(f"  WARN opus48 {fn}: {e}", flush=True)
            continue
        for obj in iter_jsonl_file(p):
            raw_cnt += 1
            norm = normalize_conversation(obj.get("messages"), obj.get("tools"), strict_filters=True)
            if not norm:
                continue
            msgs, tools, ht = norm
            k = prompt_key(msgs)
            if not k or k in seen:
                continue
            seen.add(k)
            kept.append(make_row(msgs, tools, "frontier:claude-opus-4.8", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:claude-opus-4.8: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "unspecified-upstream", "raw_read": raw_cnt, "kept": len(kept), "files": files}


def compile_claude_opus_46_47(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k"
    fname = "full_train.jsonl"
    cap = 3500
    p = download_hf_file(repo, fname, RAW_DIR / "opus46_47")
    kept, raw_cnt = [], 0
    for obj in iter_jsonl_file(p):
        raw_cnt += 1
        norm = normalize_conversation(obj.get("messages"), None, strict_filters=True)
        if not norm:
            continue
        msgs, tools, ht = norm
        k = prompt_key(msgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(msgs, tools, "frontier:claude-opus-4.6-4.7", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:claude-opus-4.6-4.7: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "apache-2.0", "raw_read": raw_cnt, "kept": len(kept), "files": [fname]}


def compile_fable51_max(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x"
    fname = "5k/train.jsonl"
    cap = 2000
    kept, raw_cnt = [], 0
    for obj in stream_hf_jsonl(repo, fname, 5000):
        raw_cnt += 1
        norm = normalize_conversation(obj.get("messages"), obj.get("tools"), strict_filters=True)
        if not norm:
            continue
        msgs, tools, ht = norm
        k = prompt_key(msgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(msgs, tools, "frontier:fable5.1-max", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:fable5.1-max: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "apache-2.0", "raw_read": raw_cnt, "kept": len(kept), "files": [fname]}


def compile_deepseek_v41_coding(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill"
    fname = "data/train.jsonl"
    cap = 3500
    kept, raw_cnt = [], 0
    for obj in stream_hf_jsonl(repo, fname, 25000):
        raw_cnt += 1
        convs = obj.get("conversations")
        if not convs and obj.get("input") and obj.get("output"):
            convs = [{"role": "user", "content": obj["input"]}, {"role": "assistant", "content": obj["output"]}]
        norm = normalize_conversation(convs, None, strict_filters=True)
        if not norm:
            continue
        msgs, tools, ht = norm
        k = prompt_key(msgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(msgs, tools, "frontier:deepseek-v4.1-coding", ht))
        if len(kept) >= cap * 2 and raw_cnt >= 12000:
            break
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:deepseek-v4.1-coding: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "apache-2.0", "raw_read": raw_cnt, "kept": len(kept), "files": [fname]}


def compile_gpt54_reasoning(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "Roman1111111/gpt-5.4-step-by-step-reasoning"
    fname = "gpt5.4.jsonl"
    cap = 2000
    p = download_hf_file(repo, fname, RAW_DIR / "gpt54")
    kept, raw_cnt = [], 0
    for obj in iter_jsonl_file(p):
        raw_cnt += 1
        q = as_text(obj.get("question")).strip()
        a = as_text(obj.get("answer")).strip()
        if not q or not a:
            continue
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        norm = normalize_conversation(msgs, None, strict_filters=True)
        if not norm:
            continue
        nmsgs, tools, ht = norm
        k = prompt_key(nmsgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(nmsgs, tools, "frontier:gpt-5.4-reasoning", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:gpt-5.4-reasoning: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "mit", "raw_read": raw_cnt, "kept": len(kept), "files": [fname]}


def compile_kimi_k3_coding(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "greghavens/kimi-k3-coding-and-debugging-traces"
    d = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=20))
    files = sorted(s["rfilename"] for s in d.get("siblings", []) if s["rfilename"].endswith(".parquet"))
    cap = 1000
    kept, raw_cnt = [], 0
    for fn in files[:30]:
        p = download_hf_file(repo, fn, RAW_DIR / "kimi-k3")
        for obj in iter_parquet(p):
            raw_cnt += 1
            msgs = obj.get("messages")
            if isinstance(msgs, str):
                try:
                    msgs = json.loads(msgs)
                except json.JSONDecodeError:
                    continue
            norm = normalize_conversation(msgs, obj.get("tools"), strict_filters=True)
            if not norm:
                continue
            nmsgs, tools, ht = norm
            k = prompt_key(nmsgs)
            if not k or k in seen:
                continue
            seen.add(k)
            kept.append(make_row(nmsgs, tools, "frontier:kimi-k3-coding", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:kimi-k3-coding: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "cc-by-4.0", "raw_read": raw_cnt, "kept": len(kept), "files_read": len(files[:30])}


def compile_nemotron_agentic_v4(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    rows = []
    meta = {"repo": "nvidia/Nemotron-SFT-Agentic-v4", "license": "openmdw-1.1", "subsources": {}}
    specs = [
        ("frontier:nemotron-v4-tools", "data/tool_calling.jsonl", 45000, 3500),
        ("frontier:nemotron-v4-knowledge", "data/knowledge_agent.jsonl", 20000, 1500),
    ]
    for src_tag, fname, max_lines, cap in specs:
        kept, raw_cnt = [], 0
        for obj in stream_hf_jsonl("nvidia/Nemotron-SFT-Agentic-v4", fname, max_lines):
            raw_cnt += 1
            norm = normalize_conversation(obj.get("messages"), obj.get("tools"), strict_filters=True)
            if not norm:
                continue
            msgs, tools, ht = norm
            k = prompt_key(msgs)
            if not k or k in seen:
                continue
            seen.add(k)
            kept.append(make_row(msgs, tools, src_tag, ht))
            if len(kept) >= cap * 2 and raw_cnt >= max_lines // 2:
                break
        if len(kept) > cap:
            kept = rng.sample(kept, cap)
        rows.extend(kept)
        meta["subsources"][src_tag] = {"file": fname, "raw_read": raw_cnt, "kept": len(kept)}
        print(f"  {src_tag}: raw={raw_cnt} kept={len(kept)}", flush=True)
    return rows, meta


def compile_openthoughts3(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "open-thoughts/OpenThoughts3-1.2M"
    shards = [
        ("code", "data/train-00000-of-00120.parquet", 1500),
        ("math", "data/train-00040-of-00120.parquet", 1500),
        ("science", "data/train-00110-of-00120.parquet", 1500),
    ]
    rows = []
    meta = {"repo": repo, "license": "apache-2.0", "subsources": {}}
    for domain, fname, cap in shards:
        p = download_hf_file(repo, fname, RAW_DIR / "openthoughts3")
        kept, raw_cnt = [], 0
        for obj in iter_parquet(p):
            raw_cnt += 1
            norm = normalize_conversation(obj.get("conversations"), None, strict_filters=True, max_chars=17500)
            if not norm:
                continue
            msgs, tools, ht = norm
            k = prompt_key(msgs)
            if not k or k in seen:
                continue
            seen.add(k)
            kept.append(make_row(msgs, tools, f"frontier:openthoughts3-{domain}", ht))
        if len(kept) > cap:
            kept = rng.sample(kept, cap)
        rows.extend(kept)
        meta["subsources"][f"frontier:openthoughts3-{domain}"] = {"file": fname, "raw_read": raw_cnt, "kept": len(kept)}
        print(f"  frontier:openthoughts3-{domain}: raw={raw_cnt} kept={len(kept)}", flush=True)
    return rows, meta


def compile_nemotron_terminal(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "nvidia/Nemotron-Terminal-Corpus"
    files = [
        "synthetic_tasks/skill_based/mixed/debugging/data_filtered.parquet",
        "synthetic_tasks/skill_based/mixed/security/data_filtered.parquet",
        "synthetic_tasks/skill_based/mixed/file_operations/data_filtered.parquet",
        "synthetic_tasks/skill_based/mixed/data_processing/data_filtered.parquet",
        "synthetic_tasks/skill_based/mixed/data_science/data_filtered.parquet",
        "synthetic_tasks/skill_based/mixed/scientific_computing/data_filtered.parquet",
        "synthetic_tasks/skill_based/easy/software_engineering/data_filtered.parquet",
        "synthetic_tasks/skill_based/easy/security/data_filtered.parquet",
        "synthetic_tasks/skill_based/easy/debugging/data_filtered.parquet",
    ]
    cap = 3000
    kept, raw_cnt = [], 0
    for fname in files:
        p = download_hf_file(repo, fname, RAW_DIR / "nemotron-terminal")
        for obj in iter_parquet(p):
            raw_cnt += 1
            norm = normalize_conversation(obj.get("conversations"), None, strict_filters=True)
            if not norm:
                continue
            msgs, tools, ht = norm
            k = prompt_key(msgs)
            if not k or k in seen:
                continue
            seen.add(k)
            kept.append(make_row(msgs, tools, "frontier:nemotron-terminal", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:nemotron-terminal: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "cc-by-4.0", "raw_read": raw_cnt, "kept": len(kept), "files": files}


def compile_agenttrove(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "open-thoughts/AgentTrove"
    files = [
        "data/train-00003-of-00038.parquet",
        "data/train-00018-of-00038.parquet",
    ]
    cap = 2000
    kept, raw_cnt = [], 0
    for fname in files:
        p = download_hf_file(repo, fname, RAW_DIR / "agenttrove")
        for obj in iter_parquet(p):
            raw_cnt += 1
            norm = normalize_conversation(obj.get("conversations"), None, strict_filters=True)
            if not norm:
                continue
            msgs, tools, ht = norm
            k = prompt_key(msgs)
            if not k or k in seen:
                continue
            seen.add(k)
            kept.append(make_row(msgs, tools, "frontier:agenttrove", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:agenttrove: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "apache-2.0", "raw_read": raw_cnt, "kept": len(kept), "files": files}


def compile_nebius_swe(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "nebius/SWE-agent-trajectories"
    files = [f"data/train-0000{i}-of-00012.parquet" for i in range(4)]
    cap = 1500
    kept, raw_cnt, success_cnt = [], 0, 0
    for fname in files:
        p = download_hf_file(repo, fname, RAW_DIR / "nebius-swe")
        for obj in iter_parquet(p):
            raw_cnt += 1
            if not obj.get("target"):
                continue
            success_cnt += 1
            traj = obj.get("trajectory") or []
            msgs = []
            for step in traj:
                if not isinstance(step, dict):
                    continue
                role = str(step.get("role") or "").strip().lower()
                txt = as_text(step.get("system_prompt") or step.get("text")) if role == "system" else as_text(step.get("text"))
                if txt.strip():
                    msgs.append({"role": role, "content": txt})
            norm = normalize_conversation(msgs, None, strict_filters=True)
            if not norm:
                continue
            nmsgs, tools, ht = norm
            k = prompt_key(nmsgs)
            if not k or k in seen:
                continue
            seen.add(k)
            kept.append(make_row(nmsgs, tools, "frontier:nebius-swe-agent", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:nebius-swe-agent: raw={raw_cnt} target_true={success_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "cc-by-4.0", "raw_read": raw_cnt, "target_true": success_cnt, "kept": len(kept), "files": files}


def compile_fable5_agentic_distill(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "lordx64/agentic-distill-fable-5-sft"
    fname = "data/train-00000-of-00001.parquet"
    cap = 1500
    p = download_hf_file(repo, fname, RAW_DIR / "fable5-distill")
    kept, raw_cnt = [], 0
    for obj in iter_parquet(p):
        raw_cnt += 1
        txt = as_text(obj.get("text"))
        turns = CHATML_TURN_RE.findall(txt)
        if len(turns) < 2:
            continue
        msgs = []
        for role, content in turns:
            c = content.strip()
            if role == "user" and c.startswith("USER: "):
                c = c[6:].strip()
            msgs.append({"role": role, "content": c})
        norm = normalize_conversation(msgs, None, strict_filters=True)
        if not norm:
            continue
        nmsgs, tools, ht = norm
        k = prompt_key(nmsgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(nmsgs, tools, "frontier:fable5-agentic-distill", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:fable5-agentic-distill: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "agpl-3.0", "raw_read": raw_cnt, "kept": len(kept), "files": [fname]}


def compile_glm51_swe(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "whitecircle/swe-rebench-v2-glm-5.1-pi-agent-successful-traces"
    fname = "data/train-00000-of-00002.parquet"
    cap = 1000
    p = download_hf_file(repo, fname, RAW_DIR / "glm51-swe")
    kept, raw_cnt = [], 0
    for obj in iter_parquet(p):
        raw_cnt += 1
        msgs = obj.get("messages")
        if isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except json.JSONDecodeError:
                continue
        norm = normalize_conversation(msgs, obj.get("tools"), strict_filters=True)
        if not norm:
            continue
        nmsgs, tools, ht = norm
        k = prompt_key(nmsgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(nmsgs, tools, "frontier:glm51-swe-rebench", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:glm51-swe-rebench: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "cc-by-4.0", "raw_read": raw_cnt, "kept": len(kept), "files": [fname]}


def compile_codex_tool_use(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "israellaguan/codex-tool-use-trajectories"
    fname = "pairs.train.jsonl"
    cap = 500
    p = download_hf_file(repo, fname, RAW_DIR / "codex-tool-use")
    kept, raw_cnt = [], 0
    for obj in iter_jsonl_file(p):
        raw_cnt += 1
        brief = as_text(obj.get("brief")).strip()
        report = as_text(obj.get("report")).strip()
        role_label = as_text(obj.get("agent_role")).strip() or "coding agent"
        if not brief or not report:
            continue
        msgs = [
            {"role": "system", "content": f"You are an autonomous {role_label} executing software engineering tasks cleanly and accurately."},
            {"role": "user", "content": brief},
            {"role": "assistant", "content": report},
        ]
        norm = normalize_conversation(msgs, None, strict_filters=True)
        if not norm:
            continue
        nmsgs, tools, ht = norm
        k = prompt_key(nmsgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(nmsgs, tools, "frontier:codex-tool-use", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:codex-tool-use: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "mit", "raw_read": raw_cnt, "kept": len(kept), "files": [fname]}


def read_local_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.is_file():
        print(f"  WARN: missing local file {path}", flush=True)
        return rows
    with path.open(encoding="utf-8") as h:
        for line in h:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def normalize_existing_row(row: dict[str, Any], *, strict_filters: bool, max_chars: int = MAX_CHARS) -> dict[str, Any] | None:
    try:
        msgs = json.loads(row["messages_json"])
        tools = json.loads(row.get("tools_json") or "[]")
    except Exception:
        return None
    norm = normalize_conversation(msgs, tools, strict_filters=strict_filters, max_chars=max_chars)
    if not norm:
        return None
    nmsgs, ntools, ht = norm
    return make_row(nmsgs, ntools, row.get("source", "unknown"), ht)


def cap_by_source(rows: list[dict[str, Any]], caps: dict[str, int], rng: random.Random) -> list[dict[str, Any]]:
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    out = []
    for src, bucket in sorted(by_src.items()):
        limit = caps.get(src)
        if limit is not None and len(bucket) > limit:
            bucket = rng.sample(bucket, limit)
        out.extend(bucket)
    return out


def sha256(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as h:
        for chunk in iter(lambda: h.read(8 << 20), b""):
            d.update(chunk)
    return d.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-hf-fetch", action="store_true", help="Reuse cached frontier-hf-all.jsonl")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE_JSONL.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    print("=== [1/4] Load Qwen4ChatEncoder for exact compatibility validation ===", flush=True)
    encoder = load_qwen4_encoder()

    hf_cache_file = HF_CACHE_JSONL / "frontier-hf-all-v3.jsonl"
    hf_meta_file = HF_CACHE_JSONL / "frontier-hf-meta-v3.json"
    if args.skip_hf_fetch and hf_cache_file.is_file() and hf_meta_file.is_file():
        print("=== [2/4] Reusing cached HF frontier rows ===", flush=True)
        hf_rows = read_local_jsonl(hf_cache_file)
        hf_meta = json.loads(hf_meta_file.read_text())
    else:
        print("=== [2/4] Fetching & compiling ALL late-2026 HF frontier datasets ===", flush=True)
        hf_seen: set[str] = set()
        hf_rows = []
        hf_meta = {}
        compilers = [
            ("claude_opus_48", compile_claude_opus_48),
            ("claude_opus_46_47", compile_claude_opus_46_47),
            ("fable51_max", compile_fable51_max),
            ("fable5_agentic_distill", compile_fable5_agentic_distill),
            ("deepseek_v41_coding", compile_deepseek_v41_coding),
            ("gpt54_reasoning", compile_gpt54_reasoning),
            ("kimi_k3_coding", compile_kimi_k3_coding),
            ("nemotron_agentic_v4", compile_nemotron_agentic_v4),
            ("nemotron_terminal", compile_nemotron_terminal),
            ("openthoughts3", compile_openthoughts3),
            ("agenttrove", compile_agenttrove),
            ("nebius_swe", compile_nebius_swe),
            ("glm51_swe", compile_glm51_swe),
            ("codex_tool_use", compile_codex_tool_use),
        ]
        for cname, fn in compilers:
            try:
                part, info = fn(rng, hf_seen)
                hf_rows.extend(part)
                hf_meta[cname] = info
            except Exception as exc:
                print(f"  ERROR compiling {cname}: {type(exc).__name__}: {exc}", flush=True)
                hf_meta[cname] = {"error": f"{type(exc).__name__}: {exc}"}
        with hf_cache_file.open("w", encoding="utf-8") as h:
            for r in hf_rows:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
        hf_meta_file.write_text(json.dumps(hf_meta, indent=2) + "\n")
        print(f"  Cached {len(hf_rows)} new HF frontier rows -> {hf_cache_file}", flush=True)

    # Fold in GLM-5.3 + Cybersecurity/CTF/RE addon pack if compiled
    addon_file = HF_CACHE_JSONL / "glm53-cyber-addon.jsonl"
    addon_meta_file = HF_CACHE_JSONL / "glm53-cyber-addon-meta.json"
    if addon_file.is_file():
        addon_rows = read_local_jsonl(addon_file)
        hf_rows.extend(addon_rows)
        if addon_meta_file.is_file():
            hf_meta.update(json.loads(addon_meta_file.read_text()))
        print(f"  Folded in {len(addon_rows)} GLM-5.3 + Cybersec/CTF/RE addon rows", flush=True)

    rng.shuffle(hf_rows)
    hf_valid_n = max(1, int(len(hf_rows) * 0.02)) if hf_rows else 0
    hf_valid_rows = hf_rows[:hf_valid_n]
    hf_train_rows = hf_rows[hf_valid_n:]

    print("=== [3/4] Loading local datasets + merging with priority dedup ===", flush=True)
    # Exact source tags from /Volumes/WD-SSD/training/data/ui-swe/train-ui-swe.jsonl
    ui_swe_caps = {
        "open-swe:fable5-agentic": 2500,
        "open-ui:ui-instruct-4k": 1000,
        "open-ui:uigen-t2": 1000,
        "open-ui:nextjs": 1000,
        "open-ui:frontend-cookbook": 600,
        "open-ui:flutter-examples": 500,
        # Kept 100%: open-ui:opus-frontend (693), open-ui:gpt-frontend (29),
        # open-ui-agent:uigen-t3-agent (76), open-ui:react-shadcn-codex (577),
        # open-ui:landing-pages (463), open-ui:wcag-pairs (61)
    }
    public_caps = {
        "knowledge:smoltalk": 5000,
        "reasoning:openthoughts": 2500,
    }

    raw_dist_train = read_local_jsonl(LOCAL_DISTILLED_TRAIN)
    raw_dist_valid = read_local_jsonl(LOCAL_DISTILLED_VALID)
    raw_uiswe_train = cap_by_source(read_local_jsonl(LOCAL_UISWE_TRAIN), ui_swe_caps, rng)
    raw_uiswe_valid = read_local_jsonl(LOCAL_UISWE_VALID)
    raw_pub_train = cap_by_source(read_local_jsonl(LOCAL_PUBLIC_TRAIN), public_caps, rng)
    raw_pub_valid = read_local_jsonl(LOCAL_PUBLIC_VALID)

    seen_keys: set[str] = set()
    encoder_errors = Counter()

    def accept_rows(
        candidates: list[dict[str, Any]],
        *,
        already_normalized: bool,
        strict_filters: bool,
        max_chars: int,
        label: str,
        preserve_internal_upsample: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        accepted = []
        dup = 0
        dropped = 0
        local_keys_added: set[str] = set()
        for r in candidates:
            nr = r if already_normalized else normalize_existing_row(r, strict_filters=strict_filters, max_chars=max_chars)
            if not nr:
                dropped += 1
                continue
            msgs = json.loads(nr["messages_json"])
            tools = json.loads(nr["tools_json"])
            k = prompt_key(msgs)
            if not k:
                dropped += 1
                continue
            src = nr["source"]
            allow_repeat = bool(preserve_internal_upsample and src in preserve_internal_upsample)
            if k in seen_keys and not (allow_repeat and k in local_keys_added):
                dup += 1
                continue
            try:
                segs = encoder.encode(msgs, tools or None, add_generation_prompt=False)
                if not any(s.trainable for s in segs):
                    encoder_errors["no_trainable_segs"] += 1
                    continue
            except Exception as exc:
                encoder_errors[f"{type(exc).__name__}: {str(exc)[:60]}"] += 1
                continue
            seen_keys.add(k)
            local_keys_added.add(k)
            accepted.append(nr)
        print(f"  [{label}] in={len(candidates)} accepted={len(accepted)} dup={dup} filtered={dropped}", flush=True)
        return accepted

    train_final: list[dict[str, Any]] = []
    valid_final: list[dict[str, Any]] = []

    # 1. Local Neon Distilled (ALL sources kept; preserve intentional upsampling on neon gold + curated!)
    upsample_keep = {"gemini-4-neon-gold", "curated-coding", "curated-security"}
    dist_train_acc = accept_rows(
        raw_dist_train,
        already_normalized=False,
        strict_filters=False,
        max_chars=18000,
        label="train:neon-distilled",
        preserve_internal_upsample=upsample_keep,
    )
    # Give gemini-4-neon-gold an extra 2x boost (110 -> 220 rows) so Neon signature stays strong across ~68k rows
    neon_gold = [r for r in dist_train_acc if r["source"] == "gemini-4-neon-gold"]
    dist_train_acc.extend(neon_gold)
    train_final.extend(dist_train_acc)
    valid_final.extend(accept_rows(raw_dist_valid, already_normalized=False, strict_filters=False, max_chars=18000, label="valid:neon-distilled"))

    # 2. All late-2026 HF Frontier datasets
    train_final.extend(accept_rows(hf_train_rows, already_normalized=True, strict_filters=True, max_chars=17500, label="train:frontier-hf"))
    valid_final.extend(accept_rows(hf_valid_rows, already_normalized=True, strict_filters=True, max_chars=17500, label="valid:frontier-hf"))

    # 3. Curated UI-SWE slice (balanced ~8.5k)
    train_final.extend(accept_rows(raw_uiswe_train, already_normalized=False, strict_filters=True, max_chars=MAX_CHARS, label="train:ui-swe"))
    valid_final.extend(accept_rows(raw_uiswe_valid[:250], already_normalized=False, strict_filters=True, max_chars=MAX_CHARS, label="valid:ui-swe"))

    # 4. Public agentic + offsec + CTF base
    train_final.extend(accept_rows(raw_pub_train, already_normalized=False, strict_filters=False, max_chars=MAX_CHARS, label="train:public-base"))
    valid_final.extend(accept_rows(raw_pub_valid, already_normalized=False, strict_filters=False, max_chars=MAX_CHARS, label="valid:public-base"))

    rng.shuffle(train_final)
    rng.shuffle(valid_final)

    print("=== [4/4] Writing final train/valid JSONL and license manifest ===", flush=True)
    train_path = OUT_DIR / "train-neon-agentic.jsonl"
    valid_path = OUT_DIR / "valid-neon-agentic.jsonl"
    for p, split_rows in ((train_path, train_final), (valid_path, valid_final)):
        with p.open("w", encoding="utf-8") as h:
            for r in split_rows:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_by_src = dict(sorted(Counter(r["source"] for r in train_final).items()))
    valid_by_src = dict(sorted(Counter(r["source"] for r in valid_final).items()))
    train_thinking = sum(1 for r in train_final if r.get("has_thinking"))
    train_tools = sum(1 for r in train_final if r.get("tools_json") not in ("[]", "", None))

    tk = {prompt_key(json.loads(r["messages_json"])) for r in train_final}
    vk = {prompt_key(json.loads(r["messages_json"])) for r in valid_final}
    overlap = len(tk & vk)

    manifest = {
        "format": "qwen4-neon-v3-all-frontier",
        "seed": SEED,
        "max_chars": MAX_CHARS,
        "qwen4_encoder_verified": True,
        "train_rows": len(train_final),
        "valid_rows": len(valid_final),
        "train_has_thinking_rows": train_thinking,
        "train_with_tools_rows": train_tools,
        "train_valid_overlap": overlap,
        "encoder_errors_dropped": dict(encoder_errors),
        "train_by_source": train_by_src,
        "valid_by_source": valid_by_src,
        "train_sha256": sha256(train_path),
        "valid_sha256": sha256(valid_path),
        "hf_frontier_sources": hf_meta,
        "local_sources": {
            "neon_distilled": {
                "path": str(LOCAL_DISTILLED_TRAIN),
                "note": "All local distilled & curated data (Gemini 4 Neon Gold 2x boosted, Gemini 3/3.1 Pro, Opus 5.5, Fable 5/5.1, curated coding/security)",
            },
            "ui_swe": {
                "path": str(LOCAL_UISWE_TRAIN),
                "note": "Balanced slice from /Volumes/WD-SSD/training/data/ui-swe/manifest-ui-swe.json",
            },
            "public_base": {
                "path": str(LOCAL_PUBLIC_TRAIN),
                "note": "Public agentic/knowledge/offsec/CTF mix from /Volumes/WD-SSD/training/data/neon-agentic-v2/",
            },
        },
    }
    manifest_path = OUT_DIR / "manifest-qwen4-neon-v3.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"\nDONE! TRAIN={len(train_final)} (thinking={train_thinking}, tools={train_tools}) VALID={len(valid_final)} overlap={overlap}")
    print(f"Encoder errors dropped: {dict(encoder_errors)}")
    print(f"Manifest -> {manifest_path}")
    print("Sources:", json.dumps(train_by_src, indent=2))


if __name__ == "__main__":
    main()
