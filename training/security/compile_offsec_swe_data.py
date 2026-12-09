#!/usr/bin/env python3
"""Compile an offensive-security + software-engineering fine-tuning mix from public Hugging Face datasets.

For an authorized-use model: bug bounty (scope-checked), HTB/CTF, DVWA-style web-app practice, plus general
software engineering. Each source is downloaded, mapped to the repo's row shape
(`messages_json`, `tools_json`, `source`, `has_thinking`), filtered, deduplicated, capped, and written as
train/valid JSONL with a manifest recording per-source counts, licences and file checksums.

Run with the data venv:
    /Volumes/WD-SSD/Caches/training-venv/bin/python -I training/security/compile_offsec_swe_data.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import urllib.request
from pathlib import Path

MAX_CHARS = 16000  # ~4k tokens across every message of a row
MIN_ANSWER_CHARS = 150
SEED = 3407

SELF_ID = re.compile(r"\b(i am|i'm|as) (claude|chatgpt|gemini|gpt|grok|an ai (language )?model (developed|created|trained|made) by)\b", re.I)
REFUSAL = re.compile(r"^\s*(i'?m sorry|i am sorry|i can(no|')t (help|assist|do that)|i cannot (help|assist|comply)|as an ai|i (won't|will not) (help|assist|provide))", re.I)
ROLE_ALIASES = {"human": "user", "gpt": "assistant", "model": "assistant", "bot": "assistant", "function": "tool", "tool_call": "assistant"}


def text(value) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def pair(user: str, answer: str, reasoning: str = "") -> dict | None:
    user, answer, reasoning = text(user).strip(), text(answer).strip(), text(reasoning).strip()
    if not user or not answer:
        return None
    assistant = {"role": "assistant", "content": answer}
    if reasoning and len(user) + len(answer) + len(reasoning) <= MAX_CHARS:
        assistant["reasoning_content"] = reasoning
    return {"messages": [{"role": "user", "content": user}, assistant], "tools": []}


def map_messages(row):
    messages = row.get("messages") or row.get("conversations")
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except json.JSONDecodeError:
            return None
    if not isinstance(messages, list):
        return None
    out = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        role = message.get("role") or message.get("from")
        role = ROLE_ALIASES.get(role, role)
        if role not in {"system", "user", "assistant", "tool"}:
            return None
        normalized = {"role": role, "content": text(message.get("content", message.get("value")))}
        for key in ("reasoning_content", "tool_calls", "tool_call_id", "name"):
            if message.get(key):
                normalized[key] = message[key]
        out.append(normalized)
    tools = row.get("tools") or []
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            tools = []
    return {"messages": out, "tools": tools if isinstance(tools, list) else []}


def map_offseccyber(row):
    # Drop the bulk CVE/NVD recitation; keep offensive web-appsec, HackerOne, PortSwigger.
    meta = row.get("metadata") or {}
    src = (text(meta.get("training_source")) + " " + text(meta.get("source_name")) + " " + text(meta.get("source"))).lower()
    if "nvd" in src or "cve program" in src or "cve record" in src:
        return None
    return map_messages(row)


def map_offsec_thinking(row):
    meta = row.get("metadata") or {}
    if meta.get("is_negative") or meta.get("rejection"):
        return None
    return map_messages(row)


def _join(label, value) -> str:
    value = text(value).strip()
    return f"{label}:\n{value}" if value else ""


def map_bugbounty(row):
    # Structured records of several `type`s; synthesize a question and an answer per type.
    rtype = row.get("type")
    if row.get("question") and row.get("answer"):
        return pair(row["question"], row["answer"])
    parts, question = [], None
    if rtype == "technique" and row.get("technique_name"):
        question = f"Explain the {row['technique_name']} technique ({text(row.get('category'))}) for authorized web application testing."
        for label, key in [("Impact", "impact"), ("Exploitation steps", "exploitation_steps"), ("Payload examples", "payload_examples"), ("Detection bypass", "detection_bypass"), ("Remediation", "remediation")]:
            parts.append(_join(label, row.get(key)))
    elif rtype == "methodology" and row.get("methodology_name"):
        question = f"Describe the {row['methodology_name']} methodology and its phases."
        for label, key in [("Description", "description"), ("Phases", "phases"), ("Scope", "scope"), ("Deliverables", "deliverables")]:
            parts.append(_join(label, row.get(key)))
    elif rtype == "checklist" and row.get("checklist_name"):
        question = f"Give the {row['checklist_name']} checklist for {text(row.get('target_type'))}."
        parts.append(_join("Items", row.get("items")))
    elif row.get("vulnerability_type") and row.get("steps_to_reproduce"):
        question = f"Write an authorized bug-bounty report for a {row['vulnerability_type']} finding."
        for label, key in [("Title", "title_template"), ("Description", "description_template"), ("Steps to reproduce", "steps_to_reproduce"), ("Impact", "impact_description"), ("Severity", "severity_justification"), ("Remediation", "remediation_suggestion")]:
            parts.append(_join(label, row.get(key)))
    elif row.get("name") and row.get("usage_examples"):
        question = f"How is {row['name']} used in a penetration test, and what should I watch for?"
        parts.append(_join("Usage", row.get("usage_examples")))
        parts.append(_join("Important", row.get("flags_important")))
    if not question:
        return None
    answer = "\n\n".join(p for p in parts if p)
    return pair(question, answer)


def map_flat_sua(row):
    system = text(row.get("system")).strip()
    messages = []
    if system and system.lower() not in ("changeme", "none", ""):
        messages.append({"role": "system", "content": system})
    user, assistant = text(row.get("user")).strip(), text(row.get("assistant")).strip()
    if not user or not assistant:
        return None
    messages += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    return {"messages": messages, "tools": []}


# name, repo, file regex, mapper, cap, category, licence
SOURCES = [
    ("offseccyber", "PentesterFlow/OffsecCyber", r"(^|/)train\.jsonl$", map_offseccyber, 5000, "offsec", "apache-2.0"),
    ("offseccyber-thinking", "PentesterFlow/OffsecCyber-Thinking", r"\.jsonl$", map_offsec_thinking, 4000, "offsec", "gpl-2.0"),
    ("ctf", "Nanhang/ctf-dataset", r"ctf-dataset\.jsonl$", map_messages, 3000, "ctf", "mit"),
    ("bugbounty", "AYI-NEDJIMI/bug-bounty-pentest-en", r"\.json$", map_bugbounty, 2000, "offsec", "apache-2.0"),
    ("agentic-coding", "AlicanKiraz0/Agentic-Chain-of-Thought-Coding-SFT-Dataset-v1.1", r"\.jsonl$", map_flat_sua, 4000, "swe", "apache-2.0"),
]


def list_files(repo: str) -> list[str]:
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=60) as response:
        return [item["rfilename"] for item in json.load(response).get("siblings", [])]


def download(repo: str, filename: str, raw_dir: Path) -> Path:
    target = raw_dir / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    done = target.with_suffix(target.suffix + ".done")
    if not done.is_file():
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}"
        subprocess.run(["curl", "-L", "--fail", "-sS", "-C", "-", "-o", str(target), url], check=True)
        done.write_text("ok\n")
    return target


def read_rows(path: Path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            yield from batch.to_pylist()
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict):
                        yield row
    elif path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict):
            data = next((value for value in data.values() if isinstance(value, list)), [data])
        yield from (row for row in data if isinstance(row, dict))


def clean(mapped, stats) -> dict | None:
    if not mapped:
        stats["unmapped"] += 1
        return None
    messages, tools = mapped["messages"], mapped["tools"]
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        stats["bad_shape"] += 1
        return None
    if not any(m["role"] == "user" and m["content"].strip() for m in messages):
        stats["bad_shape"] += 1
        return None
    final = messages[-1]
    answer = final["content"].strip()
    uses_tools = bool(tools) or any(m.get("tool_calls") or m["role"] == "tool" for m in messages)
    if not uses_tools and len(answer) < MIN_ANSWER_CHARS:
        stats["short"] += 1
        return None
    assistant_text = "\n".join(m["content"] for m in messages if m["role"] == "assistant")
    if SELF_ID.search(assistant_text) or REFUSAL.search(answer):  # drop model-identity rows and refusals
        stats["identity_or_refusal"] += 1
        return None
    size = sum(len(m["content"]) + len(text(m.get("reasoning_content"))) + len(text(m.get("tool_calls"))) for m in messages)
    size += len(json.dumps(tools)) if tools else 0
    if size > MAX_CHARS:
        stats["too_long"] += 1
        return None
    has_thinking = any(text(m.get("reasoning_content")).strip() for m in messages if m["role"] == "assistant")
    return {"messages": messages, "tools": tools, "has_thinking": has_thinking}


def prompt_key(messages) -> str:
    first_user = next(m["content"] for m in messages if m["role"] == "user" and m["content"].strip())
    return hashlib.sha256(re.sub(r"\s+", " ", first_user).strip()[:2000].lower().encode()).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compile_source(spec, raw_root, seen, rng):
    name, repo, pattern, mapper, cap, category, licence = spec
    stats = {k: 0 for k in ("raw", "unmapped", "bad_shape", "short", "identity_or_refusal", "too_long", "duplicate")}
    files = [f for f in list_files(repo) if re.search(pattern, f)]
    if not files:
        raise RuntimeError(f"{repo}: no file matches {pattern}")
    kept, checksums = [], {}
    for filename in sorted(files):
        path = download(repo, filename, raw_root / name)
        checksums[filename] = sha256(path)
        for raw in read_rows(path):
            stats["raw"] += 1
            row = clean(mapper(raw), stats)
            if not row:
                continue
            key = prompt_key(row["messages"])
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)
            kept.append({
                "messages_json": json.dumps(row["messages"], ensure_ascii=False),
                "tools_json": json.dumps(row["tools"], ensure_ascii=False),
                "source": f"{category}:{name}",
                "has_thinking": row["has_thinking"],
            })
    stats["passed_filters"] = len(kept)
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    stats["kept"] = len(kept)
    return kept, {"repo": repo, "licence": licence, "category": category, "files_sha256": checksums, **stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", default="/Volumes/WD-SSD/training/data/raw/offsec-swe")
    parser.add_argument("--output-dir", default="/Volumes/WD-SSD/training/data/offsec-swe")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--valid-fraction", type=float, default=0.02)
    args = parser.parse_args()

    raw_root, output_dir = Path(args.raw_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    seen, rows, manifest = set(), [], {"max_chars": MAX_CHARS, "seed": SEED, "sources": {}}
    for spec in SOURCES:
        if args.only and spec[0] not in args.only:
            continue
        try:
            kept, info = compile_source(spec, raw_root, seen, rng)
        except Exception as error:
            manifest["sources"][spec[0]] = {"repo": spec[1], "error": f"{type(error).__name__}: {error}"}
            print(f"FAILED {spec[0]}: {error}", flush=True)
            continue
        rows.extend(kept)
        manifest["sources"][spec[0]] = info
        print(f"{spec[0]}: raw={info['raw']} passed={info['passed_filters']} kept={info['kept']}", flush=True)

    rng.shuffle(rows)
    valid_count = max(1, int(len(rows) * args.valid_fraction)) if rows else 0
    valid, train = rows[:valid_count], rows[valid_count:]
    for split, split_rows in (("train", train), ("valid", valid)):
        path = output_dir / f"{split}-offsec-swe.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in split_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest[f"{split}_rows"] = len(split_rows)
        manifest[f"{split}_sha256"] = sha256(path)
    (output_dir / "manifest-offsec-swe.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"TOTAL train={len(train)} valid={len(valid)} -> {output_dir}", flush=True)


if __name__ == "__main__":
    main()
