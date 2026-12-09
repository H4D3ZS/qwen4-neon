#!/usr/bin/env python3
"""Compile an agentic + broad-knowledge distillation mix to upgrade the 4B/9B beyond cyber+SWE.

Goal: make the dense coders powerful generalists AND tool-callers while keeping the offensive-security edge
(train this mix together with training/security's offsec-swe output, not instead of it).

Reuses the filters, dedup, row-shape and manifest machinery from
`training/security/compile_offsec_swe_data.py` and only adds the sources + two mappers specific to agentic/
tool-calling and reasoning data. Tool-call arguments are canonicalized to parsed objects (not JSON strings),
which the Qwen/Inkling chat templates require.

Run with the data venv (streams parquet; big sources early-stop):
    /Volumes/WD-SSD/Caches/training-venv/bin/python -I training/distill/compile_agentic_knowledge.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "security"))
from compile_offsec_swe_data import (  # noqa: E402  (shared machinery)
    MAX_CHARS, SEED, clean, download, list_files, map_messages, prompt_key, read_rows, sha256, text,
)


def map_sys_conv(row):
    """system (str) + conversations (list) -> normalized messages; tools kept if present."""
    mapped = map_messages(row)
    if not mapped:
        return None
    system = text(row.get("system")).strip()
    if system and system.lower() not in ("", "none", "changeme") and (not mapped["messages"] or mapped["messages"][0]["role"] != "system"):
        mapped["messages"].insert(0, {"role": "system", "content": system})
    return mapped


def _as_list(v):
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        try:
            p = json.loads(v)
            return p if isinstance(p, list) else [p]
        except json.JSONDecodeError:
            return []
    return []


def map_xlam(row):
    """xLAM: query + tools(json) + answers(json list of {name, arguments}) -> user + assistant tool_calls."""
    query = text(row.get("query")).strip()
    if not query:
        return None
    tools = _as_list(row.get("tools"))
    calls = []
    for a in _as_list(row.get("answers")):
        if not isinstance(a, dict) or not a.get("name"):
            continue
        args = a.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        calls.append({"type": "function", "function": {"name": a["name"], "arguments": args}})
    if not calls:
        return None
    return {"messages": [{"role": "user", "content": query},
                         {"role": "assistant", "content": "", "tool_calls": calls}],
            "tools": tools}


# name, repo, file regex, mapper, cap, category, licence, read_cap(raw rows before stopping)
SOURCES = [
    ("smoltalk",    "HuggingFaceTB/smoltalk",                 r"data/all/train-.*\.parquet$",   map_messages, 9000, "knowledge", "apache-2.0", 160000),
    ("openthoughts","open-thoughts/OpenThoughts-114k",        r"data/train-\d+-of-\d+\.parquet$", map_sys_conv, 6000, "reasoning", "apache-2.0", 90000),
    ("xlam",        "Salesforce/xlam-function-calling-60k",    r"xlam_function_calling_60k\.json$", map_xlam,   4000, "agentic",   "cc-by-4.0", 0),
    ("hermes-fc",   "NousResearch/hermes-function-calling-v1", r"(func-calling.*|json-mode-agentic)\.json$", map_messages, 4000, "agentic", "apache-2.0", 0),
    ("toolace",     "Team-ACE/ToolACE",                        r"data\.json$",                   map_sys_conv, 4000, "agentic",   "apache-2.0", 0),
]


def compile_source(spec, raw_root, seen, rng):
    name, repo, pattern, mapper, cap, category, licence, read_cap = spec
    stats = {k: 0 for k in ("raw", "unmapped", "bad_shape", "short", "identity_or_refusal", "too_long", "duplicate")}
    files = [f for f in list_files(repo) if re.search(pattern, f)]
    if not files:
        raise RuntimeError(f"{repo}: no file matches {pattern}")
    kept, checksums = [], {}
    stop = False
    for filename in sorted(files):
        if stop:
            break
        path = download(repo, filename, raw_root / name)
        checksums[filename] = sha256(path)
        for raw in read_rows(path):
            stats["raw"] += 1
            row = clean(mapper(raw), stats)
            if row:
                key = prompt_key(row["messages"])
                if key in seen:
                    stats["duplicate"] += 1
                else:
                    seen.add(key)
                    kept.append({
                        "messages_json": json.dumps(row["messages"], ensure_ascii=False),
                        "tools_json": json.dumps(row["tools"], ensure_ascii=False),
                        "source": f"{category}:{name}",
                        "has_thinking": row["has_thinking"],
                    })
            if read_cap and stats["raw"] >= read_cap and len(kept) >= cap:
                stop = True
                break
    stats["passed_filters"] = len(kept)
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    stats["kept"] = len(kept)
    return kept, {"repo": repo, "licence": licence, "category": category, "files_sha256": checksums, **stats}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", default="/Volumes/WD-SSD/training/data/raw/agentic-knowledge")
    ap.add_argument("--output-dir", default="/Volumes/WD-SSD/training/data/agentic-knowledge")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--valid-fraction", type=float, default=0.02)
    args = ap.parse_args()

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
        path = output_dir / f"{split}-agentic-knowledge.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in split_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest[f"{split}_rows"] = len(split_rows)
        manifest[f"{split}_sha256"] = sha256(path)
    (output_dir / "manifest-agentic-knowledge.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"TOTAL train={len(train)} valid={len(valid)} -> {output_dir}", flush=True)


if __name__ == "__main__":
    main()
