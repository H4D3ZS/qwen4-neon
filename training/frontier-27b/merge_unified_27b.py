#!/usr/bin/env python3 -I
"""Merge Stage-1 (Opus 5.5 + Fable 5.1/5) and Stage-2 (Gemini 4 Neon + 3.1/3 Pro) splits.

Outputs:
  - data/splits/train-27b-unified.jsonl
  - data/splits/valid-27b-unified.jsonl
  - data/splits/manifest-27b-unified.json
Guarantees zero train/valid prompt overlap while preserving intentional upsampling
of gemini-4-neon-gold (5x) and curated-coding/curated-security (3x).
"""
import collections
import json
import os
import random
import re

SEED = 42
SPLITS = "/Volumes/WD-SSD/training/data/splits"


def norm_prompt(row):
    msgs = json.loads(row["messages_json"])
    for m in msgs:
        if m.get("role") == "user":
            c = (m.get("content") or "").strip()
            if c and not c.startswith("<tool_response>"):
                return re.sub(r"\s+", " ", c)[:1000]
    return ""


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    rng = random.Random(SEED)

    v1 = read_jsonl(os.path.join(SPLITS, "valid-27b.jsonl"))
    v2 = read_jsonl(os.path.join(SPLITS, "valid-27b-neon.jsonl"))

    valid_rows = []
    valid_prompts = set()
    for r in v1 + v2:
        pk = norm_prompt(r)
        if pk and pk in valid_prompts:
            continue
        if pk:
            valid_prompts.add(pk)
        valid_rows.append(r)

    t1 = read_jsonl(os.path.join(SPLITS, "train-27b.jsonl"))
    t2 = read_jsonl(os.path.join(SPLITS, "train-27b-neon.jsonl"))

    # Collect prompts already present in t1 so curated-replay / security-replay are not double-counted
    t1_prompts = {norm_prompt(r) for r in t1}
    train_rows = []
    for r in t1:
        pk = norm_prompt(r)
        if pk and pk in valid_prompts:
            continue
        train_rows.append(r)

    for r in t2:
        pk = norm_prompt(r)
        if pk and pk in valid_prompts:
            continue
        if r["source"] in ("curated-replay", "security-replay") and pk in t1_prompts:
            continue
        train_rows.append(r)

    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)

    tr_out = os.path.join(SPLITS, "train-27b-unified.jsonl")
    va_out = os.path.join(SPLITS, "valid-27b-unified.jsonl")
    mf_out = os.path.join(SPLITS, "manifest-27b-unified.json")

    for path, rows in ((tr_out, train_rows), (va_out, valid_rows)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Independent verification
    tr_check_prompts = set()
    va_check_prompts = set()
    counts = {"train": collections.Counter(), "valid": collections.Counter()}
    think_counts = {"train": 0, "valid": 0}
    char_totals = {"train": 0, "valid": 0}

    for sname, path, pset in (("train", tr_out, tr_check_prompts), ("valid", va_out, va_check_prompts)):
        for r in read_jsonl(path):
            assert set(r.keys()) == {"messages_json", "tools_json", "source", "has_thinking"}
            pk = norm_prompt(r)
            if pk:
                pset.add(pk)
            counts[sname][r["source"]] += 1
            if r["has_thinking"]:
                think_counts[sname] += 1
            char_totals[sname] += len(r["messages_json"])

    overlap = len(tr_check_prompts & va_check_prompts)
    assert overlap == 0, f"Train/valid overlap detected: {overlap}"

    manifest = {
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "train_approx_tokens": char_totals["train"] // 4,
        "valid_approx_tokens": char_totals["valid"] // 4,
        "train_has_thinking_rows": think_counts["train"],
        "valid_has_thinking_rows": think_counts["valid"],
        "train_by_source": dict(counts["train"]),
        "valid_by_source": dict(counts["valid"]),
        "train_valid_overlap": overlap,
    }
    with open(mf_out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
