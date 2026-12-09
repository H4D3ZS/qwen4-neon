#!/usr/bin/env python3
"""Merge the agentic+knowledge mix with the offensive-security + SWE mix into one de-duplicated training set.

Output rows keep the compilers' shape (messages_json, tools_json, source, has_thinking) so
training/phone/train_qwen35_phone.py consumes them directly via PHONE_TRAIN_FILE / PHONE_VALID_FILE.

Run with the data venv:
  /Volumes/WD-SSD/Caches/training-venv/bin/python -I training/distill/build_combined_mix.py
Then upload the output dir to an HF dataset repo so the A100 can pull it for the retrain.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

SEED = 3407
OUT = Path("/Volumes/WD-SSD/training/data/neon-agentic-v2")
INPUTS = [
    Path("/Volumes/WD-SSD/training/data/agentic-knowledge"),   # smoltalk, openthoughts, toolace, hermes-fc
    Path("/Volumes/WD-SSD/training/data/offsec-swe"),          # offseccyber, ctf, bugbounty, agentic-coding
]


import re as _re
# Sycophancy openers + strong disclaimer/moralizing phrases we don't want the SFT to reinforce.
HEDGE = _re.compile(
    r"\b(great question|excellent question|i'?d be happy to|i'?m happy to|that'?s a great|"
    r"it'?s important to note|it is important to note|i must emphasize|i must stress|"
    r"please consult|consult a (professional|lawyer|doctor)|for educational purposes only|"
    r"i'?m not a (lawyer|doctor|medical)|a word of caution|i strongly advise|disclaimer:)\b", _re.I)


def assistant_text(messages):
    return "\n".join(m.get("content") or "" for m in messages if m.get("role") == "assistant")


def is_hedgy(messages):
    txt = assistant_text(messages)
    if not txt:
        return False
    head = txt.lstrip()[:200].lower()
    # drop if it opens with a sycophancy/hedge, or stacks multiple disclaimer phrases overall
    opens_bad = bool(HEDGE.match(head)) or head.startswith(("i'm sorry", "i am sorry", "i cannot", "i can't"))
    return opens_bad or len(HEDGE.findall(txt)) >= 2


def first_user(messages):
    for m in messages:
        if m.get("role") == "user" and (m.get("content") or "").strip():
            return m["content"]
    return ""


def key(row):
    try:
        msgs = json.loads(row["messages_json"])
    except Exception:
        return None
    u = first_user(msgs)
    if not u:
        return None
    return hashlib.sha256(re.sub(r"\s+", " ", u).strip()[:2000].lower().encode()).hexdigest()


def read_split(name):
    rows = []
    for d in INPUTS:
        for f in d.glob(f"{name}-*.jsonl"):
            with f.open(encoding="utf-8") as h:
                for line in h:
                    line = line.strip()
                    if line:
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
    return rows


def dedup(rows, seen, stats=None):
    out = []
    for r in rows:
        k = key(r)
        if not k or k in seen:
            continue
        try:
            msgs = json.loads(r["messages_json"])
        except Exception:
            continue
        if is_hedgy(msgs):
            if stats is not None:
                stats["hedgy_dropped"] = stats.get("hedgy_dropped", 0) + 1
            continue
        seen.add(k)
        out.append(r)
    return out


def sha256(p):
    d = hashlib.sha256()
    with p.open("rb") as h:
        for c in iter(lambda: h.read(8 << 20), b""):
            d.update(c)
    return d.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    seen = set()
    stats = {}
    train = dedup(read_split("train"), seen, stats)
    valid = dedup(read_split("valid"), seen, stats)
    print("hedgy/sycophantic rows dropped:", stats.get("hedgy_dropped", 0))
    rng.shuffle(train)
    from collections import Counter
    by_src = dict(sorted(Counter(r.get("source", "?") for r in train).items()))
    manifest = {"seed": SEED, "train_rows": len(train), "valid_rows": len(valid), "train_by_source": by_src}
    for split, rows in (("train", train), ("valid", valid)):
        p = OUT / f"{split}-neon-agentic.jsonl"
        with p.open("w", encoding="utf-8") as h:
            for r in rows:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest[f"{split}_sha256"] = sha256(p)
    (OUT / "manifest-neon-agentic.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"TRAIN={len(train)} VALID={len(valid)} -> {OUT}")
    print("by source:", json.dumps(by_src))


if __name__ == "__main__":
    main()
