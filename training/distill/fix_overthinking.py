#!/usr/bin/env python3
"""Build qwen4-neon-v3.1 from v3: fix overthinking without deleting reasoning capability.

Two transforms, aimed squarely at the OBLITERATED fine-tune's failure modes:

  1. DROP the ramble tail. Any row whose longest assistant reasoning_content exceeds
     HARD_CAP chars (~2.5k tokens) is dropped. These are almost entirely non-CTF
     science/coding traces (openthoughts3-science, deepseek-v4.1-coding) that teach the
     model to think for 3k tokens before answering — the opposite of CTF readiness.

  2. CONTROLLABLE reasoning. Every reasoning row gets a `Reasoning effort: low|medium|high`
     line appended to its system message, binned by the row's longest reasoning_content.
     The model learns the mapping, so at serve time you set `low`/`medium` for fast CTF
     answers and keep `high` available for genuinely hard challenges. Non-reasoning rows
     are left untouched (they already teach fast, direct answers).

Everything else (tools, sources, assistant answers) is preserved byte-for-byte. Output is
re-validated through Qwen4ChatEncoder so the fine-tune sees exactly these token boundaries.

Env:
  V3_DIR   [/Volumes/WD-SSD/training/data/qwen4-neon-v3]
  OUT_DIR  [/Volumes/WD-SSD/training/data/qwen4-neon-v3.1]
  ENCODER  [/Volumes/WD-SSD/training/data/raw/frontier/encoding_qwen4.py]
  HARD_CAP [10000]   LOW_MAX [700]   MED_MAX [2400]
"""
from __future__ import annotations

import collections
import importlib.util
import json
import os
import sys
from pathlib import Path

V3 = Path(os.environ.get("V3_DIR", "/Volumes/WD-SSD/training/data/qwen4-neon-v3"))
OUT = Path(os.environ.get("OUT_DIR", "/Volumes/WD-SSD/training/data/qwen4-neon-v3.1"))
ENCODER = os.environ.get("ENCODER", "/Volumes/WD-SSD/training/data/raw/frontier/encoding_qwen4.py")
HARD_CAP = int(os.environ.get("HARD_CAP", "10000"))
LOW_MAX = int(os.environ.get("LOW_MAX", "700"))
MED_MAX = int(os.environ.get("MED_MAX", "2400"))

DIRECTIVE = "Reasoning effort: {}"


def load_encoder():
    spec = importlib.util.spec_from_file_location("encoding_qwen4", ENCODER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod
    spec.loader.exec_module(mod)

    class DummyTok:
        def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
            return [1] * max(1, (len(text) + 3) // 4)

    return mod.Qwen4ChatEncoder(DummyTok())


def effort_bin(max_reasoning: int) -> str:
    if max_reasoning < LOW_MAX:
        return "low"
    if max_reasoning < MED_MAX:
        return "medium"
    return "high"


def inject_effort(msgs: list[dict], bin_label: str) -> list[dict]:
    line = DIRECTIVE.format(bin_label)
    if msgs and msgs[0].get("role") == "system":
        base = msgs[0].get("content") or ""
        # idempotent: do not double-append if already present
        if "Reasoning effort:" not in base:
            msgs[0] = {**msgs[0], "content": (base.rstrip() + "\n\n" + line) if base.strip() else line}
        return msgs
    return [{"role": "system", "content": line}, *msgs]


def transform_split(name: str, encoder) -> dict:
    src = V3 / f"{name}-neon-agentic.jsonl"
    dst = OUT / f"{name}-neon-agentic.jsonl"
    total = dropped = kept = 0
    bins = collections.Counter()
    bad_enc = zero_trainable = over_4k = 0

    with src.open(encoding="utf-8") as h, dst.open("w", encoding="utf-8") as w:
        for line in h:
            line = line.strip()
            if not line:
                continue
            total += 1
            row = json.loads(line)
            msgs = json.loads(row["messages_json"])

            max_reason = 0
            for m in msgs:
                if m.get("role") == "assistant":
                    max_reason = max(max_reason, len((m.get("reasoning_content") or "")))

            if max_reason > HARD_CAP:
                dropped += 1
                continue

            if max_reason > 0:
                b = effort_bin(max_reason)
                msgs = inject_effort(msgs, b)
                bins[b] += 1
            else:
                bins["none"] += 1

            tools = json.loads(row.get("tools_json") or "[]") or None
            try:
                ids, labels = encoder.render_tokens_and_labels(msgs, tools, add_generation_prompt=False)
                if not any(l != -100 for l in labels):
                    zero_trainable += 1
                if len(ids) > 4096:
                    over_4k += 1
            except Exception:
                bad_enc += 1
                continue

            row["messages_json"] = json.dumps(msgs, ensure_ascii=False)
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1

    stats = {
        "total": total,
        "kept": kept,
        "dropped_ramble": dropped,
        "effort_bins": dict(bins),
        "validation": {"bad_enc": bad_enc, "zero_trainable": zero_trainable, "est_over_4k": over_4k},
    }
    print(f"{name}: {json.dumps(stats)}", flush=True)
    return stats


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    encoder = load_encoder()
    manifest = {
        "format": "qwen4-neon-v3.1-overthinking-fixed",
        "base_model": "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
        "derived_from": "qwen4-neon-v3",
        "hard_cap_chars": HARD_CAP,
        "effort_bins_chars": {"low": f"<{LOW_MAX}", "medium": f"<{MED_MAX}", "high": f">={MED_MAX}"},
        "directive": DIRECTIVE.format("<low|medium|high>"),
        "splits": {},
    }
    for name in ("train", "valid"):
        manifest["splits"][name] = transform_split(name, encoder)
    (OUT / "manifest-qwen4-neon-v3.1.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("DONE_FIX_OVERTHINKING", flush=True)


if __name__ == "__main__":
    main()
