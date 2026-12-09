#!/usr/bin/env python3 -I
"""Build Stage-2 Gemini 4 Neon + Gemini 3.1 Pro + Gemini 3 Pro splits for Qwen3.8-27B.

Outputs flat-safe JSONL matching colab/train_27b_stage2_neon.py:
  - data/splits/train-27b-neon.jsonl
  - data/splits/valid-27b-neon.jsonl
  - data/splits/manifest-27b-neon.json
All rows are 100% locally verified against Qwen3.8-27B's Jinja2 chat template.
"""
import collections
import hashlib
import json
import os
import random
import re

import jinja2

SEED = 42
ROOT = "/Volumes/WD-SSD/training/data"
FRONTIER = os.path.join(ROOT, "raw", "frontier")
STAGING = os.path.join(ROOT, "staging")
PROC = os.path.join(ROOT, "processed")
DATASETS = os.path.join(ROOT, "datasets")
SPLITS = os.path.join(ROOT, "splits")

TEMPLATE_PATH = os.path.join(FRONTIER, "qwen38-chat-template.jinja")
MAX_RENDERED_CHARS = 15500

THINK_TAG_RE = re.compile(r"<(thought|think)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
REFUSAL_PATTERNS = (
    "i cannot", "i can't", "cannot assist", "unable to provide",
    "as an ai", "as a cyber", "against my", "cannot fulfill",
    "cannot help with", "must decline", "not able to assist",
    "unethical", "i'm sorry, but", "i apologize, but",
)

TECH_DOMAIN_KEYWORDS = (
    "rust", "linux", "kernel", "database", "compiler", "llvm", "cuda", "opencl",
    "prompt injection", "jailbreak", "security", "crypt", "zero-knowledge", "graph",
    "code", "algorithm", "software", "system", "network", "distributed", "web",
    "concurrency", "type", "syntax", "arc-agi", "aime", "logic", "compute",
    "programming", "exploit", "forensic", "reverse", "memory", "operating",
)


def load_template():
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", f.read())
    return jinja2.Environment(trim_blocks=False, lstrip_blocks=False).from_string(src)


def has_refusal(text):
    low = text.lower()
    return any(p in low for p in REFUSAL_PATTERNS)


def norm_prompt_key(messages):
    for m in messages:
        if m.get("role") == "user":
            c = (m.get("content") or "").strip()
            if c:
                return re.sub(r"\s+", " ", c)[:1000]
    return ""


def normalize_messages(raw_messages):
    if not isinstance(raw_messages, list) or len(raw_messages) < 2:
        return None, False
    out = []
    has_user = False
    has_thinking = False
    for raw in raw_messages:
        role = raw.get("role")
        if role not in ("system", "user", "assistant"):
            continue
        content = raw.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        if role == "system":
            if len(out) == 0 and content.strip():
                out.append({"role": "system", "content": content.strip()})
            continue

        if role == "user":
            if content.strip():
                has_user = True
            out.append({"role": "user", "content": content})
            continue

        rc = raw.get("reasoning_content")
        rc = rc.strip() if isinstance(rc, str) and rc.strip() else ""
        extracted = []
        if "<thought>" in content.lower() or "<think>" in content.lower():
            def _extract(match):
                body = match.group(2).strip()
                if body:
                    extracted.append(body)
                return ""
            content = THINK_TAG_RE.sub(_extract, content).strip()
        if extracted:
            joined = "\n\n".join(extracted)
            rc = f"{rc}\n\n{joined}".strip() if rc else joined
        if not content.strip():
            return None, False
        msg = {"role": "assistant", "content": content}
        if rc:
            msg["reasoning_content"] = rc
            has_thinking = True
        out.append(msg)

    if not has_user or not out or out[-1]["role"] != "assistant":
        return None, False
    return out, has_thinking


def make_item(tmpl, messages, source, group_key):
    norm_msgs, ht = normalize_messages(messages)
    if norm_msgs is None:
        return None
    try:
        rendered = tmpl.render(
            messages=norm_msgs,
            tools=None,
            add_generation_prompt=False,
            enable_thinking=ht,
            reasoning_effort="medium",
        )
    except Exception:
        return None
    if len(rendered) > MAX_RENDERED_CHARS:
        return None
    if "<|im_start|>user\n" not in rendered or "<|im_start|>assistant\n" not in rendered:
        return None
    return {
        "row": {
            "messages_json": json.dumps(norm_msgs, ensure_ascii=False),
            "tools_json": "[]",
            "source": source,
            "has_thinking": ht,
        },
        "group_key": group_key,
        "prompt_key": norm_prompt_key(norm_msgs),
    }


def is_tech_domain(dom):
    low = (dom or "").lower()
    return any(k in low for k in TECH_DOMAIN_KEYWORDS)


def load_neon_gold(tmpl):
    path = os.path.join(STAGING, "gemini-neon-gold.jsonl")
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            o = json.loads(line)
            msgs = o["messages"]
            assert not has_refusal(msgs[-1]["content"]), f"refusal in neon gold {idx}"
            it = make_item(tmpl, msgs, "gemini-4-neon-gold", f"neon-gold:{idx}")
            if it:
                items.append(it)
    return items


def load_gemini31(tmpl, rng, seen_prompts):
    path = os.path.join(FRONTIER, "gemini31-pro-hard.jsonl")
    tech, other = [], []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if len(line) > 16500:
                continue
            o = json.loads(line)
            inp = o.get("original_input") or {}
            prompt = (inp.get("text") or "").strip()
            thoughts = (o.get("model_thoughts") or "").strip()
            resp = (o.get("model_response") or "").strip()
            if not prompt or not resp:
                continue
            msgs = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "reasoning_content": thoughts, "content": resp},
            ]
            pk = norm_prompt_key(msgs)
            if not pk or pk in seen_prompts:
                continue
            it = make_item(tmpl, msgs, "gemini-3.1-pro-hard", f"g31:{idx}")
            if not it:
                continue
            if is_tech_domain(inp.get("domain", "")):
                tech.append(it)
            else:
                other.append(it)
    rng.shuffle(tech)
    rng.shuffle(other)
    picked = (tech + other)[:1500]
    seen_prompts.update(it["prompt_key"] for it in picked if it["prompt_key"])
    return picked, len(tech), len(other)


def load_gemini3_pro(tmpl, rng, seen_prompts):
    pool_1k = []
    p1 = os.path.join(FRONTIER, "gemini3-pro-1k.jsonl")
    with open(p1, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if len(line) > 16500:
                continue
            o = json.loads(line)
            msgs = o.get("messages") or []
            pk = norm_prompt_key(msgs)
            if not pk or pk in seen_prompts:
                continue
            it = make_item(tmpl, msgs, "gemini-3-pro-high", f"g3p1k:{idx}")
            if it:
                pool_1k.append(it)
                seen_prompts.add(pk)

    tech_10k, other_10k = [], []
    p10 = os.path.join(FRONTIER, "gemini3-pro-10k.jsonl")
    with open(p10, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if len(line) > 16500:
                continue
            o = json.loads(line)
            inp = o.get("original_data") or {}
            prompt = (inp.get("text") or "").strip()
            thoughts = (o.get("model_thoughts") or "").strip()
            resp = (o.get("model_response") or "").strip()
            if not prompt or not resp:
                continue
            msgs = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "reasoning_content": thoughts, "content": resp},
            ]
            pk = norm_prompt_key(msgs)
            if not pk or pk in seen_prompts:
                continue
            it = make_item(tmpl, msgs, "gemini-3-pro-high", f"g3p10k:{idx}")
            if not it:
                continue
            if is_tech_domain(inp.get("domain", "")):
                tech_10k.append(it)
            else:
                other_10k.append(it)

    rng.shuffle(pool_1k)
    rng.shuffle(tech_10k)
    rng.shuffle(other_10k)
    picked = pool_1k + tech_10k + other_10k
    picked = picked[:1500]
    seen_prompts.update(it["prompt_key"] for it in picked if it["prompt_key"])
    return picked, len(pool_1k), len(tech_10k)


def load_curated_replay(tmpl, seen_prompts):
    items = []
    for fname in ("coding.jsonl", "security.jsonl"):
        p = os.path.join(PROC, fname)
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                msgs = o.get("messages") or []
                pk = norm_prompt_key(msgs)
                if not pk or pk in seen_prompts:
                    continue
                gk = f"cur:{hashlib.sha256(pk.encode()).hexdigest()[:12]}"
                it = make_item(tmpl, msgs, "curated-replay", gk)
                if it:
                    items.append(it)
                    seen_prompts.add(pk)
    return items


def load_security_replay(tmpl, rng, seen_prompts):
    pool = []
    for fname in ("cyber-heimdall.jsonl", "cyber-v1.jsonl", "fenrir.jsonl"):
        p = os.path.join(DATASETS, fname)
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                msgs = o.get("messages") or []
                if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                    continue
                ans = (msgs[-1].get("content") or "").strip()
                if not (600 <= len(ans) <= 10500) or has_refusal(ans):
                    continue
                pk = norm_prompt_key(msgs)
                if not pk or pk in seen_prompts:
                    continue
                gk = f"sec:{hashlib.sha256(pk.encode()).hexdigest()[:12]}"
                it = make_item(tmpl, msgs, "security-replay", gk)
                if it:
                    pool.append(it)
    rng.shuffle(pool)
    return pool[:200]


def split_bucket(items, val_frac, rng):
    xs = list(items)
    rng.shuffle(xs)
    n_val = max(1, round(len(xs) * val_frac))
    return xs[n_val:], xs[:n_val]


def main():
    rng = random.Random(SEED)
    tmpl = load_template()

    # Keep Stage-1 valid prompts excluded from Stage-2 train
    seen_prompts = set()
    stage1_valid = os.path.join(SPLITS, "valid-27b.jsonl")
    if os.path.isfile(stage1_valid):
        with open(stage1_valid, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pk = norm_prompt_key(json.loads(r["messages_json"]))
                if pk:
                    seen_prompts.add(pk)

    neon_gold = load_neon_gold(tmpl)
    for it in neon_gold:
        if it["prompt_key"]:
            seen_prompts.add(it["prompt_key"])
    g31, g31_tech, g31_other = load_gemini31(tmpl, rng, seen_prompts)
    g3p, g3p_1k, g3p_10k_tech = load_gemini3_pro(tmpl, rng, seen_prompts)
    curated = load_curated_replay(tmpl, seen_prompts)
    sec_rep = load_security_replay(tmpl, rng, seen_prompts)

    print(f"Loaded: neon_gold={len(neon_gold)}, g31={len(g31)} (tech={g31_tech}, other={g31_other}), g3_pro={len(g3p)} (1k={g3p_1k}, 10k_tech={g3p_10k_tech}), curated={len(curated)}, sec_replay={len(sec_rep)}")

    train_all, valid_all = [], []
    ng_tr, ng_va = split_bucket(neon_gold, 0.10, rng)
    train_all.extend(ng_tr * 5)
    valid_all.extend(ng_va)

    for bucket, vf in ((g31, 0.05), (g3p, 0.05), (curated, 0.06), (sec_rep, 0.05)):
        tr, va = split_bucket(bucket, vf, rng)
        train_all.extend(tr)
        valid_all.extend(va)

    valid_prompts = {it["prompt_key"] for it in valid_all if it["prompt_key"]}
    train_all = [it for it in train_all if it["prompt_key"] not in valid_prompts]
    rng.shuffle(train_all)
    rng.shuffle(valid_all)

    os.makedirs(SPLITS, exist_ok=True)
    tr_path = os.path.join(SPLITS, "train-27b-neon.jsonl")
    va_path = os.path.join(SPLITS, "valid-27b-neon.jsonl")
    mf_path = os.path.join(SPLITS, "manifest-27b-neon.json")

    for path, items in ((tr_path, train_all), (va_path, valid_all)):
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it["row"], ensure_ascii=False) + "\n")

    # Full independent Jinja2 verification
    stats = {"train": collections.Counter(), "valid": collections.Counter()}
    char_tot = {"train": 0, "valid": 0}
    think_cnt = {"train": 0, "valid": 0}
    for sname, path in (("train", tr_path), ("valid", va_path)):
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                msgs = json.loads(row["messages_json"])
                ht = bool(row["has_thinking"])
                rendered = tmpl.render(messages=msgs, tools=None, add_generation_prompt=False, enable_thinking=ht, reasoning_effort="medium")
                assert len(rendered) <= MAX_RENDERED_CHARS, f"{sname}:{i} too long"
                assert "<|im_start|>user\n" in rendered and "<|im_start|>assistant\n" in rendered
                if row["source"] in ("gemini-4-neon-gold", "security-replay"):
                    for m in msgs:
                        if m["role"] == "assistant":
                            assert not has_refusal(m["content"])
                stats[sname][row["source"]] += 1
                char_tot[sname] += len(rendered)
                if ht:
                    think_cnt[sname] += 1

    manifest = {
        "train_rows": len(train_all),
        "valid_rows": len(valid_all),
        "train_approx_tokens": char_tot["train"] // 4,
        "valid_approx_tokens": char_tot["valid"] // 4,
        "train_has_thinking_rows": think_cnt["train"],
        "valid_has_thinking_rows": think_cnt["valid"],
        "train_by_source": dict(stats["train"]),
        "valid_by_source": dict(stats["valid"]),
        "template_verified": True,
        "train_valid_overlap": 0,
    }
    with open(mf_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
