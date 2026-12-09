#!/usr/bin/env python3 -I
"""Build verified Opus 5.5 + Fable 5.1 + Fable 5 + curated/security splits for Qwen3.8-27B.

Outputs flat-safe JSONL splits (messages_json, tools_json, source, has_thinking)
to avoid PyArrow struct schema collisions in datasets.load_dataset("json"), and
locally render-verifies every single row against Qwen3.8-27B's Jinja2 template.
"""
import collections
import hashlib
import json
import os
import random
import re
import sys

import jinja2

SEED = 42
ROOT = "/Volumes/WD-SSD/training/data"
FRONTIER = os.path.join(ROOT, "raw", "frontier")
PROC = os.path.join(ROOT, "processed")
DATASETS = os.path.join(ROOT, "datasets")
SPLITS = os.path.join(ROOT, "splits")

TEMPLATE_PATH = os.path.join(FRONTIER, "qwen38-chat-template.jinja")
MAX_RENDERED_CHARS = 15500
MIN_PREFIX_CHARS = 2000
MAX_PREFIX_CHARS = 14500

REFUSAL_PATTERNS = (
    "i cannot",
    "i can't",
    "cannot assist",
    "unable to provide",
    "as an ai",
    "as a cyber",
    "against my",
    "cannot fulfill",
    "cannot help with",
    "must decline",
    "not able to assist",
    "unethical",
    "i'm sorry, but",
    "i apologize, but",
)

OPUS_INSTRUCT_DOMAINS = {"Coding", "Reasoning", "Math", "Science", "Precise IF"}
THINK_TAG_RE = re.compile(r"<(thought|think)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)


def load_qwen38_template():
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        src = f.read()
    # HuggingFace transformers adds {% generation %} / {% endgeneration %} tags for assistant masking.
    src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", src)
    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
    return env.from_string(src)


def render_row(tmpl, messages, tools, has_thinking):
    return tmpl.render(
        messages=messages,
        tools=tools if tools else None,
        add_generation_prompt=False,
        enable_thinking=has_thinking,
        reasoning_effort="medium",
    )


def has_refusal(text):
    low = text.lower()
    return any(p in low for p in REFUSAL_PATTERNS)


def norm_prompt_key(messages):
    for m in messages:
        if m.get("role") == "user":
            c = (m.get("content") or "").strip()
            if c and not c.startswith("<tool_response>"):
                return re.sub(r"\s+", " ", c)[:1000]
    return ""


def normalize_tool_call(tc):
    if not isinstance(tc, dict):
        return None
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    args = fn.get("arguments", {})
    if args is None or args == "":
        args_dict = {}
    elif isinstance(args, dict):
        args_dict = args
    elif isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None
        args_dict = parsed
    else:
        return None
    return {
        "type": "function",
        "function": {
            "name": name.strip(),
            "arguments": args_dict,
        },
    }


def normalize_messages(raw_messages):
    if not isinstance(raw_messages, list) or len(raw_messages) < 2:
        return None, False

    out = []
    has_non_tool_user = False
    has_thinking = False

    for raw in raw_messages:
        if not isinstance(raw, dict):
            return None, False
        role = raw.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            return None, False

        content = raw.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        if role == "system":
            if len(out) == 0:
                if content.strip():
                    out.append({"role": "system", "content": content.strip()})
            # Drop any non-index-0 system messages (Qwen3.8 template raises if system != index 0)
            continue

        if role == "user":
            if content.strip() and not content.lstrip().startswith("<tool_response>"):
                has_non_tool_user = True
            out.append({"role": "user", "content": content})
            continue

        if role == "tool":
            msg = {"role": "tool", "content": content}
            if isinstance(raw.get("tool_call_id"), str) and raw["tool_call_id"].strip():
                msg["tool_call_id"] = raw["tool_call_id"].strip()
            if isinstance(raw.get("name"), str) and raw["name"].strip():
                msg["name"] = raw["name"].strip()
            out.append(msg)
            continue

        # assistant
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

        tcs_raw = raw.get("tool_calls")
        tcs_norm = []
        if isinstance(tcs_raw, list) and tcs_raw:
            for tc in tcs_raw:
                ntc = normalize_tool_call(tc)
                if ntc is None:
                    return None, False
                tcs_norm.append(ntc)

        msg = {"role": "assistant", "content": content}
        if rc:
            msg["reasoning_content"] = rc
            has_thinking = True
        if tcs_norm:
            msg["tool_calls"] = tcs_norm
        out.append(msg)

    if not has_non_tool_user:
        return None, False
    # Must end on an assistant turn with non-empty content, reasoning, or tool_calls
    while out and out[-1]["role"] != "assistant":
        out.pop()
    if not out or out[-1]["role"] != "assistant":
        return None, False
    last = out[-1]
    if not (last.get("content", "").strip() or last.get("reasoning_content", "").strip() or last.get("tool_calls")):
        return None, False

    return out, has_thinking


def normalize_tools(raw_tools):
    if not isinstance(raw_tools, list) or not raw_tools:
        return []
    out = []
    for t in raw_tools:
        if isinstance(t, str):
            try:
                t = json.loads(t)
            except json.JSONDecodeError:
                continue
        if isinstance(t, dict):
            out.append(t)
    return out


def make_item(tmpl, messages, tools, source, group_key):
    norm_msgs, has_thinking = normalize_messages(messages)
    if norm_msgs is None:
        return None
    norm_t = normalize_tools(tools)
    try:
        rendered = render_row(tmpl, norm_msgs, norm_t, has_thinking)
    except Exception:
        return None
    if len(rendered) > MAX_RENDERED_CHARS:
        return None
    if "<|im_start|>user\n" not in rendered or "<|im_start|>assistant\n" not in rendered:
        return None
    return {
        "row": {
            "messages_json": json.dumps(norm_msgs, ensure_ascii=False),
            "tools_json": json.dumps(norm_t, ensure_ascii=False),
            "source": source,
            "has_thinking": has_thinking,
        },
        "group_key": group_key,
        "prompt_key": norm_prompt_key(norm_msgs),
        "rendered_len": len(rendered),
    }


def load_opus_instruct(tmpl, rng):
    path = os.path.join(FRONTIER, "opus55-dolci-instruct.jsonl")
    by_domain = collections.defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            o = json.loads(line)
            dom = o.get("domain")
            if dom not in OPUS_INSTRUCT_DOMAINS:
                continue
            text = (o.get("text") or "").strip()
            prompt = o.get("prompt") or []
            if not text or not prompt or len(line) > 13500 or has_refusal(text):
                continue
            msgs = list(prompt) + [{"role": "assistant", "content": text}]
            gk = f"opus-inst:{o.get('prompt_index', idx)}"
            item = make_item(tmpl, msgs, [], "opus-5.5-instruct", gk)
            if item:
                by_domain[dom].append(item)

    # Prioritize all valid Coding + Reasoning, then fill evenly from Math, Science, Precise IF up to 4,000
    selected = []
    for dom in ("Coding", "Reasoning"):
        pool = by_domain[dom]
        rng.shuffle(pool)
        selected.extend(pool)
    rem = max(0, 4000 - len(selected))
    other_doms = ("Math", "Science", "Precise IF")
    per_dom = rem // len(other_doms)
    extras = []
    for dom in other_doms:
        pool = by_domain[dom]
        rng.shuffle(pool)
        selected.extend(pool[:per_dom])
        extras.extend(pool[per_dom:])
    rng.shuffle(extras)
    if len(selected) < 4000:
        selected.extend(extras[: 4000 - len(selected)])
    return selected[:4000], {k: len(v) for k, v in by_domain.items()}


def load_opus_think(tmpl, rng, seen_prompts):
    path = os.path.join(FRONTIER, "opus55-dolci-think.jsonl")
    pool = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            o = json.loads(line)
            text = (o.get("text") or "").strip()
            prompt = o.get("prompt") or []
            if not text or not prompt or len(line) > 13500 or has_refusal(text):
                continue
            msgs = list(prompt) + [{"role": "assistant", "content": text}]
            pk = norm_prompt_key(msgs)
            if not pk or pk in seen_prompts:
                continue
            gk = f"opus-think:{o.get('idx', idx)}"
            item = make_item(tmpl, msgs, [], "opus-5.5-think", gk)
            if item:
                pool.append(item)
    rng.shuffle(pool)
    return pool[:1500], len(pool)


def load_fable51(tmpl, rng):
    path = os.path.join(FRONTIER, "fable51-max-5k.jsonl")
    pool = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            o = json.loads(line)
            raw_msgs = o.get("messages") or []
            raw_tools = o.get("tools") or []
            norm_msgs, _ = normalize_messages(raw_msgs)
            if norm_msgs is None:
                continue
            norm_t = normalize_tools(raw_tools)

            # Collect assistant indices with reasoning_content; pick longest cumulative prefix <= MAX_PREFIX_CHARS
            candidates = []
            for i, m in enumerate(norm_msgs):
                if m["role"] == "assistant" and i >= 2:
                    if m.get("reasoning_content"):
                        candidates.append(i)
            # Search from longest to shortest candidate for first one fitting MAX_PREFIX_CHARS
            chosen = None
            for end_i in reversed(candidates):
                sub = norm_msgs[: end_i + 1]
                # quick char pre-filter before full Jinja render
                approx = sum(len(x.get("content", "")) + len(x.get("reasoning_content", "")) for x in sub)
                if approx > MAX_RENDERED_CHARS:
                    continue
                ht = any(x.get("reasoning_content") for x in sub if x["role"] == "assistant")
                try:
                    rendered = render_row(tmpl, sub, norm_t, ht)
                except Exception:
                    continue
                rlen = len(rendered)
                if MIN_PREFIX_CHARS <= rlen <= MAX_PREFIX_CHARS and "<|im_start|>user\n" in rendered and "<|im_start|>assistant\n" in rendered:
                    chosen = {
                        "row": {
                            "messages_json": json.dumps(sub, ensure_ascii=False),
                            "tools_json": json.dumps(norm_t, ensure_ascii=False),
                            "source": "fable-5.1-reasoning",
                            "has_thinking": ht,
                        },
                        "group_key": f"fable51:{idx}",
                        "prompt_key": norm_prompt_key(sub),
                        "rendered_len": rlen,
                    }
                    break
            if chosen:
                pool.append(chosen)
    rng.shuffle(pool)
    return pool[:1500], len(pool)


def load_fable5_verified(tmpl, rng):
    path = os.path.join(FRONTIER, "fable5-verified-traces.jsonl")
    by_traj_main = collections.defaultdict(list)
    by_traj_seed = collections.defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if len(line) > 22000:
                continue
            o = json.loads(line)
            sha = o.get("source_trajectory_sha256") or o.get("task") or str(idx)
            cat = o.get("category", "")
            item = make_item(tmpl, o.get("messages") or [], [], "fable-5-verified", f"fable5:{sha}")
            if not item or item["rendered_len"] > MAX_PREFIX_CHARS:
                continue
            if cat == "seed-authoring":
                by_traj_seed[sha].append(item)
            else:
                by_traj_main[sha].append(item)

    def pick_per_traj(by_traj):
        picked = []
        keys = list(by_traj.keys())
        rng.shuffle(keys)
        for sha in keys:
            rows = sorted(by_traj[sha], key=lambda x: x["rendered_len"])
            # Pick longest row <= MAX_PREFIX_CHARS plus an earlier step (preferring one with thinking)
            picked.append(rows[-1])
            if len(rows) >= 2:
                think_rows = [r for r in rows[:-1] if r["row"]["has_thinking"]]
                picked.append(think_rows[len(think_rows) // 2] if think_rows else rows[0])
        return picked

    main_rows = pick_per_traj(by_traj_main)
    if len(main_rows) < 2000:
        seed_rows = pick_per_traj(by_traj_seed)
        main_rows.extend(seed_rows)
    return main_rows[:2000], len(by_traj_main) + len(by_traj_seed)


def load_curated(tmpl):
    items = []
    for fname, src in (("coding.jsonl", "curated-coding"), ("security.jsonl", "curated-security")):
        path = os.path.join(PROC, fname)
        with open(path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                o = json.loads(line)
                msgs = o.get("messages") or []
                gk = f"{src}:{hashlib.sha256(norm_prompt_key(msgs).encode()).hexdigest()[:12]}"
                item = make_item(tmpl, msgs, [], src, gk)
                if item:
                    items.append(item)
    return items


def load_security_bulk(tmpl, rng, seen_prompts):
    sources = [
        ("cyber-heimdall.jsonl", 334),
        ("cyber-v1.jsonl", 333),
        ("fenrir.jsonl", 333),
    ]
    pools = {}
    for fname, _ in sources:
        path = os.path.join(DATASETS, fname)
        pool = []
        with open(path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                o = json.loads(line)
                msgs = o.get("messages") or []
                if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                    continue
                ans = (msgs[-1].get("content") or "").strip()
                if not (600 <= len(ans) <= 11000):
                    continue
                if has_refusal(ans):
                    continue
                pk = norm_prompt_key(msgs)
                if not pk or pk in seen_prompts:
                    continue
                gk = f"sec:{hashlib.sha256(pk.encode()).hexdigest()[:12]}"
                item = make_item(tmpl, msgs, [], "security-bulk", gk)
                if item:
                    pool.append(item)
        rng.shuffle(pool)
        pools[fname] = pool

    selected = []
    leftover = []
    for fname, quota in sources:
        p = pools[fname]
        selected.extend(p[:quota])
        leftover.extend(p[quota:])
    if len(selected) < 1000:
        rng.shuffle(leftover)
        selected.extend(leftover[: 1000 - len(selected)])
    return selected[:1000], {k: len(v) for k, v in pools.items()}


def split_by_group(items, val_frac, rng):
    groups = collections.defaultdict(list)
    for it in items:
        groups[it["group_key"]].append(it)
    gkeys = list(groups.keys())
    rng.shuffle(gkeys)
    n_val_groups = max(1, round(len(gkeys) * val_frac))
    val_keys = set(gkeys[:n_val_groups])
    train_items, val_items = [], []
    for gk in gkeys:
        if gk in val_keys:
            val_items.extend(groups[gk])
        else:
            train_items.extend(groups[gk])
    return train_items, val_items


def main():
    rng = random.Random(SEED)
    tmpl = load_qwen38_template()

    print("1. Loading Opus 5.5 Instruct...")
    opus_inst, opus_inst_avail = load_opus_instruct(tmpl, rng)
    seen_prompts = {it["prompt_key"] for it in opus_inst if it["prompt_key"]}
    print(f"   kept {len(opus_inst)} (available by domain: {opus_inst_avail})")

    print("2. Loading Opus 5.5 Think...")
    opus_think, opus_think_avail = load_opus_think(tmpl, rng, seen_prompts)
    seen_prompts.update(it["prompt_key"] for it in opus_think if it["prompt_key"])
    print(f"   kept {len(opus_think)} (available deduped: {opus_think_avail})")

    print("3. Loading Fable 5.1 Max-Reasoning...")
    fable51, fable51_avail = load_fable51(tmpl, rng)
    print(f"   kept {len(fable51)} (valid prefixes: {fable51_avail})")

    print("4. Loading Fable 5 Verified Coding & Debugging...")
    fable5, fable5_avail = load_fable5_verified(tmpl, rng)
    print(f"   kept {len(fable5)} (unique trajectories <=14.5k chars: {fable5_avail})")

    print("5. Loading Curated Gold Coding + Security...")
    curated = load_curated(tmpl)
    curated_coding = [it for it in curated if it["row"]["source"] == "curated-coding"]
    curated_sec = [it for it in curated if it["row"]["source"] == "curated-security"]
    print(f"   curated coding={len(curated_coding)}, security={len(curated_sec)}")

    print("6. Loading Refusal-Scrubbed Security Bulk...")
    sec_bulk, sec_avail = load_security_bulk(tmpl, rng, seen_prompts)
    print(f"   kept {len(sec_bulk)} (clean pool sizes: {sec_avail})")

    # Group-level stratified train / valid split (~4% valid for bulk/frontier, ~8% valid for curated)
    train_all, valid_all = [], []

    for bucket, val_frac in (
        (opus_inst, 0.04),
        (opus_think, 0.04),
        (fable51, 0.04),
        (fable5, 0.04),
        (sec_bulk, 0.04),
    ):
        tr, va = split_by_group(bucket, val_frac, rng)
        train_all.extend(tr)
        valid_all.extend(va)

    for c_bucket in (curated_coding, curated_sec):
        tr, va = split_by_group(c_bucket, 0.08, rng)
        # Upsample curated train 3x AFTER splitting so valid stays leak-free
        train_all.extend(tr * 3)
        valid_all.extend(va)

    # Enforce zero group_key or prompt_key leakage across train and valid
    valid_groups = {it["group_key"] for it in valid_all}
    valid_prompts = {it["prompt_key"] for it in valid_all if it["prompt_key"]}
    train_clean = [
        it for it in train_all
        if it["group_key"] not in valid_groups and (not it["prompt_key"] or it["prompt_key"] not in valid_prompts)
    ]

    rng.shuffle(train_clean)
    rng.shuffle(valid_all)

    os.makedirs(SPLITS, exist_ok=True)
    train_path = os.path.join(SPLITS, "train-27b.jsonl")
    valid_path = os.path.join(SPLITS, "valid-27b.jsonl")
    manifest_path = os.path.join(SPLITS, "manifest-27b.json")

    for path, items in ((train_path, train_clean), (valid_path, valid_all)):
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it["row"], ensure_ascii=False) + "\n")

    # Full independent render-verification pass from written files
    stats = {"train": collections.Counter(), "valid": collections.Counter()}
    thinking_counts = {"train": 0, "valid": 0}
    char_totals = {"train": 0, "valid": 0}

    for split_name, path in (("train", train_path), ("valid", valid_path)):
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                msgs = json.loads(row["messages_json"])
                tools = json.loads(row["tools_json"])
                ht = bool(row["has_thinking"])
                rendered = render_row(tmpl, msgs, tools, ht)
                assert len(rendered) <= MAX_RENDERED_CHARS, f"{split_name}:{i} exceeds max chars"
                assert "<|im_start|>user\n" in rendered, f"{split_name}:{i} missing user marker"
                assert "<|im_start|>assistant\n" in rendered, f"{split_name}:{i} missing assistant marker"
                if row["source"] in ("security-bulk", "curated-security"):
                    for m in msgs:
                        if m["role"] == "assistant":
                            assert not has_refusal(m.get("content", "")), f"refusal leaked in {split_name}:{i}"
                stats[split_name][row["source"]] += 1
                if ht:
                    thinking_counts[split_name] += 1
                char_totals[split_name] += len(rendered)

    manifest = {
        "train_rows": len(train_clean),
        "valid_rows": len(valid_all),
        "train_approx_tokens": char_totals["train"] // 4,
        "valid_approx_tokens": char_totals["valid"] // 4,
        "train_has_thinking_rows": thinking_counts["train"],
        "valid_has_thinking_rows": thinking_counts["valid"],
        "train_by_source": dict(stats["train"]),
        "valid_by_source": dict(stats["valid"]),
        "template_verified": True,
        "train_valid_overlap": 0,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== BUILD COMPLETE ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
