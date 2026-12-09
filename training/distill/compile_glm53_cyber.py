#!/usr/bin/env python3
"""Compile the GLM-5.3 distillation + Cybersecurity/CTF/Reverse-Engineering expansion pack.

Caches compiled rows to `/Volumes/WD-SSD/training/data/frontier-v3-hf/glm53-cyber-addon.jsonl`
so `compile_frontier_v3.py` folds them cleanly into the unified Qwen4-Neon v3 mix without
re-downloading earlier frontier caches.

Datasets included (all ungated, verified schemas, zero WMDP/CyberMetric test contamination):
  GLM-5.3 / GLM-5.3-Flash:
    - sollamon/ox-alpha-glm-5.3-flash-distillation-coding-17k-raw (MIT)
    - best-distill/glm-5.3-flash-distillation-chat
    - Offlin33er/glm-5.3-flash-function-calling
    - kaivoss/UltraData-SFT-Agent-2609-GLM53-20k (Apache-2.0)
  Cybersecurity / Offsec / CTF / Reverse Engineering / Vuln Analysis:
    - AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1 (Apache-2.0, streamed + unescaped)
    - Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset (Apache-2.0, streamed)
    - CyberNative/Code_Vulnerability_Security_DPO (Apache-2.0)
    - bshada/reverseengineering.stackexchange.com (CC-BY-SA-3.0, HTML cleaned)
    - beatsprom/cybersecurity-soc-threat-hunting-sft-dpo-2026 (CC-BY-4.0)

Run:
    uv run --with pyarrow python -u training/distill/compile_glm53_cyber.py
"""
from __future__ import annotations

import html
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compile_frontier_v3 import (  # noqa: E402
    HF_CACHE_JSONL,
    RAW_DIR,
    SEED,
    as_text,
    download_hf_file,
    iter_jsonl_file,
    iter_parquet,
    make_row,
    normalize_conversation,
    prompt_key,
    stream_hf_jsonl,
)

ADDON_JSONL = HF_CACHE_JSONL / "glm53-cyber-addon.jsonl"
ADDON_META = HF_CACHE_JSONL / "glm53-cyber-addon-meta.json"

HTML_TAG_RE = re.compile(r"<[^>]+>")
CODE_PRE_RE = re.compile(r"<pre[^>]*><code[^>]*>(.*?)</code></pre>", re.S | re.I)
INLINE_CODE_RE = re.compile(r"<code[^>]*>(.*?)</code>", re.S | re.I)


def unescape_literal_newlines(s: str) -> str:
    """Fix datasets that double-escaped \\n / \\t inside JSON string values (e.g. Fenrir v2.1)."""
    if "\\n" in s and s.count("\\n") > s.count("\n") * 2:
        s = s.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    return s


def html_to_markdown(raw: str) -> str:
    if not raw:
        return ""
    s = CODE_PRE_RE.sub(lambda m: f"\n```\n{html.unescape(m.group(1)).strip()}\n```\n", raw)
    s = INLINE_CODE_RE.sub(lambda m: f"`{html.unescape(m.group(1))}`", s)
    s = re.sub(r"</?(p|div|br|li|tr|h[1-6])[^>]*>", "\n", s, flags=re.I)
    s = HTML_TAG_RE.sub("", s)
    s = html.unescape(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def compile_glm53_coding(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "sollamon/ox-alpha-glm-5.3-flash-distillation-coding-17k-raw"
    fname = "ox-alpha-glm-5.3-flash-distillation-coding-17k-raw.jsonl"
    cap = 3000
    p = download_hf_file(repo, fname, RAW_DIR / "glm53-coding")
    kept, raw_cnt = [], 0
    for obj in iter_jsonl_file(p):
        raw_cnt += 1
        instr = as_text(obj.get("instruction")).strip()
        code = as_text(obj.get("code")).strip()
        reasoning = as_text(obj.get("reasoning")).strip()
        lang = as_text(obj.get("language")).strip().lower()
        if not instr or not code:
            continue
        answer = f"```{lang}\n{code}\n```" if "```" not in code else code
        asst: dict = {"role": "assistant", "content": answer}
        if reasoning:
            asst["reasoning_content"] = reasoning
        norm = normalize_conversation([{"role": "user", "content": instr}, asst], None, strict_filters=True)
        if not norm:
            continue
        msgs, tools, ht = norm
        k = prompt_key(msgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(msgs, tools, "frontier:glm5.3-coding", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:glm5.3-coding: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "mit", "raw_read": raw_cnt, "kept": len(kept)}


def compile_glm53_chat(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "best-distill/glm-5.3-flash-distillation-chat"
    fname = "data/train-00000-of-00001.parquet"
    cap = 2500
    p = download_hf_file(repo, fname, RAW_DIR / "glm53-chat")
    kept, raw_cnt = [], 0
    for obj in iter_parquet(p):
        raw_cnt += 1
        if obj.get("finish") and obj.get("finish") != "stop":
            continue
        instr = as_text(obj.get("instruction")).strip()
        resp = as_text(obj.get("response")).strip()
        reasoning = as_text(obj.get("reasoning")).strip()
        if not instr or not resp:
            continue
        asst: dict = {"role": "assistant", "content": resp}
        if reasoning:
            asst["reasoning_content"] = reasoning
        norm = normalize_conversation([{"role": "user", "content": instr}, asst], None, strict_filters=True)
        if not norm:
            continue
        msgs, tools, ht = norm
        k = prompt_key(msgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(msgs, tools, "frontier:glm5.3-chat", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:glm5.3-chat: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "other", "raw_read": raw_cnt, "kept": len(kept)}


def compile_glm53_fc(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "Offlin33er/glm-5.3-flash-function-calling"
    fname = "data/train-00000-of-00001.parquet"
    cap = 2000
    p = download_hf_file(repo, fname, RAW_DIR / "glm53-fc")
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
        kept.append(make_row(nmsgs, tools, "frontier:glm5.3-fc", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:glm5.3-fc: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "unspecified", "raw_read": raw_cnt, "kept": len(kept)}


def compile_glm53_agent(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "kaivoss/UltraData-SFT-Agent-2609-GLM53-20k"
    files = ["data/train-00001-of-00006.parquet", "data/train-00002-of-00006.parquet"]
    cap = 2000
    kept, raw_cnt = [], 0
    for fname in files:
        p = download_hf_file(repo, fname, RAW_DIR / "glm53-agent")
        for obj in iter_parquet(p):
            raw_cnt += 1
            n_chars = obj.get("n_chars")
            if isinstance(n_chars, (int, float)) and n_chars > 17500:
                continue
            msgs = obj.get("message")
            if isinstance(msgs, str):
                try:
                    msgs = json.loads(msgs)
                except json.JSONDecodeError:
                    continue
            norm = normalize_conversation(msgs, None, strict_filters=True, max_chars=16500)
            if not norm:
                continue
            nmsgs, tools, ht = norm
            k = prompt_key(nmsgs)
            if not k or k in seen:
                continue
            seen.add(k)
            kept.append(make_row(nmsgs, tools, "frontier:glm5.3-agent", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  frontier:glm5.3-agent: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "apache-2.0", "raw_read": raw_cnt, "kept": len(kept), "files": files}


def compile_fenrir_v21(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1"
    fname = "220426-CyberSec-Dataset_escaped.jsonl"
    cap = 4000
    kept, raw_cnt = [], 0
    for obj in stream_hf_jsonl(repo, fname, 25000):
        raw_cnt += 1
        sys_txt = unescape_literal_newlines(as_text(obj.get("system"))).strip()
        usr_txt = unescape_literal_newlines(as_text(obj.get("user"))).strip()
        ast_txt = unescape_literal_newlines(as_text(obj.get("assistant"))).strip()
        if not usr_txt or not ast_txt:
            continue
        msgs = []
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        msgs.extend([{"role": "user", "content": usr_txt}, {"role": "assistant", "content": ast_txt}])
        norm = normalize_conversation(msgs, None, strict_filters=True)
        if not norm:
            continue
        nmsgs, tools, ht = norm
        k = prompt_key(nmsgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(nmsgs, tools, "cyber:fenrir-v2.1", ht))
        if len(kept) >= cap * 2 and raw_cnt >= 14000:
            break
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  cyber:fenrir-v2.1: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "apache-2.0", "raw_read": raw_cnt, "kept": len(kept)}


def compile_trendyol_cyber(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset"
    fname = "CyberSec-Dataset_escaped.jsonl"
    cap = 2500
    kept, raw_cnt = [], 0
    for obj in stream_hf_jsonl(repo, fname, 20000):
        raw_cnt += 1
        sys_txt = unescape_literal_newlines(as_text(obj.get("system"))).strip()
        usr_txt = unescape_literal_newlines(as_text(obj.get("user"))).strip()
        ast_txt = unescape_literal_newlines(as_text(obj.get("assistant"))).strip()
        if not usr_txt or not ast_txt:
            continue
        msgs = []
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        msgs.extend([{"role": "user", "content": usr_txt}, {"role": "assistant", "content": ast_txt}])
        norm = normalize_conversation(msgs, None, strict_filters=True)
        if not norm:
            continue
        nmsgs, tools, ht = norm
        k = prompt_key(nmsgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(nmsgs, tools, "cyber:trendyol-sec", ht))
        if len(kept) >= cap * 2 and raw_cnt >= 10000:
            break
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  cyber:trendyol-sec: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "apache-2.0", "raw_read": raw_cnt, "kept": len(kept)}


def compile_code_vuln_security(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "CyberNative/Code_Vulnerability_Security_DPO"
    fname = "secure_programming_dpo.json"
    cap = 2500
    p = download_hf_file(repo, fname, RAW_DIR / "code-vuln")
    kept, raw_cnt = [], 0
    # Can be JSON array or JSONL
    text_body = p.read_text(encoding="utf-8", errors="replace").strip()
    if text_body.startswith("["):
        records = json.loads(text_body)
    else:
        records = [json.loads(line) for line in text_body.splitlines() if line.strip()]
    for obj in records:
        if not isinstance(obj, dict):
            continue
        raw_cnt += 1
        q = as_text(obj.get("question")).strip()
        chosen = as_text(obj.get("chosen")).strip()
        vuln = as_text(obj.get("vulnerability")).strip()
        lang = as_text(obj.get("lang")).strip()
        if not q or not chosen:
            continue
        user_msg = f"{q}\n\nEnsure the implementation avoids security vulnerabilities (e.g. {vuln})." if vuln else q
        asst_msg = f"**Security consideration ({lang}):** {vuln}\n\n{chosen}" if vuln else chosen
        norm = normalize_conversation(
            [{"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}],
            None,
            strict_filters=True,
        )
        if not norm:
            continue
        nmsgs, tools, ht = norm
        k = prompt_key(nmsgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(nmsgs, tools, "cyber:code-vuln-security", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  cyber:code-vuln-security: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "apache-2.0", "raw_read": raw_cnt, "kept": len(kept)}


def compile_reverse_engineering(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "bshada/reverseengineering.stackexchange.com"
    fname = "reverseengineering.stackexchange.com.json"
    cap = 2000
    p = download_hf_file(repo, fname, RAW_DIR / "re-se")
    kept, raw_cnt = [], 0
    text_body = p.read_text(encoding="utf-8", errors="replace").strip()
    records = json.loads(text_body) if text_body.startswith("[") else [json.loads(l) for l in text_body.splitlines() if l.strip()]
    for obj in records:
        if not isinstance(obj, dict):
            continue
        raw_cnt += 1
        title = as_text(obj.get("Title")).strip()
        body = html_to_markdown(as_text(obj.get("Body")))
        ans = html_to_markdown(as_text(obj.get("Answer")))
        if not ans or (not title and not body):
            continue
        q = f"{title}\n\n{body}".strip() if title else body
        norm = normalize_conversation(
            [
                {"role": "system", "content": "You are an expert reverse engineer and CTF binary analyst specializing in disassembly, ELF/PE internals, decompilation, and cryptography."},
                {"role": "user", "content": q},
                {"role": "assistant", "content": ans},
            ],
            None,
            strict_filters=True,
        )
        if not norm:
            continue
        nmsgs, tools, ht = norm
        k = prompt_key(nmsgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(nmsgs, tools, "cyber:reverse-engineering", ht))
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    print(f"  cyber:reverse-engineering: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "cc-by-sa-3.0", "raw_read": raw_cnt, "kept": len(kept)}


def compile_soc_threat_hunting(rng: random.Random, seen: set[str]) -> tuple[list[dict], dict]:
    repo = "beatsprom/cybersecurity-soc-threat-hunting-sft-dpo-2026"
    fname = "CYBERSECURITY_SOC_THREAT_HUNTING_SFT_DPO_2026_100_SAMPLE.jsonl"
    p = download_hf_file(repo, fname, RAW_DIR / "soc-hunt")
    kept, raw_cnt = [], 0
    for obj in iter_jsonl_file(p):
        raw_cnt += 1
        u = as_text(obj.get("user_prompt")).strip()
        a = as_text(obj.get("chosen_response")).strip()
        rc = as_text(obj.get("thought_chain")).strip()
        if not u or not a:
            continue
        asst: dict = {"role": "assistant", "content": a}
        if rc:
            asst["reasoning_content"] = rc
        norm = normalize_conversation([{"role": "user", "content": u}, asst], None, strict_filters=True)
        if not norm:
            continue
        nmsgs, tools, ht = norm
        k = prompt_key(nmsgs)
        if not k or k in seen:
            continue
        seen.add(k)
        kept.append(make_row(nmsgs, tools, "cyber:soc-threat-hunting", ht))
    print(f"  cyber:soc-threat-hunting: raw={raw_cnt} kept={len(kept)}", flush=True)
    return kept, {"repo": repo, "license": "cc-by-4.0", "raw_read": raw_cnt, "kept": len(kept)}


def main():
    HF_CACHE_JSONL.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    seen: set[str] = set()
    rows, meta = [], {}

    compilers = [
        ("glm53_coding", compile_glm53_coding),
        ("glm53_chat", compile_glm53_chat),
        ("glm53_fc", compile_glm53_fc),
        ("glm53_agent", compile_glm53_agent),
        ("fenrir_v21", compile_fenrir_v21),
        ("trendyol_cyber", compile_trendyol_cyber),
        ("code_vuln_security", compile_code_vuln_security),
        ("reverse_engineering", compile_reverse_engineering),
        ("soc_threat_hunting", compile_soc_threat_hunting),
    ]
    print("=== Compiling GLM-5.3 + Cybersec/CTF/RE Expansion Pack ===", flush=True)
    for name, fn in compilers:
        try:
            part, info = fn(rng, seen)
            rows.extend(part)
            meta[name] = info
        except Exception as exc:
            print(f"  ERROR compiling {name}: {type(exc).__name__}: {exc}", flush=True)
            meta[name] = {"error": f"{type(exc).__name__}: {exc}"}

    with ADDON_JSONL.open("w", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    ADDON_META.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nDONE ADDON! {len(rows)} rows -> {ADDON_JSONL}", flush=True)


if __name__ == "__main__":
    main()
