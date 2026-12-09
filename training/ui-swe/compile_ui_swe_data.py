#!/usr/bin/env python3
"""Compile an open UI/UX + software-engineering fine-tuning mix from public Hugging Face datasets.

Each source is downloaded into its own directory, mapped to the repo's normalized row shape
(`messages_json`, `tools_json`, `source`, `has_thinking`), filtered, deduplicated, capped, and written
as train/valid JSONL with a manifest recording row counts, licences, and file checksums.

Run with the data venv (needs pyarrow):
    /Volumes/WD-SSD/Caches/training-venv/bin/python -I training/ui-swe/compile_ui_swe_data.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Iterator

MAX_CHARS = 16000  # about 4k tokens across every message of a row
MIN_ANSWER_CHARS = 200
SEED = 3407

VENDOR = re.compile(r"\b(claude|anthropic|openai|chatgpt|gpt-?\d|gemini|google deepmind|fable|opus|sonnet|grok|deepseek|qwen|mistral)\b", re.I)
SELF_ID = re.compile(
    r"\b(i am|i'm|as) (claude|chatgpt|gemini|gpt|grok|an ai (language )?model (developed|created|trained|made) by)\b", re.I
)
REFUSAL = re.compile(r"^\s*(i'm sorry|i am sorry|i can(no|')t (help|assist)|i cannot (help|assist)|as an ai)", re.I)
UI_WORDS = re.compile(
    r"\b(ui|ux|component|layout|page|navbar|sidebar|modal|dialog|form|button|card|dashboard|tailwind|shadcn|css|"
    r"responsive|animation|theme|dark mode|accessib|aria|landing|hero|table|menu|tabs?|toast|carousel|grid|flex)\b",
    re.I,
)
ROLE_ALIASES = {"human": "user", "gpt": "assistant", "model": "assistant", "bot": "assistant", "function": "tool"}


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


def fence(code: str, lang: str) -> str:
    code = text(code).strip()
    return code if code.startswith("```") else f"```{lang}\n{code}\n```"


# --- per-dataset mappers: raw row -> {"messages": [...], "tools": [...]} or None ---------------------------------

def map_ui_instruct(row):
    return pair(row.get("prompt"), row.get("completion"))


def map_shadcn_codex(row):
    return pair(row.get("prompt"), fence(row.get("content"), "tsx"))


def map_uigen_t2(row):
    return pair(row.get("prompt"), row.get("response"), row.get("reasoning"))


def map_nextjs(row):
    question = text(row.get("question"))
    if not UI_WORDS.search(question):
        return None
    return pair(question, row.get("response"), row.get("reasoning"))


def map_flutter(row):
    goal, initial, final = text(row.get("goal")).strip(), text(row.get("initial_code")).strip(), text(row.get("final_code")).strip()
    if not goal or not final:
        return None
    user = goal if not initial else f"{goal}\n\nCurrent code:\n{fence(initial, 'dart')}"
    return pair(user, fence(final, "dart"))


def map_cookbook(row):
    return pair(row.get("question"), row.get("answer"))


def map_opus_frontend(row):
    problem = row.get("evolved_problem") or row.get("seed_problem")
    return pair(problem, row.get("solution"), row.get("reasoning"))


def map_wcag(row):
    fail_html, pass_html = text(row.get("fail_html")).strip(), text(row.get("pass_html")).strip()
    if not fail_html or not pass_html:
        return None
    criterion = f"WCAG 2.2 success criterion {text(row.get('sc_id'))} ({text(row.get('title'))})"
    user = f"This markup fails {criterion}. Fix it and explain the change.\n\n{fence(fail_html, 'html')}"
    answer = f"{fence(pass_html, 'html')}\n\n{text(row.get('explanation')).strip()}"
    manual = text(row.get("how_to_test_manually")).strip()
    if manual:
        answer += f"\n\nHow to verify: {manual}"
    return pair(user, answer)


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


# name, repo, file regex, mapper, cap, category, licence as stated on the dataset page
SOURCES = [
    ("ui-instruct-4k", "iamdyeus/ui-instruct-4k", r"^(train|validation)\.jsonl$", map_ui_instruct, 5000, "ui", "apache-2.0"),
    ("react-shadcn-codex", "valentin-marquez/react-shadcn-codex", r"react_shadcn_codex\.json$", map_shadcn_codex, 3000, "ui", "mit (collection; upstream repo licences apply per row)"),
    ("uigen-t2", "Tesslate/UIGEN-T2", r"\.parquet$", map_uigen_t2, 9000, "ui", "apache-2.0"),
    ("nextjs", "Tesslate/Next.js-Dataset", r"\.parquet$", map_nextjs, 7000, "ui", "apache-2.0"),
    ("flutter-examples", "bbidpa/flutter-full-examples-v1", r"^train\.jsonl$", map_flutter, 4500, "ui", "apache-2.0"),
    ("frontend-cookbook", "Tensoic/FrontendCookbook", r"\.parquet$", map_cookbook, 3000, "ui", "apache-2.0"),
    ("opus-frontend", "glyphsoftware/opus-4.6-frontend-development", r"dataset\.jsonl$", map_opus_frontend, 804, "ui", "apache-2.0"),
    ("gpt-frontend", "runanlab/gpt-5.4-frontend-development-27052026", r"\.jsonl$", map_messages, 834, "ui", "cc-by-4.0"),
    ("landing-pages", "KalnRangelov/landing-page-training-data", r"^data_md/train\.jsonl$", map_messages, 550, "ui", "mit"),
    ("wcag-pairs", "VeduisWeb/wcag-2-2-html-fail-pass-pairs", r"^data/pairs\.jsonl$", map_wcag, 64, "ui", "cc-by-4.0"),
    ("uigen-t3-agent", "TeichAI/Hunter-Alpha-UIGEN-T3-Agent-SFT", r"\.jsonl$", map_messages, 1500, "ui-agent", "mit"),
    ("fable5-agentic", "Nexlab/fable5-agentic-coding-sft", r"sft_curated_full\.jsonl$", map_messages, 8000, "swe", "mit"),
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


def read_rows(path: Path) -> Iterator[dict]:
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
            data = next((value for value in data.values() if isinstance(value, list)), [])
        yield from (row for row in data if isinstance(row, dict))


def clean(mapped: dict | None, stats: dict) -> dict | None:
    if not mapped:
        stats["unmapped"] += 1
        return None
    messages, tools = mapped["messages"], mapped["tools"]
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        stats["bad_shape"] += 1
        return None
    uses_tools = bool(tools) or any(m.get("tool_calls") or m["role"] == "tool" for m in messages)
    if messages[0]["role"] == "system" and VENDOR.search(messages[0]["content"]):
        if uses_tools:  # the vendor-branded system prompt defines the tool contract; do not keep half of it
            stats["vendor_system"] += 1
            return None
        messages = messages[1:]
    if not any(m["role"] == "user" and m["content"].strip() for m in messages):
        stats["bad_shape"] += 1
        return None
    final = messages[-1]
    answer = final["content"].strip()
    if not uses_tools and len(answer) < MIN_ANSWER_CHARS:
        stats["short"] += 1
        return None
    if not (answer or final.get("tool_calls")):
        stats["bad_shape"] += 1
        return None
    assistant_text = "\n".join(m["content"] for m in messages if m["role"] == "assistant")
    if SELF_ID.search(assistant_text) or REFUSAL.search(answer):
        stats["identity_or_refusal"] += 1
        return None
    size = sum(len(m["content"]) + len(text(m.get("reasoning_content"))) + len(text(m.get("tool_calls"))) for m in messages)
    size += len(json.dumps(tools)) if tools else 0
    if size > MAX_CHARS:
        stats["too_long"] += 1
        return None
    has_thinking = any(text(m.get("reasoning_content")).strip() for m in messages if m["role"] == "assistant")
    return {"messages": messages, "tools": tools, "has_thinking": has_thinking}


def prompt_key(messages: list[dict]) -> str:
    first_user = next(m["content"] for m in messages if m["role"] == "user" and m["content"].strip())
    return hashlib.sha256(re.sub(r"\s+", " ", first_user).strip()[:2000].lower().encode()).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compile_source(spec, raw_root: Path, seen: set[str], rng: random.Random) -> tuple[list[dict], dict]:
    name, repo, pattern, mapper, cap, category, licence = spec
    stats = {key: 0 for key in ("raw", "unmapped", "bad_shape", "vendor_system", "short", "identity_or_refusal", "too_long", "duplicate")}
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
                "source": f"open-{category}:{name}",
                "has_thinking": row["has_thinking"],
            })
    stats["passed_filters"] = len(kept)
    if len(kept) > cap:
        kept = rng.sample(kept, cap)
    stats["kept"] = len(kept)
    return kept, {"repo": repo, "licence": licence, "category": category, "files_sha256": checksums, **stats}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", default="/Volumes/WD-SSD/training/data/raw/ui-swe")
    parser.add_argument("--output-dir", default="/Volumes/WD-SSD/training/data/ui-swe")
    parser.add_argument("--only", nargs="*", help="Compile only these source names")
    parser.add_argument("--valid-fraction", type=float, default=0.02)
    args = parser.parse_args()

    raw_root, output_dir = Path(args.raw_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    seen: set[str] = set()
    rows, manifest = [], {"max_chars": MAX_CHARS, "seed": SEED, "sources": {}}
    for spec in SOURCES:
        if args.only and spec[0] not in args.only:
            continue
        try:
            kept, info = compile_source(spec, raw_root, seen, rng)
        except Exception as error:  # one unavailable dataset must not sink the whole mix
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
        path = output_dir / f"{split}-ui-swe.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in split_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest[f"{split}_rows"] = len(split_rows)
        manifest[f"{split}_sha256"] = sha256(path)
    (output_dir / "manifest-ui-swe.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"TOTAL train={len(train)} valid={len(valid)} -> {output_dir}", flush=True)
    if not rows:
        sys.exit(1)


if __name__ == "__main__":
    main()
