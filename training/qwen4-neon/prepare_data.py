#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge unified Neon data with verified Neon teacher trajectories")
    parser.add_argument("--train-input", action="append", required=True)
    parser.add_argument("--valid-input", action="append", required=True)
    parser.add_argument("--teacher-input", action="append", default=[])
    parser.add_argument("--provenance-input", action="append", default=[])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--valid-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


def read_jsonl(path: str) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def normalize_row(row: dict, teacher: bool = False) -> dict:
    if "messages_json" in row:
        messages = json.loads(row["messages_json"])
        tools = json.loads(row.get("tools_json") or "[]")
    else:
        messages = row.get("messages")
        tools = row.get("tools") or []
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("row must contain at least two messages")
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")

    normalized_messages = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}:
            raise ValueError("invalid message role or shape")
        normalized = dict(message)
        content = normalized.get("content", "")
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        normalized["content"] = content
        normalized_messages.append(normalized)

    last = normalized_messages[-1]
    if last.get("role") != "assistant":
        raise ValueError("row must end with an assistant message")
    if not (last.get("content", "").strip() or str(last.get("reasoning_content") or "").strip() or last.get("tool_calls")):
        raise ValueError("final assistant message is empty")

    has_thinking = bool(row.get("has_thinking", False)) or any(
        str(message.get("reasoning_content") or "").strip() or "<think>" in message.get("content", "").lower()
        for message in normalized_messages
        if message.get("role") == "assistant"
    )
    if teacher:
        teacher_name = str(row.get("teacher") or "qwen38neon")
        source = f"neon-teacher:{teacher_name}"
    else:
        source = str(row.get("source") or "unknown")
    return {
        "messages_json": json.dumps(normalized_messages, ensure_ascii=False),
        "tools_json": json.dumps(tools, ensure_ascii=False),
        "source": source,
        "has_thinking": has_thinking,
    }


def prompt_key(row: dict) -> str:
    messages = json.loads(row["messages_json"])
    for message in messages:
        if message.get("role") == "user" and message.get("content", "").strip():
            normalized = re.sub(r"\s+", " ", message["content"]).strip()[:2000]
            if normalized:
                return hashlib.sha256(normalized.encode()).hexdigest()
    return hashlib.sha256(row["messages_json"].encode()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if not 0.0 < args.valid_fraction < 1.0:
        raise SystemExit("--valid-fraction must be between 0 and 1")

    rng = random.Random(args.seed)
    train_rows = []
    for path in args.train_input:
        train_rows.extend(normalize_row(row) for row in read_jsonl(path))
    valid_rows = []
    for path in args.valid_input:
        valid_rows.extend(normalize_row(row) for row in read_jsonl(path))

    teacher_by_id = {}
    teacher_order = []
    for path in args.teacher_input:
        for raw in read_jsonl(path):
            normalized = normalize_row(raw, teacher=True)
            identity = str(raw.get("id") or hashlib.sha256(normalized["messages_json"].encode()).hexdigest())
            if identity not in teacher_by_id:
                teacher_order.append(identity)
            teacher_by_id[identity] = normalized
    teacher_rows = [teacher_by_id[identity] for identity in teacher_order]

    teacher_groups = collections.defaultdict(list)
    for row in teacher_rows:
        teacher_groups[prompt_key(row)].append(row)
    group_keys = sorted(teacher_groups)
    rng.shuffle(group_keys)
    valid_group_count = max(1, round(len(group_keys) * args.valid_fraction)) if group_keys else 0
    teacher_valid_keys = set(group_keys[:valid_group_count])
    for key in group_keys:
        destination = valid_rows if key in teacher_valid_keys else train_rows
        destination.extend(teacher_groups[key])

    valid_prompts = {prompt_key(row) for row in valid_rows}
    train_rows = [row for row in train_rows if prompt_key(row) not in valid_prompts]
    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)
    if not train_rows or not valid_rows:
        raise SystemExit("both train and validation rows are required")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "train-neon-distilled.jsonl", train_rows)
    write_jsonl(output_dir / "valid-neon-distilled.jsonl", valid_rows)

    manifest = {
        "format": "neon-distilled-v1",
        "seed": args.seed,
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "teacher_rows": len(teacher_rows),
        "train_by_source": dict(sorted(collections.Counter(row["source"] for row in train_rows).items())),
        "valid_by_source": dict(sorted(collections.Counter(row["source"] for row in valid_rows).items())),
        "train_valid_overlap": 0,
        "inputs": {
            "train": args.train_input,
            "valid": args.valid_input,
            "teacher": args.teacher_input,
        },
        "provenance": [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.provenance_input],
    }
    (output_dir / "manifest-neon-distilled.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
