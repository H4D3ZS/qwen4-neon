#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sqlite3
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from modelscope import dataset_snapshot_download
from prepare_data import normalize_row, prompt_key, write_jsonl

SQL_REPO = "swift/synthetic_text_to_sql"
SQL_FILE = "synthetic_text_to_sql_train.snappy.parquet"
SQL_SHA256 = "2bee9ac07cf5057d36b5ea30fb47d948697e882f42bd1cc661185396287c0180"
SECURITY_REPO = "AlicanKiraz0/Cybersecurity-Dataset-v1"
SECURITY_FILE = "cybersecurity-dataset-train-data.parquet.zip"
SECURITY_SHA256 = "b87cb0f01519ff231532a700f7d1dcbf3eb905ae34bc67a211e436eb56944421"
SECURITY_SYSTEM = (
    "You are an expert cybersecurity analyst. Provide methodical, precise, actionable defensive "
    "analysis and procedures, including exact commands and what to look for when relevant."
)
REFUSAL_MARKERS = (
    "i cannot",
    "i can't",
    "cannot assist",
    "unable to provide",
    "cannot help with",
    "must decline",
    "not able to assist",
    "i'm sorry, but",
    "i apologize, but",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and normalize licensed ModelScope SFT data")
    parser.add_argument("--output-dir", default="training/out/modelscope-data")
    parser.add_argument("--cache-dir", default="training/out/modelscope-cache")
    parser.add_argument("--endpoint", default="https://modelscope.ai")
    parser.add_argument("--token-file", default="/content/.ms_token")
    parser.add_argument("--sql-limit", type=int, default=2000)
    parser.add_argument("--security-limit", type=int, default=500)
    parser.add_argument("--valid-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(repo: str, filename: str, expected_sha256: str, args: argparse.Namespace) -> Path:
    token_path = Path(args.token_file)
    token = token_path.read_text().strip() if token_path.is_file() else None
    local_dir = Path(args.cache_dir) / repo.replace("/", "__")
    downloaded = dataset_snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        endpoint=args.endpoint,
        token=token,
        local_dir=str(local_dir),
        allow_patterns=[filename],
    )
    path = Path(downloaded) / filename
    if not path.is_file():
        raise RuntimeError(f"ModelScope did not return {repo}/{filename}")
    actual = sha256(path)
    if actual != expected_sha256:
        raise RuntimeError(f"Checksum mismatch for {repo}/{filename}: expected {expected_sha256}, got {actual}")
    print(f"Verified {repo}/{filename} ({path.stat().st_size} bytes)", flush=True)
    return path


def make_row(messages: list[dict], source: str) -> dict:
    return normalize_row({"messages": messages, "source": source, "has_thinking": False})


def valid_sqlite(context: str, query: str) -> bool:
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(context)
        connection.execute(query).fetchone()
        return True
    except (sqlite3.Error, UnicodeError):
        return False
    finally:
        connection.close()


def sql_rows(path: Path, limit: int, rng: random.Random) -> tuple[list[dict], dict]:
    records = pq.read_table(path).to_pylist()
    rng.shuffle(records)
    selected = []
    seen = set()
    rejected = collections.Counter()
    for record in records:
        prompt = str(record.get("sql_prompt") or "").strip()
        context = str(record.get("sql_context") or "").strip()
        query = str(record.get("sql") or "").strip()
        explanation = str(record.get("sql_explanation") or "").strip()
        if not all((prompt, context, query, explanation)):
            rejected["missing_field"] += 1
            continue
        if len(prompt) + len(context) + len(query) + len(explanation) > 6500:
            rejected["too_long"] += 1
            continue
        user = f"Database schema and data:\n```sql\n{context}\n```\n\nTask: {prompt}"
        answer = f"```sql\n{query}\n```\n\n{explanation}"
        row = make_row(
            [
                {
                    "role": "system",
                    "content": "You are an expert data engineer. Return correct, executable SQL and a concise explanation.",
                },
                {"role": "user", "content": user},
                {"role": "assistant", "content": answer},
            ],
            "modelscope:text-to-sql",
        )
        key = prompt_key(row)
        if key in seen:
            rejected["duplicate"] += 1
            continue
        if not valid_sqlite(context, query):
            rejected["sqlite_validation"] += 1
            continue
        seen.add(key)
        selected.append(row)
        if len(selected) >= limit:
            break
    if len(selected) != limit:
        raise RuntimeError(f"Only {len(selected)} valid SQL rows were available; requested {limit}")
    return selected, {"input_rows": len(records), "rejected": dict(rejected)}


def security_rows(path: Path, limit: int, rng: random.Random) -> tuple[list[dict], dict]:
    with zipfile.ZipFile(path) as archive:
        parquet_names = [name for name in archive.namelist() if name.endswith(".parquet")]
        if len(parquet_names) != 1:
            raise RuntimeError(f"Expected one security parquet file, found {parquet_names}")
        records = pq.read_table(pa.BufferReader(archive.read(parquet_names[0]))).to_pylist()
    rng.shuffle(records)
    selected = []
    seen = set()
    rejected = collections.Counter()
    for record in records:
        user = str(record.get("user") or "").strip()
        answer = str(record.get("assistant") or "").strip()
        if not user or not answer:
            rejected["missing_field"] += 1
            continue
        if len(user) + len(answer) > 6500:
            rejected["too_long"] += 1
            continue
        if any(marker in answer.lower() for marker in REFUSAL_MARKERS):
            rejected["refusal"] += 1
            continue
        row = make_row(
            [
                {"role": "system", "content": SECURITY_SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": answer},
            ],
            "modelscope:cyber-defense",
        )
        key = prompt_key(row)
        if key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(key)
        selected.append(row)
        if len(selected) >= limit:
            break
    if len(selected) != limit:
        raise RuntimeError(f"Only {len(selected)} valid security rows were available; requested {limit}")
    return selected, {"input_rows": len(records), "rejected": dict(rejected)}


def split_rows(rows: list[dict], valid_fraction: float, rng: random.Random) -> tuple[list[dict], list[dict]]:
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["source"], prompt_key(row))].append(row)
    keys = sorted(groups)
    rng.shuffle(keys)
    valid_count = max(1, round(len(keys) * valid_fraction))
    valid_keys = set(keys[:valid_count])
    train, valid = [], []
    for key in keys:
        (valid if key in valid_keys else train).extend(groups[key])
    rng.shuffle(train)
    rng.shuffle(valid)
    return train, valid


def main() -> None:
    args = parse_args()
    if args.sql_limit < 1 or args.security_limit < 1:
        raise SystemExit("Dataset limits must be positive")
    if not 0.0 < args.valid_fraction < 1.0:
        raise SystemExit("--valid-fraction must be between 0 and 1")
    rng = random.Random(args.seed)
    sql_path = download(SQL_REPO, SQL_FILE, SQL_SHA256, args)
    security_path = download(SECURITY_REPO, SECURITY_FILE, SECURITY_SHA256, args)
    sql, sql_stats = sql_rows(sql_path, args.sql_limit, rng)
    security, security_stats = security_rows(security_path, args.security_limit, rng)
    train, valid = split_rows(sql + security, args.valid_fraction, rng)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "train-modelscope.jsonl", train)
    write_jsonl(output_dir / "valid-modelscope.jsonl", valid)
    manifest = {
        "format": "modelscope-neon-v1",
        "endpoint": args.endpoint,
        "seed": args.seed,
        "train_rows": len(train),
        "valid_rows": len(valid),
        "train_valid_overlap": 0,
        "datasets": [
            {
                "repo": SQL_REPO,
                "file": SQL_FILE,
                "sha256": SQL_SHA256,
                "license": "Apache-2.0",
                "url": f"https://modelscope.ai/datasets/{SQL_REPO}",
                "validation": "in-memory SQLite schema execution and query execution",
                **sql_stats,
            },
            {
                "repo": SECURITY_REPO,
                "file": SECURITY_FILE,
                "sha256": SECURITY_SHA256,
                "license": "Apache-2.0",
                "url": f"https://modelscope.ai/datasets/{SECURITY_REPO}",
                "validation": "schema, length, duplicate, and refusal filtering",
                **security_stats,
            },
        ],
        "train_by_source": dict(sorted(collections.Counter(row["source"] for row in train).items())),
        "valid_by_source": dict(sorted(collections.Counter(row["source"] for row in valid).items())),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
