#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import datetime as dt
import fnmatch
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import urllib.request
import zipfile

TEXT_SUFFIXES = {".md", ".markdown", ".rst", ".txt", ".yaml", ".yml", ".json"}
LICENSE_MARKERS = {
    "CC-BY-SA-4.0": ("Attribution-ShareAlike 4.0 International",),
    "CC0-1.0": ("CC0 1.0 Universal",),
    "MIT": ("MIT License", "Permission is hereby granted"),
    "Apache-2.0": ("Apache License", "Version 2.0, January 2004"),
    "LicenseRef-Anthropic-Proprietary": ("All rights reserved", "solely with Claude Code"),
}
EXCLUDED_PARTS = {".git", "node_modules", "vendor", "dist", "build"}


def fetch(url: str, output: Path | None = None, max_bytes: int = 256 * 1024 * 1024) -> bytes | None:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "daedalus-security-bundler"}
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=90) as response:
        size = 0
        target = output.open("wb") if output else io.BytesIO()
        with target as handle:
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError(f"download exceeds {max_bytes} bytes: {url}")
                handle.write(chunk)
            data = None if output else handle.getvalue()
        return data


def license_paths(path: str) -> bool:
    name = PurePosixPath(path).name.upper()
    return name.startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE"))


def included(path: str, patterns: list[str]) -> bool:
    candidate = PurePosixPath(path)
    if candidate.suffix.lower() not in TEXT_SUFFIXES or any(part in EXCLUDED_PARTS for part in candidate.parts):
        return False
    expanded = set(patterns)
    for pattern in patterns:
        variant = pattern
        while "**/" in variant:
            variant = variant.replace("**/", "", 1)
            expanded.add(variant)
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in expanded)


def read_text(data: bytes) -> str | None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if "\x00" in text:
        return None
    return text


def collect_source(source: dict, domains: set[str], archive_dir: Path) -> tuple[list[dict], dict]:
    repository = source["repository"]
    result = subprocess.run(
        ["git", "ls-remote", f"https://github.com/{repository}.git", f"refs/heads/{source['ref']}"],
        check=True,
        capture_output=True,
        text=True,
    )
    if not result.stdout.strip():
        raise ValueError(f"{repository}: branch not found: {source['ref']}")
    commit = result.stdout.split()[0]
    archive_path = archive_dir / f"{repository.replace('/', '-')}.zip"
    fetch(f"https://codeload.github.com/{repository}/zip/{commit}", output=archive_path)

    records = []
    license_files = {}
    nested_licenses = []
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            if member.is_dir() or member.file_size > 2 * 1024 * 1024:
                continue
            parts = PurePosixPath(member.filename).parts
            if len(parts) < 2:
                continue
            path = PurePosixPath(*parts[1:]).as_posix()
            if license_paths(path):
                text = read_text(archive.read(member))
                if text is not None:
                    license_files[path] = text
                    if "/" in path:
                        nested_licenses.append(path)
            if not included(path, source["include"]):
                continue
            text = read_text(archive.read(member))
            if text is None or not text.strip():
                continue
            digest = hashlib.sha256(text.encode()).hexdigest()
            for domain in source["domains"]:
                if domain not in domains:
                    continue
                records.append({
                    "id": digest,
                    "domain": domain,
                    "kind": "source_document",
                    "repository": repository,
                    "url": f"https://github.com/{repository}/blob/{commit}/{path}",
                    "commit": commit,
                    "path": path,
                    "license": source["license"],
                    "usage": source.get("usage", "trainable_after_review"),
                    "text": text,
                })

    license_path = source.get("license_path")
    expected_licenses = [(license_path, license_files.get(license_path, ""))] if license_path else [
        (path, text) for path, text in license_files.items() if "/" not in path
    ]
    markers = LICENSE_MARKERS[source["license"]]
    if not any(all(marker in text for marker in markers) for _, text in expected_licenses):
        location = license_path or "root"
        raise ValueError(f"{repository}: {location} license does not verify as {source['license']}")
    if not records:
        raise ValueError(f"{repository}: include patterns matched no documents")

    manifest = {
        "repository": repository,
        "commit": commit,
        "license": source["license"],
        "usage": source.get("usage", "trainable_after_review"),
        "domains": source["domains"],
        "documents": len({record["id"] for record in records}),
        "nested_license_files": sorted(nested_licenses),
        "status": "collected_requires_content_and_nested_license_review",
    }
    return records, {"manifest": manifest, "licenses": license_files}


def main() -> None:
    parser = argparse.ArgumentParser(description="Bundle licensed GitHub security documents without executing repository code")
    parser.add_argument("--sources", type=Path, default=Path(__file__).with_name("sources.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[1] / "out" / "security-source-bundle.zip")
    parser.add_argument("--domain", action="append", choices=["shared", "mobile", "web", "iot", "robotics"])
    parser.add_argument("--repository", action="append", help="Collect only this owner/name; repeatable")
    args = parser.parse_args()

    domains = set(args.domain or ["shared", "mobile", "web", "iot", "robotics"])
    selected = set(args.repository or [])
    config = json.loads(args.sources.read_text())
    sources = [source for source in config["sources"] if not selected or source["repository"] in selected]
    if selected and selected != {source["repository"] for source in sources}:
        raise SystemExit("a requested repository is absent from sources.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    documents = []
    manifests = []
    all_licenses = {}
    with tempfile.TemporaryDirectory(prefix="daedalus-security-") as temporary:
        for source in sources:
            print(f"Collecting {source['repository']}...", flush=True)
            records, result = collect_source(source, domains, Path(temporary))
            documents.extend(records)
            manifests.append(result["manifest"])
            all_licenses[source["repository"]] = result["licenses"]
            print(f"  {result['manifest']['documents']} documents at {result['manifest']['commit']}", flush=True)

    deduplicated = {}
    for record in documents:
        key = (record["domain"], record["id"])
        deduplicated.setdefault(key, record)
    documents = sorted(deduplicated.values(), key=lambda row: (row["domain"], row["repository"], row["path"]))
    trainable_documents = [record for record in documents if record["usage"] == "trainable_after_review"]
    reference_documents = [record for record in documents if record["usage"] == "reference_only"]
    counts = collections.Counter(record["domain"] for record in trainable_documents)
    reference_counts = collections.Counter(record["domain"] for record in reference_documents)
    bundle_manifest = {
        "schema_version": 1,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "source_corpus_not_sft_ready",
        "documents": len(documents),
        "domains": dict(sorted(counts.items())),
        "reference_only_domains": dict(sorted(reference_counts.items())),
        "sources": manifests,
        "usage": "Review content and nested licenses, then create verified task/answer examples before SFT. Reference-only files are retained for local research and are not training or redistribution inputs.",
    }
    temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")
    with zipfile.ZipFile(temporary_output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        bundle.writestr("manifest.json", json.dumps(bundle_manifest, indent=2) + "\n")
        for domain in sorted(counts):
            rows = [json.dumps(record, ensure_ascii=False) for record in trainable_documents if record["domain"] == domain]
            bundle.writestr(f"{domain}.documents.jsonl", "\n".join(rows) + "\n")
        for domain in sorted(reference_counts):
            rows = [json.dumps(record, ensure_ascii=False) for record in reference_documents if record["domain"] == domain]
            bundle.writestr(f"reference-only/{domain}.documents.jsonl", "\n".join(rows) + "\n")
        for repository, licenses in all_licenses.items():
            for path, text in licenses.items():
                bundle.writestr(f"licenses/{repository}/{path}", text)
    temporary_output.replace(args.output)
    print(json.dumps({"output": str(args.output), "documents": len(documents), "domains": counts}, default=dict))


if __name__ == "__main__":
    main()
