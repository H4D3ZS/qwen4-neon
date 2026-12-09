#!/usr/bin/env python3
"""deep_mode — model-agnostic best-of-N with agreement selection, over a llama-server /completion endpoint.

Ported from the idea RightNow-Mini uses for its SWE-bench "deep mode": sample N completions at a non-greedy
temperature, then keep the answer the most samples agree on (not an LLM vote — plain agreement wins in their
ablations). Works on ANY model we serve (4B, 9B, Inkling) because it only needs a text endpoint.

Agreement key is pluggable:
  --mode patch   -> normalize a unified diff (strip line numbers / whitespace) and group identical patches
  --mode text    -> group on the stripped final answer / fenced code block
  --mode exact   -> group on the raw string

Usage:
  python deep_mode.py --server http://localhost:8000 --n 8 --temp 0.8 --mode patch --prompt-file task.txt
Env OPENAI-style /v1 also supported with --chat.
"""
import argparse, json, re, sys, urllib.request
from collections import Counter


def _post(url, payload, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def sample(server, prompt, temp, max_tokens, chat):
    if chat:
        out = _post(f"{server}/v1/chat/completions",
                    {"model": "local", "messages": [{"role": "user", "content": prompt}],
                     "temperature": temp, "max_tokens": max_tokens})
        return out["choices"][0]["message"]["content"]
    out = _post(f"{server}/completion",
                {"prompt": prompt, "temperature": temp, "n_predict": max_tokens, "cache_prompt": True})
    return out.get("content", "")


def norm_patch(t):
    # keep +/- body lines, drop hunk headers / index / line counts / trailing ws
    keep = []
    for ln in t.splitlines():
        if ln.startswith(("@@", "index ", "--- ", "+++ ", "diff ")):
            continue
        if ln[:1] in "+- ":
            keep.append(ln.rstrip())
    return "\n".join(keep).strip()


def norm_text(t):
    m = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", t, re.S)
    body = m[-1] if m else t
    return re.sub(r"\s+", " ", body).strip()


NORM = {"patch": norm_patch, "text": norm_text, "exact": lambda t: t.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=8192)  # agentic needs room; raise on big-VRAM
    ap.add_argument("--mode", choices=list(NORM), default="text")
    ap.add_argument("--chat", action="store_true")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt"); g.add_argument("--prompt-file")
    ap.add_argument("--show-all", action="store_true")
    a = ap.parse_args()
    prompt = a.prompt if a.prompt else open(a.prompt_file).read()

    cands = []
    for i in range(a.n):
        try:
            cands.append(sample(a.server, prompt, a.temp, a.max_tokens, a.chat))
        except Exception as e:
            print(f"[sample {i}] failed: {e}", file=sys.stderr)
    if not cands:
        sys.exit("all samples failed")

    norm = NORM[a.mode]
    groups = {}
    for c in cands:
        groups.setdefault(norm(c), []).append(c)
    counts = Counter({k: len(v) for k, v in groups.items()})
    best_key, votes = counts.most_common(1)[0]
    winner = groups[best_key][0]
    sys.stderr.write(f"deep_mode: {a.n} samples, {len(groups)} distinct, winner agreed by {votes}/{a.n}\n")
    if a.show_all:
        for k, v in counts.most_common():
            sys.stderr.write(f"  {v}x :: {k[:80]!r}\n")
    print(winner)


if __name__ == "__main__":
    main()
