#!/usr/bin/env python3
"""Generate a distillation corpus from the Qwen4-Heretic teacher (served by llama-server) for MiMo-neon.

Reads prompts (user turns from our all-domain mix), asks the teacher to answer them with reasoning, and writes
rows in the trainer's shape (messages_json, tools_json, source, has_thinking) so train_qwen35_phone.py (mimo
preset) distills MiMo-neon on the teacher's higher-quality, uncensored answers.

Concurrent over llama-server's parallel slots. RESUMABLE + HF-checkpointed so a Colab session death loses only
minutes: on start it pulls any existing corpus from DISTILL_REPO and skips those prompts; every CKPT_EVERY new
rows it uploads the growing corpus back to DISTILL_REPO. Env:
  TEACHER_URL   default http://127.0.0.1:8000
  PROMPTS       default /content/data/train-neon-agentic.jsonl
  OUT           default /content/data/distill-mimo.jsonl
  DISTILL_REPO  HF dataset repo to checkpoint/resume (default Lord-H4D3ZS/distill-mimo-corpus)
  CKPT_EVERY    upload every N new rows (default 500)
  N_PROMPTS     cap number of prompts (default 10000)   WORKERS (default 8)
  MAX_TOKENS    default 1024
"""
from __future__ import annotations
import json, os, re, sys, threading, queue, urllib.request

URL = os.environ.get("TEACHER_URL", "http://127.0.0.1:8000")
PROMPTS = os.environ.get("PROMPTS", "/content/data/train-neon-agentic.jsonl")
OUT = os.environ.get("OUT", "/content/data/distill-mimo.jsonl")
N = int(os.environ.get("N_PROMPTS", "10000"))
WORKERS = int(os.environ.get("WORKERS", "8"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "1024"))
DISTILL_REPO = os.environ.get("DISTILL_REPO", "Lord-H4D3ZS/distill-mimo-corpus")
CKPT_EVERY = int(os.environ.get("CKPT_EVERY", "500"))
HF_TOK = open("/content/.hf_token").read().strip() if os.path.isfile("/content/.hf_token") else os.environ.get("HF_TOKEN")
REFUSAL = re.compile(r"^\s*(i can('|no)t|i'?m (sorry|unable|not able)|as an ai|i won'?t|i must decline)", re.I)
CKPT_NAME = os.path.basename(OUT)


def pkey(usr):
    return re.sub(r"\s+", " ", usr).strip()[:1500].lower()


def resume_done():
    """Pull any existing corpus from the HF dataset repo; return set of done prompt-keys + append local rows."""
    done = set()
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(DISTILL_REPO, CKPT_NAME, repo_type="dataset", token=HF_TOK)
        n = 0
        with open(p, encoding="utf-8") as h, open(OUT, "a", encoding="utf-8") as o:
            for line in h:
                line = line.strip()
                if not line:
                    continue
                try:
                    msgs = json.loads(json.loads(line)["messages_json"])
                except Exception:
                    continue
                u = next((m["content"] for m in msgs if m.get("role") == "user"), "")
                if u:
                    done.add(pkey(u)); o.write(line + "\n"); n += 1
        print(f"resumed {n} rows from {DISTILL_REPO}", flush=True)
    except Exception as e:
        print(f"no prior corpus ({str(e)[:60]}); starting fresh", flush=True)
    return done


def checkpoint():
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=HF_TOK)
        api.create_repo(DISTILL_REPO, repo_type="dataset", private=False, exist_ok=True)
        api.upload_file(path_or_fileobj=OUT, path_in_repo=CKPT_NAME, repo_id=DISTILL_REPO, repo_type="dataset")
        print(f"[ckpt] uploaded corpus to {DISTILL_REPO}", flush=True)
    except Exception as e:
        print(f"[ckpt] upload failed: {str(e)[:80]}", flush=True)


def load_prompts(done=None):
    seen, out = set(done or ()), []
    with open(PROMPTS, encoding="utf-8") as h:
        for line in h:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line); msgs = json.loads(r["messages_json"])
            except Exception:
                continue
            sys_m = next((m["content"] for m in msgs if m.get("role") == "system"), "")
            usr = next((m["content"] for m in msgs if m.get("role") == "user" and (m.get("content") or "").strip()), "")
            if not usr:
                continue
            k = re.sub(r"\s+", " ", usr).strip()[:1500].lower()
            if k in seen:
                continue
            seen.add(k)
            out.append((sys_m, usr, r.get("source", "distill")))
            if len(out) >= N:
                break
    return out


def ask(sys_m, usr):
    messages = ([{"role": "system", "content": sys_m}] if sys_m.strip() else []) + [{"role": "user", "content": usr}]
    body = json.dumps({"model": "teacher", "messages": messages, "temperature": 0.7,
                       "max_tokens": MAX_TOKENS}).encode()
    req = urllib.request.Request(f"{URL}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def main():
    done_keys = resume_done()
    prompts = load_prompts(done_keys)
    print(f"loaded {len(prompts)} NEW prompts (skipped {len(done_keys)} done); {WORKERS} workers -> {OUT}", flush=True)
    if not prompts:
        print("nothing new to generate; corpus complete.", flush=True); checkpoint(); return
    q = queue.Queue()
    for p in prompts:
        q.put(p)
    lock = threading.Lock()
    done = [0, 0]  # ok, fail
    fout = open(OUT, "a", encoding="utf-8")  # append: resume_done already wrote prior rows

    def worker():
        while True:
            try:
                sys_m, usr, src = q.get_nowait()
            except queue.Empty:
                return
            try:
                ans = ask(sys_m, usr).strip()
                if ans and not REFUSAL.match(ans) and len(ans) > 40:
                    msgs = ([{"role": "system", "content": sys_m}] if sys_m.strip() else []) + \
                           [{"role": "user", "content": usr}, {"role": "assistant", "content": ans}]
                    row = {"messages_json": json.dumps(msgs, ensure_ascii=False), "tools_json": "[]",
                           "source": f"distill:{src}", "has_thinking": False}
                    with lock:
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n"); fout.flush()
                        done[0] += 1
                        if done[0] % CKPT_EVERY == 0:
                            checkpoint()   # HF checkpoint so a session death loses <CKPT_EVERY rows
                else:
                    with lock: done[1] += 1
            except Exception as e:
                with lock: done[1] += 1
                if done[1] <= 5: print("err:", str(e)[:80], flush=True)
            n = done[0] + done[1]
            if n % 200 == 0: print(f"  {n}/{len(prompts)}  ok={done[0]} fail={done[1]}", flush=True)
            q.task_done()

    ts = [threading.Thread(target=worker) for _ in range(WORKERS)]
    for t in ts: t.start()
    for t in ts: t.join()
    fout.close()
    checkpoint()  # final upload
    print(f"DISTILL_GEN_DONE ok={done[0]} fail={done[1]} -> {OUT} (checkpointed to {DISTILL_REPO})", flush=True)


if __name__ == "__main__":
    main()
