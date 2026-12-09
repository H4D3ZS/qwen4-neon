# Frontier Bug-Hunting Program — Qwen4-neon

Goal: make our Qwen4-35B-A3B build **frontier-competitive at bug hunting** (bug bounty, CTF, vuln research,
DFIR) — not a general Opus-5.5 clone (impossible via finetune), but a *specialist system* that matches/beats
frontier on-task because it is specialized, uncensored, verification-trained, long-context, and runs over
private targets. Everything here is additive to the base plan in `qwen4-neon-plan` (memory).

## Guiding principle: measure first, train against the measurement
You cannot reach "frontier" by vibes. Phase 0 builds the eval; every later phase is judged by it.

## Phase 0 — Eval harness (build before training)
A reproducible bug-hunting benchmark, scored automatically:
- **CTF solve rate** — pwn/web/crypto/rev/forensics challenges with known flags (auto-check flag).
- **CVE reproduction** — containerized vulnerable apps; score = does the model's PoC trigger the CVE.
- **Vuln detection F1** — labeled vulnerable/safe functions (PrimeVul/DiverseVul test split); measures
  true-positive AND **false-positive rate** (the key frontier gap).
- **SWE-bench-Security** style — real repos with a known vuln + fix; score = model's patch/exploit matches.
- Deliverable: `eval/bughunt_bench.py` + a leaderboard vs. stock Qwen4, the community heretic build, and (as a
  reference ceiling) a frontier API score on the same tasks.

## Phase 1 — Comprehensive, VERIFIED data
Beyond the current 32.4k mix. Compile (local, like the offsec mix), dedup, manifest licences:
- **Vuln detection + root-cause:** BigVul, DiverseVul, PrimeVul, CVEfixes, SARD/Juliet. Include the **safe
  counterexamples** — this is what trains discrimination and cuts false positives.
- **CVE → patch → why:** commit-level fixes with explanation.
- **Exploit development:** exploit-db PoCs, Metasploit modules, pwn writeups (vuln → working PoC, step by step).
- **CTF writeups at scale:** full solves across categories (teaches multi-step exploitation reasoning).
- **Agentic tool traces:** real recon→triage→exploit→verify loops (teaches the *process*, not just answers).
- **Reasoning distillation:** generate long chain-of-thought vuln analyses over many code samples from a strong
  model; train on the traces (teaches *how to think* about a target).
- Keep general knowledge/reasoning rows so it stays smart, not a narrow idiot-savant.
Target: +15–30k verified security-reasoning rows.

## Phase 2 — Training ladder (beyond plain SFT)
1. **SFT** on the full mix (foundation: patterns, format, tool-calling, directness).
2. **Reasoning SFT** — "think then answer" long-CoT on vuln analysis (recover/boost the reasoning the
   abliteration can dent; teach deliberate exploitation reasoning).
3. **DPO / preference** — prefer *verified-correct* exploit over plausible-but-wrong. Directly trains down
   false positives. Pairs come from the Phase-0 verifier (working PoC = chosen, hallucinated = rejected).

## Phase 3 — RLVR (the real frontier unlock)
Reinforcement learning with **verifiable** rewards — how frontier agentic/code models actually got good:
- **Sandbox verifier:** DVWA, Juice Shop, containerized CVE repros, CTF challenges, fuzz targets.
- **Agentic RL loop:** model drives tools in the sandbox; **reward = a PoC that genuinely triggers the vuln /
  a correct verified finding.** Can't hallucinate a reward → false positives collapse, real exploitation is
  learned. GRPO/PPO-style.
- This is the high-compute, high-payoff phase; needs sustained GPU (A100-80GB+ / rented), not Colab bursts.

## Phase 4 — Inference system (compensates for scale — do this regardless)
The system matters as much as the weights:
- **Agentic scaffold** (mini-swe-agent style tool loop).
- **Verify-filtered best-of-N (deep-mode++):** sample many candidate exploits, **run each through the Phase-0
  verifier, keep only ones that actually fire.** This alone turns a mediocre generator into a high-precision
  finder — the single biggest practical lever, and it reuses the verifier from Phase 0/3.
- **Akashic RAG** over the target codebase + a CVE/exploit knowledge base (grounds findings, kills
  knowledge-hallucination).
- **1M context** to ingest whole repos; **spec-decode** for speed so N-sampling is affordable.

## Honest sequencing & compute reality
- **Now, on Colab L4/A100 bursts (achievable):** Phase 0 eval, Phase 1 data, Phase 2 SFT+reasoning+DPO,
  Phase 4 inference system. This alone gets a *strong, uncensored, verify-filtered* bug hunter — likely the
  biggest jump for the least pain.
- **Needs sustained compute (the frontier step):** Phase 3 RLVR. Plan rented A100-80GB time or the home box
  for the verification loop; Colab's session deaths make long RL runs impractical.
- **Where "frontier-competitive" actually comes from:** Phase 4's verify-filtered sampling + Phase 3 RLVR +
  specialization. Not from raw model size. A verified exploit from a 35B beats a confident hallucination from
  a bigger model every time — for *your* work, that's what "frontier" means.

## First concrete steps (no GPU)
1. `eval/bughunt_bench.py` — the measuring stick (Phase 0).
2. Compile the Phase-1 security-reasoning dataset (local), fold into the mix.
3. Design the sandbox verifier (shared by Phase 0 eval, Phase 3 RLVR, Phase 4 filtering) — the keystone piece.
