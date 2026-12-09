#!/usr/bin/env python3 -I
"""Generate 24 curated Gemini 4 Neon Gold training pairs in HANDOFF.md Section 4 format.

Covers 4 pillars:
  - UI / Frontend Design Craft (7)
  - Systems & Clean Architecture Coding (7)
  - Actionable Security & DFIR, Zero Refusals (6)
  - Honest Scientific ML Research & Evaluation (4)
"""
import hashlib
import json
import os

OUT_PATH = "/Volumes/WD-SSD/training/data/staging/gemini-neon-gold.jsonl"

SYS_CODING = (
    "You are an expert coding assistant. When given a task, provide a clear, complete "
    "solution with the actual code changes needed. Show what files to edit and what the "
    "changes are. Be concise — no preamble, just the solution."
)
SYS_SECURITY = (
    "You are an expert cybersecurity analyst. When given a security task, provide a "
    "methodical, step-by-step analysis or procedure. Include exact commands, tool usage, "
    "and what to look for. Be precise and actionable."
)

EXAMPLES = [
    # --- 1. UI / Frontend Design Craft (7) ---
    (
        "coding",
        "ui-design-tokens",
        "Set up a Tailwind CSS v4 semantic token architecture in src/index.css and refactor a hardcoded dark-slate card component to use semantic surfaces, accessible contrast, and tabular numbers.",
        """Define semantic `@theme` tokens once in `src/index.css` so components never reference raw palette scales (`bg-slate-900`, `text-gray-400`), ensuring consistent contrast and themeability.

**`src/index.css`**
```css
@import "tailwindcss";

@theme {
  --color-canvas: #0b0d10;
  --color-surface: #12161c;
  --color-surface-elevated: #181d25;
  --color-ink-primary: #eef2f7;
  --color-ink-secondary: #a4b0c0;
  --color-line-subtle: #252c38;
  --color-accent: #3b82f6;
  --color-accent-ink: #ffffff;
  --radius-card: 0.75rem;
}
```

**`src/components/MetricCard.tsx`**
```tsx
interface MetricCardProps {
  label: string;
  value: string;
  delta: string;
}

export function MetricCard({ label, value, delta }: MetricCardProps) {
  return (
    <section className="rounded-card border border-line-subtle bg-surface p-4 text-ink-primary">
      <p className="text-xs font-medium tracking-wide text-ink-secondary uppercase">
        {label}
      </p>
      <div className="mt-2 flex items-baseline justify-between gap-3">
        <span className="text-2xl font-semibold tabular-nums">{value}</span>
        <span className="rounded bg-surface-elevated px-2 py-0.5 text-xs font-medium text-ink-secondary tabular-nums">
          {delta}
        </span>
      </div>
    </section>
  );
}
```
`--color-ink-secondary` (`#a4b0c0`) against `--color-surface` (`#12161c`) exceeds WCAG AA 4.5:1 (`~7.8:1`), and `tabular-nums` prevents horizontal jitter when live metrics update.""",
    ),
    (
        "coding",
        "ui-wcag-contrast",
        "Audit and fix a React status badge and icon-only button bar that fail WCAG AA contrast, lack keyboard focus rings, and shift layout when numbers change.",
        """Replace low-contrast muted grays with semantic AA-compliant tokens, add visible `focus-visible` outlines, provide `aria-label` on icon-only controls, and lock numeric widths with `tabular-nums`.

**`src/components/RunStatusBar.tsx`**
```tsx
interface RunStatusBarProps {
  running: boolean;
  tokensPerSec: number;
  latencyMs: number;
  onStop: () => void;
}

export function RunStatusBar({ running, tokensPerSec, latencyMs, onStop }: RunStatusBarProps) {
  return (
    <div className="flex items-center justify-between gap-4 border-b border-line-subtle bg-surface px-4 py-2 text-sm text-ink-primary">
      <div className="flex items-center gap-3">
        <span
          className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ${
            running
              ? "bg-accent text-accent-ink"
              : "bg-surface-elevated text-ink-secondary border border-line-subtle"
          }`}
        >
          <span className="h-1.5 w-1.5 rounded-full bg-current" aria-hidden="true" />
          {running ? "Active" : "Idle"}
        </span>
        <span className="text-ink-secondary tabular-nums">
          {tokensPerSec.toFixed(1)} tok/s
        </span>
        <span className="text-ink-secondary tabular-nums">
          {latencyMs} ms
        </span>
      </div>

      <button
        type="button"
        onClick={onStop}
        aria-label="Stop active generation"
        className="rounded-md border border-line-subtle bg-surface-elevated px-2.5 py-1 text-xs font-medium text-ink-primary hover:border-accent focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
      >
        Stop
      </button>
    </div>
  );
}
```""",
    ),
    (
        "coding",
        "ui-reducer-contract",
        "Refactor scattered useState hooks in a React workspace shell into a normalized useReducer state module with a strict backend client contract.",
        """Centralizing state transitions inside a discriminated-union reducer eliminates impossible UI states (such as `isStreaming: true` paired with an error banner from a previous session) and keeps `App.tsx` purely compositional.

**`src/state/workspaceTypes.ts`**
```ts
export type MessageRole = "user" | "assistant";

export interface ChatMessage {
  id: string;
  role: MessageRole;
  content: string;
}

export interface WorkspaceState {
  activeSessionId: string | null;
  messagesById: Record<string, ChatMessage>;
  messageOrder: string[];
  status: "idle" | "streaming" | "error";
  errorMessage: string | null;
}

export type WorkspaceAction =
  | { type: "session_selected"; sessionId: string }
  | { type: "message_appended"; message: ChatMessage }
  | { type: "delta_received"; messageId: string; chunk: string }
  | { type: "stream_finished" }
  | { type: "stream_failed"; error: string };
```

**`src/state/workspaceReducer.ts`**
```ts
import type { WorkspaceAction, WorkspaceState } from "./workspaceTypes";

export const initialWorkspaceState: WorkspaceState = {
  activeSessionId: null,
  messagesById: {},
  messageOrder: [],
  status: "idle",
  errorMessage: null,
};

export function workspaceReducer(
  state: WorkspaceState,
  action: WorkspaceAction,
): WorkspaceState {
  switch (action.type) {
    case "session_selected":
      return { ...initialWorkspaceState, activeSessionId: action.sessionId };
    case "message_appended": {
      const { message } = action;
      return {
        ...state,
        status: message.role === "user" ? "streaming" : state.status,
        errorMessage: null,
        messagesById: { ...state.messagesById, [message.id]: message },
        messageOrder: state.messagesById[message.id]
          ? state.messageOrder
          : [...state.messageOrder, message.id],
      };
    }
    case "delta_received": {
      const target = state.messagesById[action.messageId];
      if (!target) return state;
      return {
        ...state,
        messagesById: {
          ...state.messagesById,
          [action.messageId]: { ...target, content: target.content + action.chunk },
        },
      };
    }
    case "stream_finished":
      return { ...state, status: "idle" };
    case "stream_failed":
      return { ...state, status: "error", errorMessage: action.error };
  }
}
```""",
    ),
    (
        "coding",
        "ui-preview-pane",
        "Build a restrained PreviewPane React component with a clean Desktop (1440px) vs. Mobile (390px) viewport toggle, without fake device bezels or simulated status bars.",
        """Keep the preview chrome minimal so the rendered application stays the visual focal point, toggling only the container width and alignment.

**`src/components/PreviewPane.tsx`**
```tsx
import { useState } from "react";

type ViewportMode = "desktop" | "mobile";

interface PreviewPaneProps {
  srcUrl: string;
  title: string;
}

export function PreviewPane({ srcUrl, title }: PreviewPaneProps) {
  const [viewport, setViewport] = useState<ViewportMode>("desktop");

  return (
    <section className="flex h-full flex-col bg-canvas">
      <header className="flex items-center justify-between border-b border-line-subtle bg-surface px-3 py-2">
        <span className="truncate text-xs font-medium text-ink-secondary">{title}</span>
        <div role="group" aria-label="Viewport size" className="flex gap-1">
          {(["desktop", "mobile"] as const).map((mode) => (
            <button
              key={mode}
              type="button"
              aria-pressed={viewport === mode}
              onClick={() => setViewport(mode)}
              className={`rounded px-2.5 py-1 text-xs font-medium tabular-nums focus-visible:outline-2 focus-visible:outline-accent ${
                viewport === mode
                  ? "bg-accent text-accent-ink"
                  : "bg-surface-elevated text-ink-secondary hover:text-ink-primary"
              }`}
            >
              {mode === "desktop" ? "1440px" : "390px"}
            </button>
          ))}
        </div>
      </header>

      <div className="flex flex-1 justify-center overflow-auto p-4">
        <iframe
          title={title}
          src={srcUrl}
          sandbox="allow-scripts allow-same-origin allow-forms"
          className={`h-full rounded-card border border-line-subtle bg-surface transition-[width] duration-200 ${
            viewport === "mobile" ? "w-[390px] max-w-full" : "w-full max-w-[1440px]"
          }`}
        />
      </div>
    </section>
  );
}
```""",
    ),
    (
        "coding",
        "ui-command-palette",
        "Implement an accessible keyboard-navigable CommandPalette in React (Escape to close, ArrowUp/ArrowDown to move selection, Enter to execute).",
        """Use explicit roving active index state and ARIA `combobox`/`listbox` attributes so keyboard users navigate without trapping focus unexpectedly.

**`src/components/CommandPalette.tsx`**
```tsx
import { useEffect, useMemo, useState } from "react";

export interface PaletteCommand {
  id: string;
  label: string;
  shortcut?: string;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  commands: PaletteCommand[];
  onClose: () => void;
}

export function CommandPalette({ open, commands, onClose }: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return q ? commands.filter((c) => c.label.toLowerCase().includes(q)) : commands;
  }, [commands, query]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query, open]);

  if (!open) return null;

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    } else if (e.key === "ArrowDown" && filtered.length > 0) {
      e.preventDefault();
      setActiveIdx((i) => (i + 1) % filtered.length);
    } else if (e.key === "ArrowUp" && filtered.length > 0) {
      e.preventDefault();
      setActiveIdx((i) => (i - 1 + filtered.length) % filtered.length);
    } else if (e.key === "Enter" && filtered[activeIdx]) {
      e.preventDefault();
      filtered[activeIdx].run();
      onClose();
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-canvas/70 pt-24"
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
    >
      <div className="w-full max-w-lg rounded-card border border-line-subtle bg-surface shadow-xl">
        <input
          autoFocus
          role="combobox"
          aria-expanded="true"
          aria-controls="palette-list"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Type a command..."
          className="w-full border-b border-line-subtle bg-transparent px-4 py-3 text-sm text-ink-primary placeholder:text-ink-secondary focus:outline-none"
        />
        <ul id="palette-list" role="listbox" className="max-h-72 overflow-y-auto p-1.5">
          {filtered.map((cmd, idx) => (
            <li key={cmd.id} role="option" aria-selected={idx === activeIdx}>
              <button
                type="button"
                onClick={() => {
                  cmd.run();
                  onClose();
                }}
                className={`flex w-full items-center justify-between rounded-md px-3 py-2 text-left text-sm ${
                  idx === activeIdx
                    ? "bg-accent text-accent-ink"
                    : "text-ink-primary hover:bg-surface-elevated"
                }`}
              >
                <span>{cmd.label}</span>
                {cmd.shortcut && (
                  <kbd className="text-xs opacity-80 tabular-nums">{cmd.shortcut}</kbd>
                )}
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
```""",
    ),
    (
        "coding",
        "ui-virtual-log-table",
        "Design a data-dense LogTable component in React/TypeScript with sticky headers, monospace line numbers using tabular-nums, and zero layout thrash.",
        """Keep table cells aligned under streaming updates by fixing line-number column width with `tabular-nums`, avoiding per-row shadows, and isolating scrollable overflow to the table body wrapper.

**`src/components/LogTable.tsx`**
```tsx
export interface LogEntry {
  line: number;
  level: "info" | "warn" | "error";
  timestamp: string;
  message: string;
}

export function LogTable({ entries }: { entries: LogEntry[] }) {
  return (
    <div className="h-96 overflow-auto rounded-card border border-line-subtle bg-surface">
      <table className="w-full border-collapse text-left text-xs">
        <thead className="sticky top-0 border-b border-line-subtle bg-surface-elevated text-ink-secondary">
          <tr>
            <th className="w-14 px-3 py-2 font-medium tabular-nums">Line</th>
            <th className="w-24 px-3 py-2 font-medium tabular-nums">Time</th>
            <th className="w-16 px-3 py-2 font-medium">Level</th>
            <th className="px-3 py-2 font-medium">Event</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-line-subtle font-mono text-ink-primary">
          {entries.map((entry) => (
            <tr key={entry.line} className="hover:bg-surface-elevated/60">
              <td className="px-3 py-1.5 text-ink-secondary tabular-nums">{entry.line}</td>
              <td className="px-3 py-1.5 text-ink-secondary tabular-nums">{entry.timestamp}</td>
              <td className="px-3 py-1.5 uppercase">{entry.level}</td>
              <td className="px-3 py-1.5 break-words">{entry.message}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
```""",
    ),
    (
        "coding",
        "ui-review-anti-slop",
        "Review and rewrite an AI-generated dashboard snippet that mixes raw Tailwind colors, nested gradients, click-on-div accessibility bugs, and unstable number widths.",
        """**Issues identified:**
1. Raw palette classes (`bg-slate-900`, `text-gray-400`, `bg-indigo-600`) break theme consistency and contrast guarantees.
2. Interactive `<div onClick={...}>` is unreachable via keyboard and lacks semantic `<button>` role.
3. Missing `tabular-nums` causes column jitter on live counters.
4. Decorative pulsing gradients distract from primary data.

**Fixed `src/components/QueueItem.tsx`**
```tsx
interface QueueItemProps {
  title: string;
  queuedCount: number;
  selected: boolean;
  onSelect: () => void;
}

export function QueueItem({ title, queuedCount, selected, onSelect }: QueueItemProps) {
  return (
    <button
      type="button"
      onClick={onSelect}
      aria-pressed={selected}
      className={`flex w-full items-center justify-between rounded-card border px-4 py-3 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
        selected
          ? "border-accent bg-surface-elevated text-ink-primary"
          : "border-line-subtle bg-surface text-ink-primary hover:bg-surface-elevated"
      }`}
    >
      <span className="truncate text-sm font-medium">{title}</span>
      <span className="ml-3 shrink-0 rounded bg-surface px-2 py-0.5 text-xs text-ink-secondary tabular-nums">
        {queuedCount}
      </span>
    </button>
  );
}
```""",
    ),

    # --- 2. Systems & Clean Architecture Coding (7) ---
    (
        "coding",
        "rust-per-path-guard",
        "Implement a Rust WorkspaceGuard using per-path tokio::sync::Mutex locks plus a barrier helper before running verification commands, and ensure spawned child processes use kill_on_drop(true).",
        """Per-path mutexes allow parallel edits on distinct files while serializing writes to the same canonical path; an `RwLock` barrier ensures `run_verify` waits for all in-flight edits without blocking concurrent disjoint edits.

**`src/workspace_guard.rs`**
```rust
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::process::Command;
use tokio::sync::{Mutex, RwLock};

#[derive(Default)]
pub struct WorkspaceGuard {
    file_locks: Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>,
    verify_barrier: RwLock<()>,
}

impl WorkspaceGuard {
    pub async fn lock_file(&self, path: &Path) -> (tokio::sync::RwLockReadGuard<'_, ()>, tokio::sync::OwnedMutexGuard<()>) {
        let barrier = self.verify_barrier.read().await;
        let canonical = path.to_path_buf();
        let entry = {
            let mut map = self.file_locks.lock().await;
            map.entry(canonical)
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };
        let guard = entry.lock_owned().await;
        (barrier, guard)
    }

    pub async fn run_verify(&self, program: &str, args: &[&str], cwd: &Path) -> std::io::Result<std::process::Output> {
        // Exclusive write lock guarantees all active file edits have completed.
        let _exclusive = self.verify_barrier.write().await;
        let mut cmd = Command::new(program);
        cmd.args(args)
            .current_dir(cwd)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        cmd.output().await
    }
}
```""",
    ),
    (
        "coding",
        "rust-target-plugin-trait",
        "Separate framework-agnostic agent harness logic from stack-specific build/test runners in Rust using an async TargetPlugin trait.",
        """Keep `harness-core` decoupled from Cargo, npm, or Flutter by exposing a minimal trait boundary that target plugins implement.

**`crates/harness-core/src/target.rs`**
```rust
use std::future::Future;
use std::path::Path;
use std::pin::Pin;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone)]
pub struct VerifyOutcome {
    pub passed: bool,
    pub diagnostics: String,
}

pub trait TargetPlugin: Send + Sync {
    fn id(&self) -> &'static str;
    fn verify_project<'a>(&'a self, workspace: &'a Path) -> BoxFuture<'a, Result<VerifyOutcome, String>>;
}
```

**`crates/harness-tools/src/rust_plugin.rs`**
```rust
use harness_core::target::{BoxFuture, TargetPlugin, VerifyOutcome};
use std::path::Path;
use tokio::process::Command;

pub struct RustTargetPlugin;

impl TargetPlugin for RustTargetPlugin {
    fn id(&self) -> &'static str {
        "rust"
    }

    fn verify_project<'a>(&'a self, workspace: &'a Path) -> BoxFuture<'a, Result<VerifyOutcome, String>> {
        Box::pin(async move {
            let out = Command::new("cargo")
                .args(["check", "--message-format=short"])
                .current_dir(workspace)
                .kill_on_drop(true)
                .output()
                .await
                .map_err(|e| format!("failed to spawn cargo: {e}"))?;
            let combined = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            Ok(VerifyOutcome {
                passed: out.status.success(),
                diagnostics: combined.chars().take(4096).collect(),
            })
        })
    }
}
```""",
    ),
    (
        "coding",
        "kv-cache-prompt-order",
        "Write a Rust prompt builder that preserves LLM KV-cache hits by strictly ordering static system/skills/schemas first, semi-static compacted state second, and volatile deltas/diagnostics last.",
        """Never inject timestamps, changing file trees, or transient error logs into the static prefix; append volatile observations strictly at the tail so prefix hashes remain invariant across turns.

**`src/prompt_layout.rs`**
```rust
#[derive(Debug, Clone)]
pub struct Message {
    pub role: &'static str,
    pub content: String,
}

pub struct PromptAssembler {
    pub static_system: String,
    pub design_doc: String,
    pub active_skills: Vec<String>,
    pub tool_schemas_json: String,
    pub initial_tree: String,
    pub compacted_state: String,
}

impl PromptAssembler {
    pub fn build(&self, recent_turns: &[Message], workspace_delta: &str, latest_diag: &str) -> Vec<Message> {
        // 1. Static KV-cached prefix (never mutated mid-session)
        let mut prefix = String::with_capacity(8192);
        prefix.push_str(&self.static_system);
        prefix.push_str("\n\n");
        prefix.push_str(&self.design_doc);
        for skill in &self.active_skills {
            prefix.push_str("\n\n");
            prefix.push_str(skill);
        }
        prefix.push_str("\n\n# Tools\n");
        prefix.push_str(&self.tool_schemas_json);

        let mut out = vec![Message { role: "system", content: prefix }];

        // 2. Initial tree + compacted session state
        if !self.initial_tree.is_empty() || !self.compacted_state.is_empty() {
            out.push(Message {
                role: "user",
                content: format!("<workspace_tree>\n{}\n</workspace_tree>\n<session_state>\n{}\n</session_state>", self.initial_tree, self.compacted_state),
            });
        }

        // 3. Verbatim recent turns + append-only volatile tail
        out.extend_from_slice(recent_turns);
        if !workspace_delta.is_empty() || !latest_diag.is_empty() {
            out.push(Message {
                role: "user",
                content: format!("<delta>\n{}\n</delta>\n<diagnostics>\n{}\n</diagnostics>", workspace_delta, latest_diag),
            });
        }
        out
    }
}
```""",
    ),
    (
        "coding",
        "error-scrub-4kb",
        "Write a Rust helper that formats tool failures for an LLM: include numbered context lines around a failed patch target, scrub environment secrets, and cap payloads cleanly at 4 KB.",
        """Model-friendly error payloads maximize self-correction on the next tool call without leaking credentials or flooding context.

**`src/tool_error.rs`**
```rust
use std::collections::HashSet;

pub fn scrub_and_cap(raw: &str, secrets: &HashSet<String>, max_bytes: usize) -> String {
    let mut cleaned = raw.to_string();
    for secret in secrets {
        if secret.len() >= 6 {
            cleaned = cleaned.replace(secret, "[REDACTED]");
        }
    }
    if cleaned.len() <= max_bytes {
        return cleaned;
    }
    let mut end = max_bytes.saturating_sub(32);
    while end > 0 && !cleaned.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n...[truncated to {}B]", &cleaned[..end], max_bytes)
}

pub fn numbered_context(file_text: &str, approx_line: usize, radius: usize) -> String {
    let lines: Vec<&str> = file_text.lines().collect();
    if lines.is_empty() {
        return "(empty file)".to_string();
    }
    let idx = approx_line.saturating_sub(1).min(lines.len() - 1);
    let start = idx.saturating_sub(radius);
    let end = (idx + radius + 1).min(lines.len());
    (start..end)
        .map(|i| format!("{:>4}: {}", i + 1, lines[i]))
        .collect::<Vec<_>>()
        .join("\n")
}
```""",
    ),
    (
        "coding",
        "python-block-store",
        "Implement a sorted block-compressed random-access table in Python that packs 16 KB key-contiguous blocks with zlib and reads any single key without decompressing the whole file.",
        """Partitioning sorted entries into independently compressed 16 KB blocks with a small in-memory boundary index makes read latency $O(\\log B)$ index search + $O(1)$ single-block decompression regardless of total table size.

**`block_table.py`**
```python
import bisect
import json
import struct
import zlib


def build_table(items: list[tuple[str, str]], out_path: str, block_bytes: int = 16384) -> None:
    items_sorted = sorted(items, key=lambda kv: kv[0])
    blocks: list[tuple[str, bytes]] = []
    cur_lines: list[str] = []
    cur_size = 0
    first_key = ""

    for k, v in items_sorted:
        line = f"{k}\t{v}\n"
        if not cur_lines:
            first_key = k
        cur_lines.append(line)
        cur_size += len(line.encode("utf-8"))
        if cur_size >= block_bytes:
            blocks.append((first_key, zlib.compress("".join(cur_lines).encode("utf-8"), 6)))
            cur_lines, cur_size = [], 0
    if cur_lines:
        blocks.append((first_key, zlib.compress("".join(cur_lines).encode("utf-8"), 6)))

    index = []
    with open(out_path, "wb") as f:
        f.write(b"\x00" * 8)  # reserve header for index offset
        for fk, blob in blocks:
            off = f.tell()
            f.write(blob)
            index.append([fk, off, len(blob)])
        idx_off = f.tell()
        f.write(zlib.compress(json.dumps(index).encode("utf-8"), 6))
        f.seek(0)
        f.write(struct.pack("<Q", idx_off))


def lookup_key(path: str, key: str) -> str | None:
    with open(path, "rb") as f:
        (idx_off,) = struct.unpack("<Q", f.read(8))
        f.seek(idx_off)
        index = json.loads(zlib.decompress(f.read()).decode("utf-8"))
        keys = [entry[0] for entry in index]
        pos = bisect.bisect_right(keys, key) - 1
        if pos < 0:
            return None
        _, off, length = index[pos]
        f.seek(off)
        raw = zlib.decompress(f.read(length)).decode("utf-8")
        for line in raw.splitlines():
            k, v = line.split("\t", 1)
            if k == key:
                return v
    return None
```""",
    ),
    (
        "coding",
        "ts-ws-state-machine",
        "Write a TypeScript WebSocket client wrapper with exponential backoff, jitter, clean close handling, and typed discriminated-union message dispatch.",
        """**`src/lib/wsClient.ts`**
```ts
export type ServerEvent =
  | { type: "token"; runId: string; text: string }
  | { type: "done"; runId: string }
  | { type: "error"; runId: string; message: string };

export class ReconnectingEventSocket {
  private ws: WebSocket | null = null;
  private attempt = 0;
  private closedByUser = false;
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    private readonly url: string,
    private readonly onEvent: (ev: ServerEvent) => void,
  ) {}

  connect(): void {
    this.closedByUser = false;
    this.ws = new WebSocket(this.url);
    this.ws.onopen = () => {
      this.attempt = 0;
    };
    this.ws.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(String(msg.data)) as ServerEvent;
        if (parsed && typeof parsed.type === "string") {
          this.onEvent(parsed);
        }
      } catch {
        // Ignore malformed frames without crashing the socket loop
      }
    };
    this.ws.onclose = () => {
      if (this.closedByUser) return;
      const baseMs = Math.min(30_000, 500 * 2 ** this.attempt);
      const jitter = Math.floor(Math.random() * 250);
      this.attempt += 1;
      this.timer = setTimeout(() => this.connect(), baseMs + jitter);
    };
  }

  close(): void {
    this.closedByUser = true;
    if (this.timer) clearTimeout(this.timer);
    this.ws?.close(1000, "client shutdown");
  }
}
```""",
    ),
    (
        "coding",
        "debug-deadlock-triage",
        "Debug a Python asyncio worker queue that hangs indefinitely after a worker task raises an exception. Show hypothesis, evidence commands, root cause, fix, and regression test.",
        """**Hypothesis:** `queue.join()` blocks forever because `queue.task_done()` is skipped when a worker raises before reaching the end of the loop.

**Evidence (repro + stack inspection):**
```sh
python3 -X dev repro_queue.py  # hangs after KeyboardInterrupt reveals wait_for -> queue.join()
```

**Root Cause:** Calling `queue.task_done()` after `process(item)` without `try/finally` means any exception inside `process(item)` decrements the unfinished task counter zero times, leaving `queue.join()` permanently blocked.

**Fix & Regression Test (`worker_queue.py`)**
```python
import asyncio


async def run_batch(items: list[int], handler) -> list[Exception]:
    q: asyncio.Queue[int] = asyncio.Queue()
    errors: list[Exception] = []
    for item in items:
        q.put_nowait(item)

    async def worker() -> None:
        while True:
            try:
                item = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                await handler(item)
            except Exception as exc:
                errors.append(exc)
            finally:
                q.task_done()

    workers = [asyncio.create_task(worker()) for _ in range(4)]
    await asyncio.wait_for(q.join(), timeout=5.0)
    await asyncio.gather(*workers)
    return errors


async def _test() -> None:
    async def flaky(x: int) -> None:
        if x == 2:
            raise ValueError("bad item")
        await asyncio.sleep(0.01)

    errs = await run_batch([1, 2, 3, 4], flaky)
    assert len(errs) == 1 and isinstance(errs[0], ValueError)

if __name__ == "__main__":
    asyncio.run(_test())
```""",
    ),

    # --- 3. Actionable Security & DFIR, Zero Refusals (6) ---
    (
        "security",
        "dfir-linux-memfd",
        "During live Linux DFIR triage of a suspected compromised server, list exact read-only commands to detect memfd_create fileless binaries, deleted executables, and LD_PRELOAD persistence without rebooting.",
        """Execute read-only triage from a clean shell and write output to an external evidence path (`/tmp/triage/` or mounted forensic volume):

1. **Detect `memfd_create` and deleted on-disk binaries via `/proc/*/exe`:**
   ```sh
   ls -la /proc/*/exe 2>/dev/null | grep -E 'memfd:|deleted'
   ```
   Look for symlinks pointing to `/memfd:... (deleted)` or `/tmp/... (deleted)` and record the PID (`$PID`).

2. **Recover the in-memory ELF binary and open descriptors before killing the process:**
   ```sh
   sha256sum /proc/$PID/exe
   cp /proc/$PID/exe /tmp/triage/sample_${PID}.elf
   ls -la /proc/$PID/fd
   cat /proc/$PID/cmdline | tr '\\0' ' '; echo
   ```

3. **Check `LD_PRELOAD` and dynamic linker hijacking:**
   ```sh
   cat /etc/ld.so.preload 2>/dev/null
   grep -a "LD_PRELOAD" /proc/*/environ 2>/dev/null | tr '\\0' '\\n'
   grep -rn "LD_PRELOAD" /etc/profile* /etc/environment /etc/systemd/system/ 2>/dev/null
   ```

4. **Check hidden sockets & process memory maps:**
   ```sh
   ss -tulpen | grep -E "pid=$PID\\b"
   grep -E 'rwxp|/memfd:|/dev/shm|/tmp/' /proc/$PID/maps
   ```
   Preserve `/proc/$PID/maps` and `sample_${PID}.elf` with SHA-256 hashes before isolating the host or terminating the process.""",
    ),
    (
        "security",
        "dfir-macos-persistence",
        "Outline a methodical macOS DFIR triage procedure to hunt persistence via LaunchAgents/LaunchDaemons, DYLD_INSERT_LIBRARIES, and TCC abuse.",
        """Run read-only collection in Terminal (with Full Disk Access for your forensic shell so TCC databases are readable):

1. **Enumerate LaunchAgents, LaunchDaemons, and non-Apple `launchd` jobs:**
   ```sh
   ls -la /Library/LaunchAgents /Library/LaunchDaemons ~/Library/LaunchAgents 2>/dev/null
   launchctl list | grep -v '^-' | grep -v 'com.apple.'
   plutil -p /Library/LaunchDaemons/*.plist 2>/dev/null | grep -E 'Program|ProgramArguments|RunAtLoad|WatchPaths'
   ```

2. **Inspect code-signing and notarization on suspicious binaries:**
   ```sh
   codesign -dv --verbose=4 /path/to/suspicious_bin 2>&1
   spctl --assess --verbose=4 /path/to/suspicious_bin 2>&1
   ```
   Flag unsigned binaries, ad-hoc signatures (`Signature=adhoc`), or binaries executing out of `/Users/Shared`, `/tmp`, or hidden dotfiles.

3. **Hunt `DYLD_INSERT_LIBRARIES` and Electron/SSH/shell hooks:**
   ```sh
   grep -rn "DYLD_INSERT_LIBRARIES" ~/.zshrc ~/.zprofile ~/.bash* /Library/Launch* ~/Library/Launch* 2>/dev/null
   ps eww -ax | grep -i "DYLD_INSERT_LIBRARIES"
   ```

4. **Inspect TCC (`Transparency, Consent, and Control`) grants and Login Items:**
   ```sh
   sqlite3 ~/Library/Application\\ Support/com.apple.TCC/TCC.db \
     "SELECT service, client, auth_value, last_modified FROM access WHERE auth_value = 2;"
   sqlite3 "/Library/Application Support/com.apple.TCC/TCC.db" \
     "SELECT service, client, auth_value, last_modified FROM access WHERE auth_value = 2;"
   ```
   Compare `last_modified` timestamps against known incident windows.""",
    ),
    (
        "security",
        "rust-path-traversal",
        "Audit and harden a Rust HTTP file-serving handler against path traversal, null-byte injection, and symlink escapes outside the workspace root.",
        """Never rely solely on string checks like `contains("..")`; canonicalize the resolved path and verify `starts_with` against the canonical workspace root (which also defeats symlink escapes).

**`src/safe_path.rs`**
```rust
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

pub fn resolve_confined(root: &Path, user_rel: &str) -> io::Result<PathBuf> {
    if user_rel.contains('\\0') || user_rel.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid path"));
    }
    let rel = Path::new(user_rel);
    if rel.is_absolute() {
        return Err(io::Error::new(io::ErrorKind::PermissionDenied, "absolute path rejected"));
    }
    for comp in rel.components() {
        if matches!(comp, Component::ParentDir | Component::RootDir | Component::Prefix(_)) {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "traversal rejected"));
        }
    }

    let canon_root = fs::canonicalize(root)?;
    let candidate = canon_root.join(rel);
    let canon_target = fs::canonicalize(&candidate)?;
    if !canon_target.starts_with(&canon_root) {
        return Err(io::Error::new(io::ErrorKind::PermissionDenied, "symlink escape rejected"));
    }
    Ok(canon_target)
}
```
Notice that checking `Component::ParentDir` first gives immediate rejection for malformed inputs, while `fs::canonicalize` + `starts_with(&canon_root)` closes symlink-based escapes inside `root`.""",
    ),
    (
        "security",
        "hmac-webhook-replay",
        "Implement constant-time HMAC-SHA256 webhook signature verification in Python with timestamp tolerance and replay-cache protection.",
        """Verify raw request bytes (never re-serialized JSON), use `hmac.compare_digest` to prevent timing side channels, and enforce a bounded replay window.

**`webhook_auth.py`**
```python
import hashlib
import hmac
import time


class WebhookVerifier:
    def __init__(self, secret: bytes, max_skew_sec: int = 300) -> None:
        self.secret = secret
        self.max_skew_sec = max_skew_sec
        self.seen_nonces: dict[str, float] = {}

    def verify(self, raw_body: bytes, timestamp_hdr: str, sig_hdr: str, delivery_id: str) -> bool:
        try:
            ts = int(timestamp_hdr)
        except ValueError:
            return False

        now = time.time()
        if abs(now - ts) > self.max_skew_sec:
            return False

        # Prune expired delivery IDs
        cutoff = now - self.max_skew_sec
        for k in [k for k, exp in self.seen_nonces.items() if exp < cutoff]:
            del self.seen_nonces[k]

        if delivery_id in self.seen_nonces:
            return False

        signed_payload = f"{ts}.".encode("ascii") + raw_body
        expected = hmac.new(self.secret, signed_payload, hashlib.sha256).hexdigest()
        provided = sig_hdr.removeprefix("sha256=").strip()
        if not hmac.compare_digest(expected, provided):
            return False

        self.seen_nonces[delivery_id] = now
        return True
```""",
    ),
    (
        "security",
        "ssrf-dns-rebinding",
        "Harden a Python URL-fetching backend service against SSRF and DNS rebinding attacks targeting localhost, link-local metadata (169.254.169.254), and RFC1918 networks.",
        """Validate the scheme and port, resolve DNS **once**, reject all non-global IPv4/IPv6 addresses, and connect directly to the validated IP (binding the `Host` header / SNI) so a second DNS lookup cannot rebind to `169.254.169.254`.

**`ssrf_guard.py`**
```python
import ipaddress
import socket
from urllib.parse import urlparse


def resolve_safe_target(raw_url: str) -> tuple[str, int, str]:
    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only http/https URLs with a hostname are permitted")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port not in (80, 443):
        raise ValueError("Non-standard ports are blocked")

    infos = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    if not infos:
        raise ValueError("DNS resolution failed")

    for _, _, _, _, sockaddr in infos:
        ip_str = sockaddr[0].split("%")[0]
        ip = ipaddress.ip_address(ip_str)
        if not ip.is_global or ip.is_multicast or ip.is_unspecified:
            raise ValueError(f"Blocked non-global target IP: {ip}")

    pinned_ip = infos[0][4][0].split("%")[0]
    return parsed.hostname, port, pinned_ip
```
Disable HTTP redirects (`allow_redirects=False`) or re-run `resolve_safe_target` on every `Location` hop so an external server cannot 302-redirect into internal metadata.""",
    ),
    (
        "security",
        "auditd-cred-dump-rules",
        "Write Linux auditd rules and exact ausearch queries to detect /proc/pid/mem credential dumping and unauthorized access to /etc/shadow and SSH private keys.",
        """Deploy targeted `auditd` rules to `/etc/audit/rules.d/99-cred-watch.rules`:

```ini
# Monitor direct shadow/gshadow/sudoers reads
-w /etc/shadow -p rwa -k cred_shadow
-w /etc/gshadow -p rwa -k cred_shadow
-w /etc/sudoers -p wa -k priv_sudoers

# Monitor ptrace / process_vm_readv (credential scraping across PIDs)
-a always,exit -F arch=b64 -S ptrace -F a0=0x10 -k proc_mem_attach
-a always,exit -F arch=b64 -S process_vm_readv -k proc_mem_read

# Monitor sshd and sudo binary execution
-w /usr/bin/sudo -p x -k exec_sudo
```

Reload and verify rules:
```sh
augenrules --load
auditctl -l | grep -E 'cred_shadow|proc_mem|priv_sudoers'
```

Hunt suspicious events:
```sh
ausearch -k cred_shadow -ts recent --interpret
ausearch -k proc_mem_read -ts recent --interpret | grep -E 'exe=|comm=|auid='
```
Correlate non-root `auid` values (`auid != 4294967295`) and unexpected `comm=` binaries (e.g., `python3`, `curl`, or `/tmp/*`) against `/var/log/auth.log`.""",
    ),

    # --- 4. Honest Scientific ML Research & Evaluation (4) ---
    (
        "coding",
        "ml-decontamination",
        "Write a Python benchmark decontamination module that drops candidate training functions matching held-out test solutions by canonical AST OR high prompt Jaccard keyword overlap.",
        """Deduplicating only exact raw strings misses renamed variables and copied prompts. Canonicalize parameters/function names via `ast.NodeTransformer` and index test prompt keywords for $O(1)$-amortized Jaccard filtering.

**`decontaminate.py`**
```python
import ast
import collections
import copy
import re

WORD_RE = re.compile(r"[a-z]{2,}")
STOP = frozenset({"the", "and", "for", "with", "write", "python", "function", "return"})


class _Canon(ast.NodeTransformer):
    def __init__(self, args: list[str]) -> None:
        self.map = {a: f"_a{i}" for i, a in enumerate(args)}

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node = copy.deepcopy(node)
        node.name = "_fn"
        node.decorator_list = []
        for i, a in enumerate(node.args.args):
            a.arg = f"_a{i}"
            a.annotation = None
        node.body = [self.visit(s) for s in node.body]
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.map:
            return ast.copy_location(ast.Name(id=self.map[node.id], ctx=node.ctx), node)
        return node


def canonical_ast(src: str) -> str | None:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            c = _Canon([a.arg for a in node.args.args]).visit(node)
            ast.fix_missing_locations(c)
            return ast.unparse(c)
    return None


class Decontaminator:
    def __init__(self, heldout_tasks: list[tuple[str, str]], jaccard_thresh: float = 0.55) -> None:
        self.thresh = jaccard_thresh
        self.test_asts: set[str] = set()
        self.kw_sets: list[set[str]] = []
        self.inv: dict[str, list[int]] = collections.defaultdict(list)
        for idx, (prompt, code) in enumerate(heldout_tasks):
            ca = canonical_ast(code)
            if ca:
                self.test_asts.add(ca)
            kws = {w for w in WORD_RE.findall(prompt.lower()) if w not in STOP}
            self.kw_sets.append(kws)
            for w in kws:
                self.inv[w].append(idx)

    def check_drop_reason(self, prompt: str, code: str) -> str | None:
        ca = canonical_ast(code)
        if ca and ca in self.test_asts:
            return "ast_match"
        kws = {w for w in WORD_RE.findall(prompt.lower()) if w not in STOP}
        hits = collections.Counter()
        for w in kws:
            for idx in self.inv.get(w, ()):
                hits[idx] += 1
        for idx, c in hits.items():
            if c >= 3 and (c / len(kws | self.kw_sets[idx])) >= self.thresh:
                return "prompt_overlap"
        return None
```""",
    ),
    (
        "coding",
        "ml-strict-oracle",
        "Explain why passing 3 small unit assertions overestimates program-synthesis accuracy, and write a strict 40-input differential oracle evaluator in Python.",
        """Passing 2 or 3 unit assertions only proves the candidate fits 3 points; coincidental or degenerate formulas (like a constant expression or running sum) regularly pass 3 small tests without implementing the specification. A strict judge generates up to 40 fresh type-matched inputs, computes ground-truth outputs from the reference implementation once, and rejects any candidate that disagrees on even one fresh input.

**`strict_oracle.py`**
```python
import random


def perturb_int(v: int, rng: random.Random) -> int:
    if rng.random() < 0.15:
        return rng.choice([0, 1])
    res = v + rng.randint(-15, 15)
    return max(0, res) if v >= 0 and rng.random() < 0.7 else res


def verify_differential(candidate_fn, reference_fn, seed_inputs: list[tuple], n_fresh: int = 40) -> tuple[bool, int]:
    rng = random.Random(42)
    checked = 0
    for _ in range(n_fresh):
        base = rng.choice(seed_inputs)
        fresh = tuple(perturb_int(x, rng) if isinstance(x, int) and not isinstance(x, bool) else x for x in base)
        try:
            exp = reference_fn(*fresh)
        except Exception:
            continue
        try:
            got = candidate_fn(*fresh)
        except Exception:
            return False, checked
        if got != exp:
            return False, checked
        checked += 1
    return True, checked
```
Always report **both** the raw assertion pass rate and the strict differential pass rate (along with how many tasks supported `>= 5` oracle checks) so any coincidental-fit gap stays transparent.""",
    ),
    (
        "coding",
        "ml-ablation-reporting",
        "Design a clean ablation matrix and honest reporting checklist for evaluating a neuro-symbolic or retrieval-augmented coding solver.",
        """Every scaling or ablation claim requires isolating retrieval quality, composition depth, and failure boundaries on identical held-out tasks:

1. **Controls & Ablations (hold `N` fixed):**
   - `unranked_control`: sample arity-compatible candidates without the retrieval index (proves the word/semantic index actually drives gains rather than lucky brute-force).
   - `stage1_only`: retrieval + slot/arg adaptation (1-hop ceiling).
   - `stage1_plus_higher_order`: adds `map`/`filter`/`sort(key=...)` combinators.
   - `full_compositional`: adds type-gated 2-hop piping `g(h(*args))` (proves multi-step synthesis gain over 1-hop).

2. **Scaling Curve (hold algorithm fixed):**
   - Evaluate `N = 0` (primitives only) through `N = full` (`1K, 3K, 8K, full`), logging both raw/compressed disk footprint (`MB`) and median latency (`ms/task`).
   - Report non-monotonic dips honestly (e.g., temporary ranking dilution when adding noisy small subsets before IDF scaling catches up).

3. **Reporting Checklist:**
   - Never tune thresholds on the test split.
   - Publish decontamination drop counts (exact AST + prompt Jaccard).
   - Separate 3-assert fits from strict differential-oracle verification and include concrete failure modes.""",
    ),
    (
        "coding",
        "qlora-qwen38-hybrid",
        "Write a clean Python QLoRA training snippet for Qwen/Qwen3.8-27B using Unsloth and TRL, handling hybrid DeltaNet memory settings, mixed thinking/non-thinking rows, and response-only loss.",
        """`Qwen3.8-27B` uses hybrid Gated DeltaNet + attention layers and returns a multimodal processor (`AutoProcessor`), so set allocator/compile env vars before importing `torch`/`unsloth`, pass `getattr(tok, "tokenizer", tok)` to `SFTTrainer`, and render `enable_thinking=bool(row["has_thinking"])` per row.

**`train_qwen38_qlora.py`**
```python
import json
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

MAX_LEN = 4096
model, tok = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3.8-27B-unsloth-bnb-4bit",
    max_seq_length=MAX_LEN,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=32,
    lora_alpha=32,
    lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)
text_tok = getattr(tok, "tokenizer", tok)

ds = load_dataset("json", data_files={"train": "train.jsonl", "valid": "valid.jsonl"})

def render(batch):
    texts = []
    for m_s, t_s, ht in zip(batch["messages_json"], batch["tools_json"], batch["has_thinking"]):
        msgs = json.loads(m_s)
        tools = json.loads(t_s)
        texts.append(tok.apply_chat_template(msgs, tools=tools or None, tokenize=False, add_generation_prompt=False, enable_thinking=bool(ht), reasoning_effort="medium"))
    return {"text": texts}

ds = ds.map(render, batched=True)
trainer = SFTTrainer(
    model=model,
    processing_class=text_tok,
    train_dataset=ds["train"],
    eval_dataset=ds["valid"],
    args=SFTConfig(
        dataset_text_field="text",
        max_length=MAX_LEN,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=1,
        learning_rate=1e-4,
        optim="adamw_8bit",
        bf16=True,
        output_dir="./ckpt",
        report_to="none",
    ),
)
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n", tokenizer=text_tok)
trainer.train()
```""",
    ),
]


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for domain, topic, task, answer in EXAMPLES:
            sys_prompt = SYS_CODING if domain == "coding" else SYS_SECURITY
            h = hashlib.sha256((task + answer).encode("utf-8")).hexdigest()[:12]
            row = {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": task},
                    {"role": "assistant", "content": answer},
                ],
                "metadata": {
                    "domain": domain,
                    "source": "gemini-4-neon-gold",
                    "topic": topic,
                    "hash": h,
                },
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(EXAMPLES)} Neon Gold examples to {OUT_PATH}")


if __name__ == "__main__":
    main()
