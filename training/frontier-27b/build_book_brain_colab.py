#!/usr/bin/env python3
"""Colab CPU Book-as-Brain Compiler (zero GPU required).

Streams Hugging Face coding/distillation datasets on a free/standard Colab CPU
runtime and compiles flat sorted TSV tables compatible with Asmodeus's
store.mojo / wordpack.mojo:
  - sketches.tsv (.gz):    canonical AST Python functions (sketch_id, arity, code)
  - word_prior.tsv (.gz):  IDF-weighted inverted index (term -> sketch_id:weight,...)
  - suffix_book.tsv (.gz): Exact + alpha-normalized ($V0..) code suffix table

Usage on Colab CPU:
  pip -q install datasets huggingface_hub
  python3 build_book_brain_colab.py --out /content/book_out --max-rows 20000
"""
import argparse
import ast
import collections
import copy
import gzip
import json
import math
import os
import re
import time

CODE_TOK_RE = re.compile(
    r'[A-Za-z_][A-Za-z0-9_]*|\d+|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[^\sA-Za-z0-9_]'
)
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
WORD_RE = re.compile(r"[a-z]{2,}")
FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

PY_KEEP = frozenset({
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally", "for",
    "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not",
    "or", "pass", "raise", "return", "try", "while", "with", "yield",
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int",
    "isinstance", "len", "list", "map", "max", "min", "range", "reversed", "round",
    "set", "sorted", "str", "sum", "tuple", "zip", "self",
})
STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "write", "python",
    "function", "given", "find", "return", "takes", "input", "output", "are",
    "into", "check", "whether", "using", "each", "two", "one", "all", "will",
    "your", "you", "can", "not", "use", "def", "none", "true", "false", "must",
})
BANNED_CALLS = frozenset({
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "exit", "quit", "globals", "locals", "vars", "getattr", "setattr", "delattr",
})
BANNED_MODULES = frozenset({
    "os", "sys", "subprocess", "shutil", "pathlib", "socket", "http", "urllib",
    "requests", "ctypes", "multiprocessing", "threading", "signal", "importlib",
    "pickle", "tempfile", "glob",
})


class SafeChecker(ast.NodeVisitor):
    def __init__(self):
        self.unsafe = False

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name.split(".")[0] in BANNED_MODULES:
                self.unsafe = True

    def visit_ImportFrom(self, node):
        if node.module and node.module.split(".")[0] in BANNED_MODULES:
            self.unsafe = True

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            self.unsafe = True
        self.generic_visit(node)


class Canonicalizer(ast.NodeTransformer):
    def __init__(self, arg_names):
        self.arg_map = {name: f"_a{i}" for i, name in enumerate(arg_names)}

    def visit_FunctionDef(self, node):
        node = copy.deepcopy(node)
        node.name = "_fn"
        node.decorator_list = []
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:]
        for idx, arg in enumerate(node.args.args):
            arg.arg = f"_a{idx}"
            arg.annotation = None
        node.returns = None
        node.body = [self.visit(stmt) for stmt in node.body]
        return node

    def visit_Name(self, node):
        if node.id in self.arg_map:
            return ast.copy_location(ast.Name(id=self.arg_map[node.id], ctx=node.ctx), node)
        return node


def extract_keywords(text):
    words = [w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS]
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
    return words + bigrams


def alpha_window(window):
    mapping = {}
    out = []
    for tok in reversed(window):
        if IDENT_RE.match(tok) and tok not in PY_KEEP:
            slot = mapping.get(tok)
            if slot is None:
                slot = f"$V{len(mapping)}"
                mapping[tok] = slot
            out.append(slot)
        else:
            out.append(tok)
    out.reverse()
    return tuple(out), mapping


def write_gz(path):
    gz_path = path + ".gz"
    with open(path, "rb") as src, gzip.open(gz_path, "wb", compresslevel=6) as dst:
        dst.write(src.read())


def iter_hf_rows(max_rows):
    from datasets import load_dataset

    sources = [
        ("asparius/dolci-instruct-sft-opus5.5", "default", "train"),
        ("asparius/dolci-think-sft-opus5.5", "default", "train"),
        ("MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x", "default", "train"),
    ]
    for repo, cfg, split in sources:
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True)
        except Exception as e:
            print(f"Skipping {repo}: {e}", flush=True)
            continue
        count = 0
        for row in ds:
            if count >= max_rows:
                break
            count += 1
            if "text" in row and "prompt" in row:
                hint = " ".join(m.get("content", "") for m in (row.get("prompt") or []) if m.get("role") == "user")
                yield hint[:500], row.get("text") or ""
            elif "messages" in row:
                msgs = row["messages"] or []
                hint = next((m.get("content", "")[:500] for m in msgs if m.get("role") == "user"), "")
                for m in msgs:
                    if m.get("role") == "assistant" and isinstance(m.get("content"), str):
                        yield hint, m["content"]


def compile_book(out_dir, max_rows, max_suffix_tokens):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()

    sketches = {}
    exact_counts = {k: collections.defaultdict(collections.Counter) for k in (16, 8, 4)}
    alpha_counts = {k: collections.defaultdict(collections.Counter) for k in (16, 8, 4)}
    suffix_toks = 0

    for hint, text in iter_hf_rows(max_rows):
        for block in FENCE_RE.findall(text):
            if "def " not in block:
                continue
            # 1. Extract canonical AST functions
            try:
                tree = ast.parse(block)
            except SyntaxError:
                continue
            sc = SafeChecker()
            sc.visit(tree)
            if not sc.unsafe:
                for node in tree.body:
                    if not isinstance(node, ast.FunctionDef) or node.args.vararg or node.args.kwarg or node.args.kwonlyargs:
                        continue
                    arity = len(node.args.args)
                    arg_names = [a.arg for a in node.args.args]
                    if not (1 <= arity <= 5) or (arg_names and arg_names[0] == "self"):
                        continue
                    if sum(1 for _ in ast.walk(node)) > 85:
                        continue
                    doc = ast.get_docstring(node) or ""
                    try:
                        canon = Canonicalizer(arg_names).visit(node)
                        ast.fix_missing_locations(canon)
                        canon_src = ast.unparse(canon)
                    except Exception:
                        continue
                    if not canon.body:
                        continue
                    kws = extract_keywords(f"{hint} {node.name.replace('_', ' ')} {doc}")
                    ent = sketches.setdefault(canon_src, {"arity": arity, "kws": collections.Counter()})
                    ent["kws"].update(kws)

            # 2. Index suffix transitions
            if suffix_toks < max_suffix_tokens:
                toks = CODE_TOK_RE.findall(block)
                suffix_toks += len(toks)
                for i in range(16, len(toks)):
                    y = toks[i]
                    ctx16 = tuple(toks[i - 16 : i])
                    a_ctx16, fw_map = alpha_window(ctx16)
                    a_y = fw_map.get(y, y)
                    for k in (16, 8, 4):
                        exact_counts[k][ctx16[-k:]][y] += 1
                        alpha_counts[k][a_ctx16[-k:]][a_y] += 1

    # Write sorted sketches.tsv + word_prior.tsv
    sketch_list = sorted(sketches.items(), key=lambda kv: kv[0])
    df = collections.Counter()
    for _, ent in sketch_list:
        for w in ent["kws"]:
            df[w] += 1
    n_docs = max(1, len(sketch_list))
    inv_index = collections.defaultdict(list)
    for sid, (_, ent) in enumerate(sketch_list):
        for w, tf in ent["kws"].items():
            if df[w] > n_docs * 0.45:
                continue
            idf = math.log((n_docs + 1.0) / (df[w] + 0.5))
            inv_index[w].append((sid, round((1.0 + math.log(tf)) * idf, 3)))

    sk_path = os.path.join(out_dir, "sketches.tsv")
    with open(sk_path, "w", encoding="utf-8") as f:
        for sid, (canon_src, ent) in enumerate(sketch_list):
            esc = canon_src.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")
            f.write(f"{sid}\t{ent['arity']}\t{esc}\n")
    write_gz(sk_path)

    pr_path = os.path.join(out_dir, "word_prior.tsv")
    with open(pr_path, "w", encoding="utf-8") as f:
        for w in sorted(inv_index):
            post_str = ",".join(f"{sid}:{wt}" for sid, wt in inv_index[w][:150])
            f.write(f"{w}\t{post_str}\n")
    write_gz(pr_path)

    # Write sorted suffix_book.tsv
    sx_path = os.path.join(out_dir, "suffix_book.tsv")
    sx_rows = 0
    with open(sx_path, "w", encoding="utf-8") as f:
        for mode, counts_by_k, min_occ, min_conf in (
            ("E", exact_counts, 2, 0.95),
            ("A", alpha_counts, 2, 0.90),
        ):
            entries = []
            for k in (16, 8, 4):
                for ctx, ctr in counts_by_k[k].items():
                    tot = sum(ctr.values())
                    if tot < min_occ:
                        continue
                    top_tok, top_cnt = ctr.most_common(1)[0]
                    if top_cnt / tot >= min_conf:
                        entries.append(f"{mode}\t{k}\t{' '.join(ctx)}\t{top_tok}\t{top_cnt}\t{tot}\n")
            entries.sort()
            f.writelines(entries)
            sx_rows += len(entries)
    write_gz(sx_path)

    report = {
        "sketches": len(sketch_list),
        "vocab_terms": len(inv_index),
        "suffix_tokens_indexed": suffix_toks,
        "suffix_rows": sx_rows,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(out_dir, "book_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/book_out")
    ap.add_argument("--max-rows", type=int, default=15000)
    ap.add_argument("--max-suffix-tokens", type=int, default=2000000)
    args = ap.parse_args()
    compile_book(args.out, args.max_rows, args.max_suffix_tokens)


if __name__ == "__main__":
    main()
