#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import argparse
from datasets import load_dataset

DEF_RE = re.compile(r"^\s*def\s+([A-Za-z_]\w*)\s*\((.*?)\)\s*:", re.M)

def extract_first_signature(code: str):
    """
    Extract first function signature from reference solution code.
    Returns (func_name, arglist, signature_line) or None.
    """
    if not isinstance(code, str):
        return None
    m = DEF_RE.search(code)
    if not m:
        return None
    name = m.group(1)
    args = m.group(2).strip()
    sig = f"def {name}({args}):"
    return name, args, sig

def keep_only_first_function_block(code: str, func_name: str):
    """
    Best-effort: keep everything from first 'def func_name(...):' onward.
    (MBPP reference code is usually a single function; this is safe.)
    """
    if not isinstance(code, str):
        return ""
    idx = code.find(f"def {func_name}(")
    if idx == -1:
        return code.strip() + "\n"
    return code[idx:].strip() + "\n"

def make_instruction(text: str, signature_line: str) -> str:
    # This template is designed to FORCE "one function" output and exact name/signature.
    return (
        "You are given a programming task. "
        "Write a Python solution that satisfies the requirement.\n\n"
        f"IMPORTANT:\n"
        f"1) Define the function with EXACT signature:\n{signature_line}\n"
        "2) Return ONLY valid Python code.\n"
        "3) Do NOT write explanations.\n"
        "4) Do NOT define extra functions/classes.\n\n"
        "Task:\n"
        f"{text.strip()}\n"
    )

def write_jsonl(path: str, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_train", type=str, default="data/mbpp_solve_train_v2.jsonl")
    ap.add_argument("--out_eval", type=str, default="data/mbpp_solve_eval_v2.jsonl")
    ap.add_argument("--max_train", type=int, default=2000)
    ap.add_argument("--max_eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds = load_dataset("mbpp")

    # Prefer train/validation/test if available
    splits = ds.keys()

    train_split = "train" if "train" in splits else ("validation" if "validation" in splits else "test")
    eval_split = "test" if "test" in splits else ("validation" if "validation" in splits else train_split)

    train_ds = ds[train_split]
    eval_ds = ds[eval_split]

    def build_rows(dset, limit: int):
        rows = []
        bad = 0
        for ex in dset:
            if len(rows) >= limit:
                break
            text = ex.get("text", "")
            code = ex.get("code", "")
            task_id = ex.get("task_id", None)

            sig = extract_first_signature(code)
            if sig is None:
                bad += 1
                continue
            func_name, arglist, signature_line = sig
            code_clean = keep_only_first_function_block(code, func_name)

            inst = make_instruction(text, signature_line)

            rows.append({
                "task_id": task_id,
                "instruction": inst,
                "output": code_clean
            })
        return rows, bad

    train_rows, bad_train = build_rows(train_ds, args.max_train)
    eval_rows, bad_eval = build_rows(eval_ds, args.max_eval)

    write_jsonl(args.out_train, train_rows)
    write_jsonl(args.out_eval, eval_rows)

    print("Wrote:")
    print(f"  train: {args.out_train} rows: {len(train_rows)} (skipped {bad_train} w/o signature)")
    print(f"  eval : {args.out_eval} rows: {len(eval_rows)} (skipped {bad_eval} w/o signature)")

if __name__ == "__main__":
    main()
