#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
import subprocess
import tempfile
import torch
from typing import List, Tuple
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ==============================================================================
# 1. Helper Functions
# ==============================================================================

def strip_to_python_code(text: str) -> str:
    """Extracts Python code from the model output."""
    pattern = r"```(?:python)?\s*(.*?)```"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    if "def " in text:
        idx = text.find("def ")
        if idx != -1:
            return text[idx:].strip()
            
    return text.strip()

def make_test_file(test_list: List[str]) -> str:
    """Constructs the content of a pytest file."""
    lines = ["import pytest", "from solution import *", ""]
    lines.append("def test_mbpp():")
    for t in test_list:
        t = t.strip()
        if not t: continue
        lines.append(f"    {t}")
    return "\n".join(lines)

def run_py_compile(filepath: str) -> Tuple[bool, str]:
    """Syntax check."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            code = f.read()
        compile(code, filepath, "exec")
        return True, ""
    except Exception as e:
        return False, str(e)

def run_pytest(temp_dir: str, timeout_s: int = 3) -> Tuple[bool, str]:
    """Runs pytest."""
    test_file = os.path.join(temp_dir, "test_generated.py")
    if not os.path.exists(test_file):
        return False, "No test file found"

    cmd = ["python3", "-m", "pytest", "-q", test_file]
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    
    try:
        result = subprocess.run(
            cmd, cwd=temp_dir, capture_output=True, text=True, timeout=timeout_s, env=env
        )
        if result.returncode == 0:
            return True, result.stdout
        else:
            return False, result.stdout + "\n" + result.stderr
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, str(e)

# ==============================================================================
# 2. Main Evaluation Logic (Pass@k)
# ==============================================================================

def evaluate_at_k(args):
    # --- 1. Load Model ---
    print(f"Loading Base Model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, 
        torch_dtype=torch.bfloat16, 
        device_map="auto"
    )
    
    if args.adapter:
        print(f"Loading Adapter: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)
    
    model.eval()

    # --- 2. Load Dataset ---
    try:
        # We prefer the 'test' split for final evaluation
        ds = load_dataset("mbpp", split="test")
    except:
        print("Warning: 'test' split not found, falling back to 'validation'.")
        ds = load_dataset("mbpp", split="validation")
        
    if args.n_eval:
        ds = ds.select(range(min(len(ds), args.n_eval)))

    print(f"Evaluating Pass@{args.k} on {len(ds)} tasks...")
    print(f"Parameters: Temperature={args.temperature}, Do_Sample=True")
    
    solved_at_k = 0
    total = 0
    
    # --- 3. Evaluation Loop ---
    for i, item in tqdm(enumerate(ds), total=len(ds)):
        test_list = item["test_list"]
        code_snippet = item.get("code", "") # Reference solution to extract signature
        
        # --- Critical Step: Extract Function Signature ---
        signature = "def solution():" # Fallback
        if code_snippet and "def " in code_snippet:
            for line in code_snippet.split("\n"):
                if line.strip().startswith("def ") and ":" in line:
                    signature = line.strip()
                    # Remove 'pass' or comments if present
                    if "pass" in signature: signature = signature.replace("pass", "").strip()
                    if signature.endswith(":"): signature = signature[:-1] + ":"
                    break
        
        # --- Updated Prompt with Signature Constraint ---
        prompt = f"""### Instruction:
You are an expert Python programmer.
1) Write a Python solution that satisfies the requirement.
2) The code MUST use this EXACT function signature:
{signature}
3) Return ONLY valid Python code. Do NOT write explanations.

Task:
{item['text']}

### Response:
"""
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        # Generate k candidates
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                num_return_sequences=args.k,
                pad_token_id=tokenizer.eos_token_id
            )
        
        candidates_full = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        any_passed = False
        
        for cand in candidates_full:
            if "### Response:" in cand:
                cand = cand.split("### Response:", 1)[1]
            code = strip_to_python_code(cand)
            
            with tempfile.TemporaryDirectory(prefix="passk_") as tmpdir:
                sol_path = os.path.join(tmpdir, "solution.py")
                test_path = os.path.join(tmpdir, "test_generated.py")
                
                with open(sol_path, "w", encoding="utf-8") as f:
                    f.write(code)
                with open(test_path, "w", encoding="utf-8") as f:
                    f.write(make_test_file(test_list))
                
                okc, _ = run_py_compile(sol_path)
                if okc:
                    okp, _ = run_pytest(tmpdir, timeout_s=3)
                    if okp:
                        any_passed = True
                        break 
        
        total += 1
        if any_passed:
            solved_at_k += 1
            
        if (i + 1) % 10 == 0:
            print(f"[{i+1}/{len(ds)}] Current Pass@{args.k}: {solved_at_k/total:.3f} ({solved_at_k}/{total})")

    # --- 4. Final Results ---
    final_score = solved_at_k / total
    print("\n" + "="*30)
    print(f"Final Results for Pass@{args.k}")
    print(f"Pass@{args.k}: {final_score:.4f}")
    print("="*30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True, help="Path to base model")
    parser.add_argument("--adapter", type=str, default=None, help="Path to LoRA adapter")
    parser.add_argument("--k", type=int, default=10, help="Samples per task (Pass@k)")
    parser.add_argument("--n_eval", type=int, default=200, help="Number of tasks to eval")
    parser.add_argument("--temperature", type=float, default=0.8, help="Temperature for sampling")
    
    args = parser.parse_args()
    evaluate_at_k(args)