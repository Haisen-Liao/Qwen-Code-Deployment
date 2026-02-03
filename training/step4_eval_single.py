#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from typing import List, Optional

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from peft import PeftModel

# ----------------------------------------------------------------------
# 1. Helper Functions (Execution & Extraction)
# ----------------------------------------------------------------------

def strip_to_python_code(text: str) -> str:
    """
    Extracts code from markdown code blocks. 
    Crucial for CoT (Chain of Thought) as the model outputs analysis text first.
    """
    # 1. Try to find ```python ... ``` or just ``` ... ```
    pattern = r"```(?:python)?\s*(.*?)```"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    # 2. Fallback: If no code blocks, try to find the start of the function
    # This is risky if the model writes "Here is def foo():..."
    if "def " in text:
        # Find index of first "def "
        idx = text.find("def ")
        if idx != -1:
            return text[idx:].strip()
            
    # 3. Last resort: return original (will likely fail compile if it contains text)
    return text.strip()

def make_test_file(test_list: List[str]) -> str:
    """
    Constructs a pytest file content from the MBPP test_list assert statements.
    """
    lines = ["import pytest", "from solution import *", ""]
    lines.append("def test_mbpp():")
    for t in test_list:
        t = t.strip()
        if not t: 
            continue
        # MBPP tests are usually "assert func(x) == y"
        # We indent them under the test function
        lines.append(f"    {t}")
    return "\n".join(lines)

def run_py_compile(filepath: str) ->(bool, str):
    """
    Checks if the python file compiles (syntax check).
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            code = f.read()
        compile(code, filepath, "exec")
        return True, ""
    except Exception as e:
        return False, str(e)

def run_pytest(temp_dir: str, timeout_s: int = 5) -> (bool, str):
    """
    Runs pytest in the temporary directory.
    Returns (success, output).
    """
    test_file = os.path.join(temp_dir, "test_generated.py")
    if not os.path.exists(test_file):
        return False, "No test file found"

    # Run pytest
    cmd = ["python3", "-m", "pytest", "-q", test_file]
    
    try:
        # Set environment to avoid writing bytecode or using user site packages
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        
        result = subprocess.run(
            cmd, 
            cwd=temp_dir, 
            capture_output=True, 
            text=True, 
            timeout=timeout_s,
            env=env
        )
        
        if result.returncode == 0:
            return True, result.stdout
        else:
            return False, result.stdout + "\n" + result.stderr
            
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, str(e)

# ----------------------------------------------------------------------
# 2. Prompt Building (CoT Modified)
# ----------------------------------------------------------------------

def build_prompt(item) -> str:
    """
    Builds a Chain-of-Thought (CoT) prompt.
    Encourages the model to think before coding.
    """
    text = item["text"]
    code = item.get("code", "")
    
    # Attempt to extract function signature from the reference code for hints
    # (Optional, but helps stability)
    signature = "def solution():"
    if code and "def " in code:
        for line in code.split("\n"):
            if line.strip().startswith("def ") and ":" in line:
                signature = line.strip()
                if "pass" in signature: signature = signature.replace("pass", "").strip()
                if signature.endswith(":"): signature = signature[:-1] + ":"
                break
    
    # --- CoT Prompt Template ---
    prompt = f"""### Instruction:
You are an expert Python programmer.
1) First, analyze the task and think step-by-step about the algorithm in the 'Analysis' section.
2) Then, write the final, valid Python code inside a markdown code block ```python ... ```.
3) The code MUST use this EXACT function signature:
{signature}
4) Do NOT define extra classes or use external libraries unless necessary.

Task:
{text}

### Response:
Analysis:
"""
    return prompt

# ----------------------------------------------------------------------
# 3. Main Evaluation Loop
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True, help="Base model path or HF hub ID")
    parser.add_argument("--adapter", type=str, default=None, help="Path to LoRA adapter (optional)")
    parser.add_argument("--n_eval", type=int, default=None, help="Number of examples to evaluate (default: all)")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="Increased for CoT generation")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--save_failures", action="store_true", help="Save failed cases to a JSONL file")
    parser.add_argument("--failures_path", type=str, default="failures.jsonl")
    args = parser.parse_args()

    # 1. Load Tokenizer & Model
    print(f"Loading base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    if args.adapter:
        print(f"Loading adapter: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)
        # Merge if necessary, but usually inference with PeftModel is fine.
        # model = model.merge_and_unload() 
    
    model.eval()

    # 2. Load Dataset (MBPP test split usually used for eval, but here we use validation/test as requested)
    # Using "sanitized" or "test" split if available, otherwise just use splits from HF
    try:
        ds = load_dataset("mbpp", split="test")
    except:
        print("Warning: 'test' split not found, falling back to 'train' or 'validation' for demo purposes.")
        ds = load_dataset("mbpp", split="validation")

    if args.n_eval:
        ds = ds.select(range(min(len(ds), args.n_eval)))

    print(f"Evaluating on {len(ds)} examples...")

    # 3. Evaluation Loop
    pass_count = 0
    total_count = 0
    results = []
    
    # Ensure failures directory exists
    if args.save_failures:
        os.makedirs(os.path.dirname(args.failures_path), exist_ok=True)
        # Clear old file
        with open(args.failures_path, "w") as f: pass

    for i, item in tqdm(enumerate(ds), total=len(ds)):
        task_id = item["task_id"]
        prompt = build_prompt(item)
        test_list = item["test_list"]

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode
        full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Split prompt from response
        # (Handling different possible prompt formats just in case)
        if "### Response:" in full_output:
            response_part = full_output.split("### Response:", 1)[1]
        else:
            # Fallback: remove the prompt length
            prompt_len = len(tokenizer.decode(inputs.input_ids[0], skip_special_tokens=True))
            response_part = full_output[prompt_len:]

        # Extract Code
        code = strip_to_python_code(response_part)

        # Execute Test
        is_correct = False
        reason = "unknown"
        
        # Create temp dir for isolation
        with tempfile.TemporaryDirectory(prefix="mbpp_eval_") as tmpdir:
            sol_path = os.path.join(tmpdir, "solution.py")
            test_path = os.path.join(tmpdir, "test_generated.py")

            # Write code
            with open(sol_path, "w", encoding="utf-8") as f:
                f.write(code)
            
            # 1. Compile Check
            compile_ok, compile_msg = run_py_compile(sol_path)
            
            if not compile_ok:
                reason = f"syntax_error: {compile_msg}"
            else:
                # 2. Pytest Check
                test_content = make_test_file(test_list)
                with open(test_path, "w", encoding="utf-8") as f:
                    f.write(test_content)
                
                test_ok, test_msg = run_pytest(tmpdir, timeout_s=5)
                if test_ok:
                    is_correct = True
                    reason = "pass"
                else:
                    if "TIMEOUT" in test_msg:
                        reason = "timeout"
                    elif "AssertionError" in test_msg or "FAILED" in test_msg:
                        reason = "assertion_error"
                    elif "NameError" in test_msg:
                        reason = "name_error"
                    else:
                        reason = "runtime_error"

        total_count += 1
        if is_correct:
            pass_count += 1
        
        # Logging
        # Print every 10 steps to keep track
        if (i + 1) % 10 == 0:
            print(f"[{i+1}/{len(ds)}] Pass Rate: {pass_count/total_count:.3f} ({pass_count}/{total_count})")

        # Save Failure
        if args.save_failures and not is_correct:
            record = {
                "task_id": task_id,
                "prompt": prompt,
                "full_response": response_part, # Save full CoT response to debug reasoning
                "extracted_code": code,
                "reason": reason
            }
            with open(args.failures_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n=== Final Results ===")
    print(f"Total: {total_count}")
    print(f"Passed: {pass_count}")
    print(f"Pass Rate: {pass_count/total_count:.4f}")

if __name__ == "__main__":
    main()