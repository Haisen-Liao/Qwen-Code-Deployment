#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import torch
import argparse
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# Import verification functions from your eval script
from step4_eval_single import (
    make_test_file, 
    run_py_compile, 
    run_pytest, 
    strip_to_python_code, 
    build_prompt
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to the merged model")
    parser.add_argument("--output_file", type=str, default="data/mbpp_gold_collection.jsonl")
    parser.add_argument("--num_samples", type=int, default=32, help="Samples per task")
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    # Create output directory if not exists
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    # --- Resume Capability ---
    processed_tasks = set()
    existing_solutions = set()
    
    if os.path.exists(args.output_file):
        print(f"Found existing file {args.output_file}, scanning for progress...")
        with open(args.output_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    data = json.loads(line)
                    t_id = data.get("task_id")
                    code = data.get("output", "").strip()
                    if t_id is not None:
                        processed_tasks.add(t_id)
                        existing_solutions.add((t_id, code))
                except:
                    continue
        print(f"Resuming... Found solutions for {len(processed_tasks)} tasks.")

    # Load Model
    print(f"Loading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, 
        torch_dtype=torch.bfloat16, 
        device_map="auto"
    )
    model.eval()

    ds = load_dataset("mbpp", split="train")
    print(f"Start sampling on {len(ds)} tasks...")
    
    with open(args.output_file, "a", encoding="utf-8") as f:
        for item in tqdm(ds):
            task_id = item["task_id"]
            if task_id in processed_tasks:
                continue

            prompt = build_prompt(item)
            test_list = item["test_list"]
            
            def check_code(code_str):
                import tempfile, shutil
                tmpdir = tempfile.mkdtemp()
                try:
                    with open(os.path.join(tmpdir, "solution.py"), "w") as tf: 
                        tf.write(code_str)
                    test_code = make_test_file(test_list)
                    with open(os.path.join(tmpdir, "test_generated.py"), "w") as tf: 
                        tf.write(test_code)
                    okc, _ = run_py_compile(os.path.join(tmpdir, "solution.py"))
                    if not okc: return False
                    okp, _ = run_pytest(tmpdir, timeout_s=3)
                    return okp
                finally:
                    shutil.rmtree(tmpdir, ignore_errors=True)

            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            found_any = False
            
            for _ in range(0, args.num_samples, args.batch_size):
                current_batch = min(args.batch_size, args.num_samples)
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=512,
                        do_sample=True,
                        temperature=1.0,
                        top_p=0.95,
                        num_return_sequences=current_batch,
                    )
                decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                for txt in decoded:
                    if "### Response:" in txt:
                        txt = txt.split("### Response:", 1)[1]
                    code = strip_to_python_code(txt)
                    key = (task_id, code.strip())
                    if key in existing_solutions: continue
                        
                    if check_code(code):
                        instruction_part = prompt.split("### Instruction:\n")[1].split("### Response:\n")[0].strip()
                        record = {
                            "task_id": task_id,
                            "instruction": instruction_part,
                            "output": code,
                            "source": "model_selection_v1"
                        }
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        f.flush()
                        existing_solutions.add(key)
                        found_any = True
            
            if found_any:
                processed_tasks.add(task_id)

    print(f"Done! Check {args.output_file}")

if __name__ == "__main__":
    main()