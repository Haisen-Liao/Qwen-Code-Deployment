#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import inspect
from typing import Dict, Any, Optional, Tuple, List

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model


POSSIBLE_INST_KEYS = ["instruction", "prompt", "query", "question", "task"]
POSSIBLE_INPUT_KEYS = ["input", "context", "source", "text"]
POSSIBLE_OUTPUT_KEYS = ["output", "response", "answer", "completion", "target"]


def first_present(ex: Dict[str, Any], keys: List[str]) -> Optional[str]:
    for k in keys:
        if k in ex and ex[k] is not None:
            v = ex[k]
            if isinstance(v, str) and v.strip():
                return v
    return None


def build_prompt_and_target(ex: Dict[str, Any]) -> Tuple[str, str]:
    inst = first_present(ex, POSSIBLE_INST_KEYS) or ""
    inp = first_present(ex, POSSIBLE_INPUT_KEYS) or ""
    out = first_present(ex, POSSIBLE_OUTPUT_KEYS) or ""

    # Strict template (match eval)
    prompt = f"### Instruction:\n{inst.strip()}\n\n"
    if inp.strip():
        prompt += f"### Input:\n{inp.strip()}\n\n"
    prompt += "### Response:\n"

    target = out.strip()
    if not target.endswith("\n"):
        target += "\n"
    return prompt, target


def tokenize_response_only(ex: Dict[str, Any], tokenizer: AutoTokenizer, max_len: int) -> Dict[str, Any]:
    prompt, target = build_prompt_and_target(ex)

    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len,
    )["input_ids"]

    full_text = prompt + target
    full = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len,
    )
    input_ids = full["input_ids"]
    attention_mask = full["attention_mask"]

    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * len(input_ids)
    for i in range(prompt_len, len(input_ids)):
        labels[i] = input_ids[i]

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def print_hf_cache_env():
    keys = ["HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE"]
    for k in keys:
        print(f"{k} = {os.environ.get(k)}")


def build_training_args(args) -> TrainingArguments:
    sig = inspect.signature(TrainingArguments.__init__)
    supported = set(sig.parameters.keys())

    eval_on = bool(args.do_eval)
    eval_strategy_value = "steps" if eval_on else "no"
    save_strategy = "no" if args.save_steps == 0 else "steps"

    kwargs = dict(
        output_dir=args.output_dir,
        seed=args.seed,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler_type,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        logging_steps=args.logging_steps,
        save_strategy=save_strategy,
        save_steps=args.save_steps if args.save_steps > 0 else 0,
        save_total_limit=args.save_total_limit,
        report_to="none",
        remove_unused_columns=False,
    )

    # v5 uses eval_strategy; v4 uses evaluation_strategy
    if "eval_strategy" in supported:
        kwargs["eval_strategy"] = eval_strategy_value
    elif "evaluation_strategy" in supported:
        kwargs["evaluation_strategy"] = eval_strategy_value

    if eval_on:
        kwargs["eval_steps"] = max(args.eval_steps, args.logging_steps)

    kwargs = {k: v for k, v in kwargs.items() if k in supported}
    return TrainingArguments(**kwargs)


def build_trainer(model, targs, tokenizer, train_ds, eval_ds, collator) -> Trainer:
    sig = inspect.signature(Trainer.__init__)
    supported = set(sig.parameters.keys())

    kwargs = dict(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )
    if "processing_class" in supported:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in supported:
        kwargs["tokenizer"] = tokenizer
    return Trainer(**kwargs)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model_name_or_path", type=str, required=True)
    ap.add_argument("--dataset_name", type=str, required=True)
    ap.add_argument("--data_files", type=str, default=None)
    ap.add_argument("--dataset_split", type=str, default="train")
    ap.add_argument("--output_dir", type=str, required=True)

    ap.add_argument("--max_seq_len", type=int, default=1024)

    ap.add_argument("--num_train_epochs", type=float, default=1.0)
    ap.add_argument("--per_device_train_batch_size", type=int, default=1)
    ap.add_argument("--per_device_eval_batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=16)

    # More conservative defaults for stability
    ap.add_argument("--learning_rate", type=float, default=3e-5)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--lr_scheduler_type", type=str, default="cosine")

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--logging_steps", type=int, default=10)
    ap.add_argument("--save_steps", type=int, default=0)
    ap.add_argument("--save_total_limit", type=int, default=2)

    ap.add_argument("--do_eval", action="store_true")
    ap.add_argument("--eval_ratio", type=float, default=0.05)
    ap.add_argument("--eval_steps", type=int, default=50)

    ap.add_argument("--max_train_samples", type=int, default=None)
    ap.add_argument("--max_eval_samples", type=int, default=None)

    # LoRA: smaller is safer here
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--target_modules", type=str, default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--gradient_checkpointing", action="store_true", default=True)

    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print_hf_cache_env()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if args.bf16 else None
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        dtype=dtype,
        device_map="auto",
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=[s.strip() for s in args.target_modules.split(",") if s.strip()],
    )
    model = get_peft_model(model, lora_cfg)
    try:
        model.enable_input_require_grads()
    except Exception:
        pass
    model.print_trainable_parameters()

    if args.dataset_name.lower() == "json":
        if not args.data_files:
            raise ValueError("--data_files is required when --dataset_name json")
        ds = load_dataset("json", data_files=args.data_files, split=args.dataset_split)
    else:
        ds = load_dataset(args.dataset_name, split=args.dataset_split)

    if args.max_train_samples is not None:
        ds = ds.select(range(min(args.max_train_samples, len(ds))))

    eval_ds = None
    if args.do_eval:
        split = ds.train_test_split(test_size=args.eval_ratio, seed=args.seed)
        ds = split["train"]
        eval_ds = split["test"]
        if args.max_eval_samples is not None:
            eval_ds = eval_ds.select(range(min(args.max_eval_samples, len(eval_ds))))

    def _map_fn(ex):
        return tokenize_response_only(ex, tokenizer=tokenizer, max_len=args.max_seq_len)

    train_tok = ds.map(_map_fn, remove_columns=ds.column_names, desc="Tokenizing train (response-only)")
    if eval_ds is not None:
        eval_tok = eval_ds.map(_map_fn, remove_columns=eval_ds.column_names, desc="Tokenizing eval (response-only)")
    else:
        eval_tok = None

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    targs = build_training_args(args)
    trainer = build_trainer(model, targs, tokenizer, train_tok, eval_tok, collator)

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Done. Adapter saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
