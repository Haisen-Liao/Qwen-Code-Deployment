import torch
import argparse
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument("--base_model", type=str, required=True, help="Path or HF ID of the base model")
    parser.add_argument("--adapter", type=str, required=True, help="Path to the LoRA adapter folder")
    parser.add_argument("--output_dir", type=str, required=True, help="Where to save the merged model")
    args = parser.parse_args()

    print(f"Loading base model from {args.base_model}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    print(f"Loading LoRA adapter from {args.adapter}...")
    model = PeftModel.from_pretrained(base_model, args.adapter)

    print("Merging model (this may take a while)...")
    model = model.merge_and_unload()

    print(f"Saving merged model to {args.output_dir}...")
    model.save_pretrained(args.output_dir)
    
    # Also save the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Done! Model saved to {args.output_dir}")

if __name__ == "__main__":
    main()