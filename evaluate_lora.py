import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_utils import load_dataset, split_dataset, to_hf_dataset_for_generation
from src.evaluate_utils import generation_accuracy


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate LoRA adapter accuracy.")
    parser.add_argument("--dataset_path", type=str, default="dataset.json")
    parser.add_argument("--base_model_name_or_path", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, required=True)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output_path", type=str, default="outputs/eval_metrics.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name_or_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model_name_or_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, args.adapter_path)

    items = load_dataset(args.dataset_path)
    train_items, val_items = split_dataset(items, val_ratio=args.val_ratio, seed=args.seed)
    train_ds = to_hf_dataset_for_generation(train_items)
    val_ds = to_hf_dataset_for_generation(val_items)

    train_acc = generation_accuracy(model, tokenizer, train_ds, args.max_new_tokens, args.batch_size)
    val_acc = generation_accuracy(model, tokenizer, val_ds, args.max_new_tokens, args.batch_size)

    metrics = {
        "train_accuracy": train_acc,
        "val_accuracy": val_acc,
        "train_size": len(train_items),
        "val_size": len(val_items),
    }
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
