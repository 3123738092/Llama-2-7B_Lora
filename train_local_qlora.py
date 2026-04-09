import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from src.data_utils import load_dataset, split_dataset, to_hf_dataset_for_generation, to_hf_dataset_for_sft
from src.evaluate_utils import generation_accuracy, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local 4-bit QLoRA training for RTX 4060-class GPUs.")
    parser.add_argument("--dataset_path", type=str, default="dataset.json")
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs_local")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--max_eval_samples", type=int, default=400)
    parser.add_argument("--max_new_tokens_eval", type=int, default=16)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_items(items: List, max_samples: int, seed: int) -> List:
    if len(items) <= max_samples:
        return items
    g = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(items), generator=g)[:max_samples].tolist()
    return [items[i] for i in indices]


def extract_loss_curves(log_history: List[Dict]) -> Dict[str, List[float]]:
    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []
    for log in log_history:
        if "loss" in log and "eval_loss" not in log:
            train_steps.append(log.get("step"))
            train_losses.append(log["loss"])
        if "eval_loss" in log:
            eval_steps.append(log.get("step"))
            eval_losses.append(log["eval_loss"])
    return {
        "train_steps": train_steps,
        "train_losses": train_losses,
        "eval_steps": eval_steps,
        "eval_losses": eval_losses,
    }


def save_loss_plots(curves: Dict[str, List[float]], out_dir: str) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    if curves["train_steps"]:
        plt.plot(curves["train_steps"], curves["train_losses"], label="train loss")
    if curves["eval_steps"]:
        plt.plot(curves["eval_steps"], curves["eval_losses"], label="validation loss")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Training/Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path / "loss_curve.png", dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    compute_dtype = torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    all_items = load_dataset(args.dataset_path)
    train_items, val_items = split_dataset(all_items, val_ratio=args.val_ratio, seed=args.seed)
    train_sft = to_hf_dataset_for_sft(train_items, tokenizer, args.max_length)
    val_sft = to_hf_dataset_for_sft(val_items, tokenizer, args.max_length)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=True,
        bf16=False,
        report_to=[],
        remove_unused_columns=False,
        load_best_model_at_end=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_sft,
        eval_dataset=val_sft,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    curves = extract_loss_curves(trainer.state.log_history)
    save_json(curves, str(Path(args.output_dir) / "loss_history.json"))
    save_loss_plots(curves, args.output_dir)

    sampled_train = sample_items(train_items, args.max_eval_samples, args.seed)
    sampled_val = sample_items(val_items, args.max_eval_samples, args.seed + 1)
    train_gen = to_hf_dataset_for_generation(sampled_train)
    val_gen = to_hf_dataset_for_generation(sampled_val)

    train_acc = generation_accuracy(
        model, tokenizer, train_gen, max_new_tokens=args.max_new_tokens_eval, batch_size=2
    )
    val_acc = generation_accuracy(
        model, tokenizer, val_gen, max_new_tokens=args.max_new_tokens_eval, batch_size=2
    )

    metrics = {
        "train_accuracy": train_acc,
        "val_accuracy": val_acc,
        "train_size": len(train_items),
        "val_size": len(val_items),
        "train_eval_size": len(sampled_train),
        "val_eval_size": len(sampled_val),
        "run_type": "local_4bit_qlora",
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "epochs": args.num_train_epochs,
            "batch_size_train": args.per_device_train_batch_size,
            "batch_size_eval": args.per_device_eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "max_length": args.max_length,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "quantization": "4bit_nf4",
        },
    }
    save_json(metrics, str(Path(args.output_dir) / "metrics.json"))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
