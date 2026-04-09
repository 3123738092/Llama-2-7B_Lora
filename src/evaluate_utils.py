import json
from pathlib import Path
from typing import Dict

import torch
from tqdm import tqdm


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


@torch.inference_mode()
def generation_accuracy(model, tokenizer, dataset, max_new_tokens: int = 16, batch_size: int = 4) -> float:
    model.eval()
    total = len(dataset)
    if total == 0:
        return 0.0

    matched = 0
    for i in tqdm(range(0, total, batch_size), desc="Eval", leave=False):
        batch = dataset[i : i + batch_size]
        prompts = batch["prompt_text"]
        answers = batch["correct_answer"]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for pred, ans in zip(decoded, answers):
            if normalize_text(ans) in normalize_text(pred):
                matched += 1

    return matched / total


def save_json(data: Dict, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
