import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import Dataset


@dataclass
class QAItem:
    question: str
    correct_answer: str


def load_dataset(json_path: str) -> List[QAItem]:
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    items: List[QAItem] = []
    for row in rows:
        q = str(row["question"]).strip()
        a = str(row["correct_answer"]).strip()
        if q and a:
            items.append(QAItem(question=q, correct_answer=a))
    return items


def split_dataset(items: List[QAItem], val_ratio: float, seed: int) -> Tuple[List[QAItem], List[QAItem]]:
    idx = list(range(len(items)))
    rng = random.Random(seed)
    rng.shuffle(idx)

    val_size = int(len(items) * val_ratio)
    val_ids = set(idx[:val_size])
    train_items = [items[i] for i in range(len(items)) if i not in val_ids]
    val_items = [items[i] for i in range(len(items)) if i in val_ids]
    return train_items, val_items


def build_prompt(question: str) -> str:
    return (
        "You are a concise QA assistant.\n"
        "Answer the question with a short phrase.\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def to_hf_dataset_for_sft(items: List[QAItem], tokenizer, max_length: int) -> Dataset:
    prompts = [build_prompt(x.question) for x in items]
    answers = [x.correct_answer for x in items]
    full_texts = [f"{p} {a}" for p, a in zip(prompts, answers)]

    ds = Dataset.from_dict(
        {
            "question": [x.question for x in items],
            "correct_answer": answers,
            "prompt_text": prompts,
            "text": full_texts,
        }
    )

    def tokenize_fn(batch: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        encoded["labels"] = [ids[:] for ids in encoded["input_ids"]]
        return encoded

    return ds.map(tokenize_fn, batched=True, remove_columns=ds.column_names)


def to_hf_dataset_for_generation(items: List[QAItem]) -> Dataset:
    prompts = [build_prompt(x.question) for x in items]
    return Dataset.from_dict(
        {
            "question": [x.question for x in items],
            "correct_answer": [x.correct_answer for x in items],
            "prompt_text": prompts,
        }
    )
