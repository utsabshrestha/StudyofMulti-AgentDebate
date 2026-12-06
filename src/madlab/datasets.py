"""Benchmark loaders.

Contract:
    load_items(name: str, n: int, seed: int) -> list[Item]

Rules (see docs/DESIGN.md §3):
  * Sources (Hugging Face):
      gsm8k    -> "openai/gsm8k", config "main", split "test";  gold = text after "####", commas stripped
      gsm_hard -> "reasoning-machines/gsm-hard", split "train"; fields "input", "target" (float)
      mmlu_pro -> "TIGER-Lab/MMLU-Pro", split "test"; fields "question", "options", "answer" (letter), "category"
  * Sample `n` items with random.Random(seed) — deterministic.
  * FREEZE the sample: the first call writes data/splits/{name}_n{n}_seed{seed}.jsonl (Item as JSON per line);
    later calls read that file instead of re-sampling. Commit these split files.
  * Item.id must be stable, e.g. f"{name}/{split}/{original_index}".
  * answer_type: "numeric" for gsm8k/gsm_hard, "mc" for mmlu_pro (choices = options list; gold = letter).
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path

from madlab.types import Item

ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = ROOT / "data/splits"


def _num_str(x) -> str:
    v = float(str(x).replace(",", ""))
    return str(int(v)) if v == int(v) else repr(v)


def _gsm8k(row, idx) -> Item | None:
    return Item(id=f"gsm8k/test/{idx}", dataset="gsm8k", question=row["question"],
                answer=_num_str(row["answer"].split("####")[-1].strip()), answer_type="numeric")


def _gsm_hard(row, idx) -> Item | None:
    t = row["target"]
    if t is None or not math.isfinite(float(t)):
        return None
    return Item(id=f"gsm_hard/train/{idx}", dataset="gsm_hard", question=row["input"],
                answer=_num_str(t), answer_type="numeric")


def _mmlu_pro(row, idx) -> Item | None:
    return Item(id=f"mmlu_pro/test/{idx}", dataset="mmlu_pro", question=row["question"],
                answer=row["answer"].strip().upper(), answer_type="mc", choices=list(row["options"]),
                meta={"category": row["category"], "question_id": row["question_id"], "src": row.get("src")})


SOURCES = {
    "gsm8k": (("openai/gsm8k", "main"), "test", _gsm8k),
    "gsm_hard": (("reasoning-machines/gsm-hard",), "train", _gsm_hard),
    "mmlu_pro": (("TIGER-Lab/MMLU-Pro",), "test", _mmlu_pro),
}


def split_path(name: str, n: int, seed: int) -> Path:
    return SPLITS_DIR / f"{name}_n{n}_seed{seed}.jsonl"


def load_items(name: str, n: int, seed: int = 0) -> list[Item]:
    if name not in SOURCES:
        raise ValueError(f"unknown dataset {name!r}; known: {sorted(SOURCES)}")
    path = split_path(name, n, seed)
    if path.exists():
        return [Item(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]

    from datasets import load_dataset  # slow import; only needed the first time

    hf_args, split, convert = SOURCES[name]
    ds = load_dataset(*hf_args, split=split)
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)
    items: list[Item] = []
    for idx in order:  # walk the shuffled order so a skipped (invalid) row is replaced deterministically
        item = convert(ds[idx], idx)
        if item is not None:
            items.append(item)
        if len(items) == n:
            break
    if len(items) < n:
        raise ValueError(f"{name}: only {len(items)} valid items, asked for {n}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(it)) + "\n" for it in items))
    return items
