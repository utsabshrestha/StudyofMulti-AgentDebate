"""Benchmark loaders. TODO(worker, handoff 001): implement.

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

from madlab.types import Item


def load_items(name: str, n: int, seed: int = 0) -> list[Item]:
    raise NotImplementedError
