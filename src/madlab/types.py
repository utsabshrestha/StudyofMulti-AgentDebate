"""Shared data types. These are the contracts between modules — change them only via docs/DESIGN.md."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Item:
    """One benchmark question."""
    id: str                      # stable id, e.g. "gsm8k/test/0123"
    dataset: str                 # "gsm8k" | "gsm_hard" | "mmlu_pro"
    question: str
    answer: str                  # gold answer, normalized to string ("391", "C")
    answer_type: str             # "numeric" | "mc"
    choices: list[str] | None = None   # for mc: option texts in order A, B, C, ...
    meta: dict[str, Any] = field(default_factory=dict)  # e.g. {"category": "physics"}


@dataclass
class Generation:
    """One LLM call's result (returned by LLMClient.chat)."""
    content: str                 # visible answer text (what other agents may see)
    reasoning: str               # hidden thinking text, if the model returned any (never shown to other agents)
    prompt_tokens: int
    completion_tokens: int       # includes reasoning tokens on NRP
    reasoning_tokens: int | None
    finish_reason: str
    served_model: str            # exact model id the server reported, e.g. "Qwen/Qwen3.8-27B-FP8"
    latency_s: float
    cached: bool


@dataclass
class Step:
    """One agent's output in one round (used for flip analysis)."""
    agent: int                   # agent index within the method (0..N-1)
    model: str                   # model alias from the config
    round: int                   # 1-based round number
    parsed_answer: str | None    # normalized answer extracted from content, None if unparseable
    content: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = ""      # "length" = truncated at max_tokens -> parsed_answer is forced to None


@dataclass
class MethodResult:
    """Everything one method produced for one item. One JSONL line in results."""
    item_id: str
    dataset: str
    method: str                  # method instance name from the config, e.g. "debate3x3_mixed"
    method_type: str             # "single" | "self_consistency" | "self_reflection" | "debate"
    final_answer: str | None
    gold: str
    correct: bool | None = None
    steps: list[Step] = field(default_factory=list)
    n_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None
