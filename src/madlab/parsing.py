"""Answer extraction + comparison. TODO(worker, handoff 001): implement + unit tests in tests/test_parsing.py.

Contract:
    extract_answer(text: str, answer_type: str) -> str | None   # normalized answer, None if none found
    answers_match(pred: str | None, gold: str, answer_type: str) -> bool

Rules (docs/DESIGN.md §4):
  numeric: prefer the LAST "#### <x>" in the text; fallback: last \\boxed{<x>}; fallback: last number in the text.
           Normalize: strip $ , % spaces and trailing ".", handle negatives/decimals/simple fractions "3/4".
           Match if |pred - gold| <= 1e-4 * max(1, |gold|).  (gsm_hard golds are floats like 391.0)
  mc:      prefer the LAST "Answer: X" / "Answer: (X)" (case-insensitive, X in A–J); fallback: last "(X)".
           Normalize to a single uppercase letter. Match = equality.
  Never raise on weird text — return None.
"""
from __future__ import annotations


def extract_answer(text: str, answer_type: str) -> str | None:
    raise NotImplementedError


def answers_match(pred: str | None, gold: str, answer_type: str) -> bool:
    raise NotImplementedError
