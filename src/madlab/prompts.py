"""All prompt templates live here (one place, so the paper's appendix can quote them exactly).
TODO(worker, handoff 001): fill in, following docs/DESIGN.md §5. Keep them short and identical across methods
where the design says they must be identical (the round-1 prompt is shared by ALL methods).
"""
from __future__ import annotations

from madlab.types import Item

# Format instruction appended to every question.
FORMAT_NUMERIC = "Solve the problem step by step. End your response with a final line of the form: #### <number>"
FORMAT_MC = "Think step by step, then end your response with a final line of the form: Answer: <letter>"


def initial_prompt(item: Item) -> list[dict]:
    """Round-1 prompt. Used by single, self_consistency, self_reflection round 1, and debate round 1."""
    raise NotImplementedError


def reflection_prompt(item: Item, own_previous: str) -> list[dict]:
    """Rounds 2..R of self_reflection: the agent sees ONLY its own previous visible answer."""
    raise NotImplementedError


def debate_prompt(item: Item, own_previous: str, others_previous: list[str], update_rule: str = "default") -> list[dict]:
    """Rounds 2..R of debate: own previous visible answer + other agents' previous visible answers
    (never their hidden reasoning). update_rule: "default" (Du et al. style) | "evidence" (only change
    your answer if you can point to a specific error in your own solution)."""
    raise NotImplementedError
