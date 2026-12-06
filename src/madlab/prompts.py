"""All prompt templates live here (one place, so the paper's appendix can quote them exactly).
Follows docs/DESIGN.md §5. No system prompt. The round-1 prompt is shared by ALL methods.
Rounds >= 2 are multi-turn: user = round-1 prompt, assistant = own previous VISIBLE answer, user = follow-up.
"""
from __future__ import annotations

from madlab.types import Item

# Format instruction appended to every question.
FORMAT_NUMERIC = "Solve the problem step by step. End your response with a final line of the form: #### <number>"
FORMAT_MC = "Think step by step, then end your response with a final line of the form: Answer: <letter>"

LETTERS = "ABCDEFGHIJ"

REFLECTION_INSTRUCTION = (
    "Review your solution above carefully for mistakes. If you find an error, correct it; otherwise keep your answer."
)
DEBATE_HEADER = "Here are solutions to the same problem from other agents:"
DEBATE_INSTRUCTION_DEFAULT = (
    "Using these solutions as additional information, carefully re-examine your own solution and give an updated answer."
)
DEBATE_INSTRUCTION_EVIDENCE = (
    "Re-examine your own solution. Change your answer ONLY if you can point to a specific error in your own reasoning;\n"
    "other agents agreeing or disagreeing is not by itself a reason to change. State the error if you change."
)


def format_instruction(item: Item) -> str:
    return FORMAT_MC if item.answer_type == "mc" else FORMAT_NUMERIC


def initial_text(item: Item) -> str:
    parts = [item.question.strip()]
    if item.answer_type == "mc":
        opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(item.choices or []))
        parts.append(f"Options:\n{opts}")
    parts.append(format_instruction(item))
    return "\n\n".join(parts)


def initial_prompt(item: Item) -> list[dict]:
    """Round-1 prompt. Used by single, self_consistency, self_reflection round 1, and debate round 1."""
    return [{"role": "user", "content": initial_text(item)}]


def _followup(item: Item, own_previous: str, text: str) -> list[dict]:
    return [
        {"role": "user", "content": initial_text(item)},
        {"role": "assistant", "content": own_previous},
        {"role": "user", "content": text},
    ]


def reflection_prompt(item: Item, own_previous: str) -> list[dict]:
    """Rounds 2..R of self_reflection: the agent sees ONLY its own previous visible answer."""
    return _followup(item, own_previous, f"{REFLECTION_INSTRUCTION}\n{format_instruction(item)}")


def debate_prompt(item: Item, own_previous: str, others_previous: list[str], update_rule: str = "default") -> list[dict]:
    """Rounds 2..R of debate: own previous visible answer + other agents' previous visible answers
    (never their hidden reasoning), in agent-index order with self skipped, labelled "Agent 1", "Agent 2", ...
    update_rule: "default" (Du et al. style) | "evidence" (only change your answer if you can point to a
    specific error in your own solution)."""
    if update_rule == "default":
        instruction = DEBATE_INSTRUCTION_DEFAULT
    elif update_rule == "evidence":
        instruction = DEBATE_INSTRUCTION_EVIDENCE
    else:
        raise ValueError(f"unknown update_rule {update_rule!r}")
    blocks = "\n\n".join(f"[Agent {i + 1}]\n{ans.strip()}" for i, ans in enumerate(others_previous))
    text = f"{DEBATE_HEADER}\n\n{blocks}\n\n{instruction}\n{format_instruction(item)}"
    return _followup(item, own_previous, text)
