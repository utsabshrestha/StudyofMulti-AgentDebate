"""Answer extraction + comparison.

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

import math
import re

# A number: optional sign, digits with optional thousands commas, optional decimals, optional "/denominator".
_NUM_RE = re.compile(r"(?<![\w.])(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+)(?:\s*/\s*(\d+(?:\.\d+)?))?")
_HASH_RE = re.compile(r"####\s*([^\n]*)")
_FRAC_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
# "Answer: C", "answer: (c)", "**Answer:** C", "Final Answer: (C)". Letter must not be followed by another letter.
_MC_ANSWER_RE = re.compile(r"answer\s*\**\s*(?:is)?\s*[:：]\s*\**\s*\(?\s*([A-Ja-j])\s*\)?(?![A-Za-z])", re.IGNORECASE)
_MC_PAREN_RE = re.compile(r"\(([A-J])\)")
_MC_BOXED_RE = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-J])\)?\s*\}?\s*\}")


def _boxed_contents(text: str) -> list[str]:
    """Contents of every \\boxed{...}, handling nested braces."""
    out = []
    start = 0
    while True:
        i = text.find("\\boxed{", start)
        if i < 0:
            return out
        j = i + len("\\boxed{")
        depth = 1
        k = j
        while k < len(text) and depth:
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
            k += 1
        if depth == 0:
            out.append(text[j : k - 1])
        start = j


def _to_float(num: str, den: str | None = None) -> float | None:
    try:
        v = float(num.replace(",", ""))
        if den is not None:
            d = float(den)
            if d == 0:
                return None
            v /= d
        return v if math.isfinite(v) else None
    except (ValueError, OverflowError):
        return None


def _fmt(v: float) -> str:
    """Canonical string: integers without '.0', otherwise up to 10 significant decimals."""
    if abs(v - round(v)) < 1e-9 and abs(v) < 1e15:
        return str(int(round(v)))
    return f"{v:.10g}"


def _numbers(s: str) -> list[float]:
    s = s.replace("\u2212", "-").replace("$", "").replace("%", "")
    s = _FRAC_RE.sub(lambda m: f"{m.group(1)}/{m.group(2)}", s)
    vals = []
    for m in _NUM_RE.finditer(s):
        v = _to_float(m.group(1), m.group(2))
        if v is not None:
            vals.append(v)
    return vals


def _extract_numeric(text: str) -> str | None:
    hashes = _HASH_RE.findall(text)
    if hashes:
        nums = _numbers(hashes[-1])
        if nums:
            return _fmt(nums[0])  # "#### 18 dollars (or 20)" -> the first number after the LAST ####
    for box in reversed(_boxed_contents(text)):
        nums = _numbers(box)
        if nums:
            return _fmt(nums[0])
    nums = _numbers(text)
    return _fmt(nums[-1]) if nums else None


def _extract_mc(text: str) -> str | None:
    m = _MC_ANSWER_RE.findall(text)
    if m:
        return m[-1].upper()
    m = _MC_PAREN_RE.findall(text)
    if m:
        return m[-1]
    m = _MC_BOXED_RE.findall(text)
    if m:
        return m[-1]
    return None


def extract_answer(text: str, answer_type: str) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        if answer_type == "numeric":
            return _extract_numeric(text)
        if answer_type == "mc":
            return _extract_mc(text)
    except Exception:  # never raise on weird text
        return None
    raise ValueError(f"unknown answer_type {answer_type!r}")


def answers_match(pred: str | None, gold: str, answer_type: str) -> bool:
    if pred is None or gold is None:
        return False
    if answer_type == "mc":
        return pred.strip().upper() == str(gold).strip().upper()
    if answer_type == "numeric":
        p, g = _numbers(str(pred)), _numbers(str(gold))
        if not p or not g:
            return False
        return abs(p[0] - g[0]) <= 1e-4 * max(1.0, abs(g[0]))
    raise ValueError(f"unknown answer_type {answer_type!r}")
