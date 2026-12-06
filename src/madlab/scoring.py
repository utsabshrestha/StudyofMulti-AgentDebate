"""Scoring + summary.

Contract:
    score(result: MethodResult, item: Item) -> MethodResult   # sets result.correct via answers_match
    summarize(results_dir) -> pandas.DataFrame                 # one row per (dataset, method):
        n, accuracy, unparseable_rate, mean_calls, mean_prompt_tokens, mean_completion_tokens
    (extra columns: n_errors, step_unparseable_rate)

Errored items (result.error set) get correct=None and are excluded from accuracy/cost means; they are
counted in n_errors so they are never silently dropped.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from madlab.parsing import answers_match
from madlab.types import Item, MethodResult


def score(result: MethodResult, item: Item) -> MethodResult:
    result.correct = None if result.error else answers_match(result.final_answer, item.answer, item.answer_type)
    return result


def read_results(path: str | Path) -> list[dict]:
    """Read a result JSONL, skipping a truncated/corrupt line (e.g. after a crash)."""
    out = []
    for line in Path(path).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def summarize(results_dir: str | Path) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(results_dir).glob("*__*.jsonl")):
        recs = read_results(f)
        ok = [r for r in recs if not r.get("error")]
        steps = [s for r in ok for s in r["steps"]]
        n = len(ok)
        rows.append({
            "dataset": recs[0]["dataset"] if recs else f.stem.split("__")[0],
            "method": recs[0]["method"] if recs else f.stem.split("__")[1],
            "n": n,
            "n_errors": len(recs) - n,
            "accuracy": sum(bool(r["correct"]) for r in ok) / n if n else float("nan"),
            "unparseable_rate": sum(r["final_answer"] is None for r in ok) / n if n else float("nan"),
            "step_unparseable_rate": (sum(s["parsed_answer"] is None for s in steps) / len(steps)
                                      if steps else float("nan")),
            "mean_calls": sum(r["n_calls"] for r in ok) / n if n else float("nan"),
            "mean_prompt_tokens": sum(r["prompt_tokens"] for r in ok) / n if n else float("nan"),
            "mean_completion_tokens": sum(r["completion_tokens"] for r in ok) / n if n else float("nan"),
        })
    return pd.DataFrame(rows)
