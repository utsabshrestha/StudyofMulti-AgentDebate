"""Scoring + summary. TODO(worker, handoff 001).

Contract:
    score(result: MethodResult, item: Item) -> MethodResult   # sets result.correct via answers_match
    summarize(results_dir) -> pandas.DataFrame                 # one row per (dataset, method):
        n, accuracy, unparseable_rate, mean_calls, mean_prompt_tokens, mean_completion_tokens
"""
