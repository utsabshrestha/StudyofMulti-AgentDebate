"""Experiment runner CLI. TODO(worker, handoff 001).

    uv run python -m madlab.run --config configs/smoke.yaml [--limit N] [--only METHOD_NAME ...]

Behavior (docs/DESIGN.md §7):
  * results go to results/raw/{run_name}/{dataset}__{method}.jsonl  (one MethodResult per line, via dataclasses.asdict)
  * LLM call log -> results/raw/{run_name}/calls.jsonl
  * copy the config file into results/raw/{run_name}/config.yaml at start
  * RESUMABLE: skip item_ids already present in the output file
  * run items concurrently (asyncio.gather in chunks); the LLMClient semaphore caps real concurrency
  * an exception on one item -> write MethodResult with error=str(e), continue; never lose finished work
  * at the end print the summarize() table
"""
