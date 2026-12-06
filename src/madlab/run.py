"""Experiment runner CLI.

    uv run python -m madlab.run --config configs/smoke.yaml [--limit N] [--only METHOD_NAME ...]

Behavior (docs/DESIGN.md §7):
  * results go to results/raw/{run_name}/{dataset}__{method}.jsonl  (one MethodResult per line, via dataclasses.asdict)
  * LLM call log -> results/raw/{run_name}/calls.jsonl
  * copy the config file into results/raw/{run_name}/config.yaml at start
  * RESUMABLE: skip item_ids already present (without error) in the output file. Errored / corrupt / duplicate
    lines are dropped on start-up, so errored items are retried and nothing is duplicated.
  * a pool of item-workers pulls (dataset, method, item) jobs; the LLMClient semaphore caps real concurrency
  * an exception on one item -> write MethodResult with error=str(e), continue; never lose finished work
  * at the end print the summarize() table (also saved to results/summary/{run_name}.csv)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from tqdm import tqdm

from madlab.config import load_config
from madlab.datasets import load_items
from madlab.llm import ROOT, LLMClient
from madlab.methods import REGISTRY
from madlab.methods.base import Method
from madlab.scoring import read_results, score, summarize
from madlab.types import Item, MethodResult


def _prepare_output(path: Path) -> set[str]:
    """Return item_ids already finished; rewrite the file without errored/corrupt/duplicate lines."""
    if not path.exists():
        return set()
    recs = read_results(path)
    keep, done = [], set()
    for r in recs:
        if not r.get("error") and r["item_id"] not in done:
            done.add(r["item_id"])
            keep.append(r)
    if len(keep) != len(path.read_text().splitlines()):
        path.write_text("".join(json.dumps(r) + "\n" for r in keep))
    return done


async def _run_one(method: Method, item: Item) -> MethodResult:
    try:
        res = await method.run(item)
    except Exception as e:  # per-item errors are recorded, not fatal
        res = method.new_result(item)
        res.error = f"{type(e).__name__}: {e}"
    return score(res, item)


async def main(config: str, limit: int | None, only: list[str] | None) -> None:
    cfg = load_config(config)
    out_dir = ROOT / "results/raw" / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg.source_path, out_dir / "config.yaml")

    client = LLMClient(cfg.models, log_path=out_dir / "calls.jsonl", max_concurrency=cfg.max_concurrency)
    methods = [m for m in cfg.methods if not only or m.name in only]
    if only and (missing := set(only) - {m.name for m in methods}):
        raise SystemExit(f"--only: unknown method name(s) {sorted(missing)}")

    jobs: list[tuple[Method, Item, Path]] = []
    for d in cfg.datasets:
        items = load_items(d.name, d.n, d.seed)[: limit or None]
        for mc in methods:
            if mc.type not in REGISTRY:
                raise SystemExit(f"method {mc.name!r}: unknown type {mc.type!r}")
            method = REGISTRY[mc.type](mc.name, client, mc.params)
            path = out_dir / f"{d.name}__{mc.name}.jsonl"
            done = _prepare_output(path)
            jobs += [(method, it, path) for it in items if it.id not in done]

    print(f"run={cfg.run_name}  jobs to do={len(jobs)}  max_concurrency={cfg.max_concurrency}")
    queue: asyncio.Queue = asyncio.Queue()
    for j in jobs:
        queue.put_nowait(j)
    bar = tqdm(total=len(jobs), unit="item")
    n_err = 0

    async def worker() -> None:
        nonlocal n_err
        while True:
            try:
                method, item, path = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            res = await _run_one(method, item)
            if res.error:
                n_err += 1
                tqdm.write(f"[error] {res.method} {res.item_id}: {res.error[:200]}")
            with path.open("a") as f:  # single event loop thread: no lock needed
                f.write(json.dumps(asdict(res)) + "\n")
            bar.update(1)

    t0 = time.monotonic()
    # 2x the call cap: each item spends time between rounds, so keep enough items in flight to fill the cap.
    await asyncio.gather(*(worker() for _ in range(max(1, 2 * cfg.max_concurrency))))
    bar.close()
    print(f"done in {time.monotonic() - t0:.1f}s, errors this run: {n_err}, "
          f"retries: {dict(client.retry_counts) or 0}")

    df = summarize(out_dir)
    if not df.empty:
        summary_dir = ROOT / "results/summary"
        summary_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(summary_dir / f"{cfg.run_name}.csv", index=False)
        print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N items of each dataset split")
    ap.add_argument("--only", nargs="+", default=None, help="only these method instance names")
    a = ap.parse_args()
    asyncio.run(main(a.config, a.limit, a.only))


if __name__ == "__main__":
    cli()
