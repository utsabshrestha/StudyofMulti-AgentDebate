"""Sanity-check the NRP endpoint: list models, then one cached test call per alias in a config.

    uv run python scripts/check_nrp.py [--config configs/smoke.yaml]
"""
from __future__ import annotations

import argparse
import asyncio
import os

from openai import OpenAI

from madlab.config import load_config
from madlab.llm import ROOT, LLMClient


async def main(config: str) -> None:
    client = OpenAI(base_url=os.environ["NRP_BASE_URL"], api_key=os.environ["NRP_API_KEY"])
    ids = sorted(m.id for m in client.models.list().data)
    print(f"{len(ids)} models at endpoint:\n  " + ", ".join(ids))

    cfg = load_config(config)
    llm = LLMClient(cfg.models, log_path=ROOT / "results/raw/_check/calls.jsonl")
    msgs = [{"role": "user", "content": "What is 17*23? End with a final line: #### <number>"}]
    for alias, spec in cfg.models.items():
        if spec.model not in ids and spec.endpoint == "nrp":
            print(f"[MISSING] {alias} -> {spec.model} not in model list")
            continue
        g = await llm.chat(alias, msgs, temperature=0.0, sample_key="check")
        print(f"[ok] {alias:10s} -> {g.served_model:45s} tokens={g.completion_tokens:5d} "
              f"reasoning={len(g.reasoning):5d}ch cached={g.cached} tail={g.content.strip()[-12:]!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/smoke.yaml"))
    asyncio.run(main(ap.parse_args().config))
