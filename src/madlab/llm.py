"""Async LLM client for OpenAI-compatible endpoints (NRP hosted, or self-hosted vLLM/SGLang).

Every call is:
  * cached in SQLite  -> re-running a config never re-pays for calls (cache key includes `sample_key`
                         so independent samples of the same prompt are NOT collapsed into one)
  * logged to JSONL   -> evidence for the paper (prompt, response, reasoning, tokens, latency)
  * retried           -> exponential backoff on rate limits / timeouts / 5xx
  * concurrency-capped by a semaphore

Usage:
    client = LLMClient(models, log_path="results/raw/smoke/calls.jsonl")
    gen = await client.chat("qwen27b", messages, temperature=0.7, sample_key="gsm8k/test/1/agent0/r1")
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import sqlite3
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from madlab.types import Generation

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

ENDPOINTS = {
    "nrp": ("NRP_BASE_URL", "NRP_API_KEY"),
    "selfhost": ("SELFHOST_BASE_URL", None),
}


@dataclass
class ModelSpec:
    alias: str                       # short name used in configs/plots, e.g. "qwen27b"
    model: str                       # model id at the endpoint, e.g. "qwen3-small"
    endpoint: str = "nrp"            # "nrp" | "selfhost"
    thinking: bool | None = None     # None = model default; False -> chat_template_kwargs.enable_thinking=false
    reasoning_effort: str | None = None  # gpt-oss style: "low" | "medium" | "high"
    max_tokens: int = 4096
    extra_body: dict[str, Any] = field(default_factory=dict)

    def request_extras(self) -> dict[str, Any]:
        body = dict(self.extra_body)
        if self.thinking is not None:
            body.setdefault("chat_template_kwargs", {})["enable_thinking"] = self.thinking
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return body


class _Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.db.commit()

    def get(self, key: str) -> dict | None:
        row = self.db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict) -> dict:
        """First writer wins (also across processes): if another call already stored this key, keep and
        return the stored value, so every method sharing a key sees the identical generation."""
        self.db.execute("INSERT OR IGNORE INTO cache VALUES (?, ?)", (key, json.dumps(value)))
        self.db.commit()
        return self.get(key)


class LLMClient:
    def __init__(
        self,
        models: dict[str, ModelSpec],
        log_path: str | Path,
        cache_path: str | Path = ROOT / "results/cache/llm_cache.sqlite",
        max_concurrency: int = 8,
        timeout_s: float = 600,
        max_retries: int = 6,
    ):
        self.models = models
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = _Cache(Path(cache_path))
        self.sem = asyncio.Semaphore(max_concurrency)
        self.max_retries = max_retries
        self._clients: dict[str, AsyncOpenAI] = {}
        self._timeout = timeout_s
        self._log_lock = asyncio.Lock()
        self._inflight: dict[str, asyncio.Future] = {}  # key -> pending result (dedupes concurrent identical calls)
        self.retry_counts: Counter[str] = Counter()  # error kind -> number of retried attempts

    def _client(self, endpoint: str) -> AsyncOpenAI:
        if endpoint not in self._clients:
            url_var, key_var = ENDPOINTS[endpoint]
            base_url = os.environ.get(url_var)
            if not base_url:
                raise RuntimeError(f"{url_var} is not set in .env")
            api_key = os.environ.get(key_var, "") if key_var else "EMPTY"
            if key_var and not api_key:
                raise RuntimeError(f"{key_var} is not set in .env")
            # We do our own retries, so disable the SDK's.
            self._clients[endpoint] = AsyncOpenAI(
                base_url=base_url, api_key=api_key, timeout=self._timeout, max_retries=0
            )
        return self._clients[endpoint]

    @staticmethod
    def _key(spec: ModelSpec, messages, temperature, max_tokens, sample_key) -> str:
        blob = json.dumps(
            {
                "endpoint": spec.endpoint,
                "model": spec.model,
                "extras": spec.request_extras(),
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "sample_key": sample_key,
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    async def chat(
        self,
        alias: str,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        sample_key: str = "0",
        max_tokens: int | None = None,
    ) -> Generation:
        """One chat completion. `sample_key` must differ for samples meant to be independent
        (e.g. include item id, agent index and round), otherwise the cache returns the same answer."""
        spec = self.models[alias]
        max_tokens = max_tokens or spec.max_tokens
        key = self._key(spec, messages, temperature, max_tokens, sample_key)

        hit = self.cache.get(key)
        if hit is not None:
            gen = Generation(**{**hit, "cached": True})
            await self._log(alias, spec, messages, temperature, sample_key, gen)
            return gen

        # Identical request already in flight (e.g. the shared round 1 of debate and reflection running
        # concurrently): wait for it instead of sampling a second, different answer.
        if key in self._inflight:
            stored = await asyncio.shield(self._inflight[key])
            gen = Generation(**{**stored, "cached": True})
            await self._log(alias, spec, messages, temperature, sample_key, gen)
            return gen

        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._inflight[key] = fut
        try:
            async with self.sem:
                gen = await self._call_with_retries(spec, messages, temperature, max_tokens)
            stored = self.cache.put(key, {k: v for k, v in asdict(gen).items() if k != "cached"})
            if stored is not None and stored["content"] != gen.content:
                gen = Generation(**{**stored, "cached": True})  # another process wrote first: use its answer
            fut.set_result({k: v for k, v in asdict(gen).items() if k != "cached"})
        except BaseException as e:
            fut.set_exception(e)
            fut.exception()  # mark retrieved, avoids "never retrieved" warnings when nobody waits
            raise
        finally:
            self._inflight.pop(key, None)
        await self._log(alias, spec, messages, temperature, sample_key, gen)
        return gen

    async def _call_with_retries(self, spec, messages, temperature, max_tokens) -> Generation:
        client = self._client(spec.endpoint)
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                resp = await client.chat.completions.create(
                    model=spec.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body=spec.request_extras() or None,
                )
                return self._to_generation(resp, time.monotonic() - t0)
            except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                err = e
            except APIStatusError as e:
                if e.status_code < 500 and e.status_code not in (408, 409, 429):
                    raise  # 4xx = our bug (bad model name, bad params): fail loudly
                err = e
            kind = f"{type(err).__name__}:{getattr(err, 'status_code', '')}"
            self.retry_counts[kind] += 1
            if attempt == self.max_retries:
                raise RuntimeError(f"{spec.alias}: giving up after {attempt + 1} attempts: {err!r}")
            await asyncio.sleep(min(60, 2**attempt) + random.random())
        raise AssertionError("unreachable")

    @staticmethod
    def _to_generation(resp, latency: float) -> Generation:
        choice = resp.choices[0]
        msg = choice.message
        extra = msg.model_extra or {}
        reasoning = extra.get("reasoning") or extra.get("reasoning_content") or ""
        usage = resp.usage
        details = getattr(usage, "completion_tokens_details", None)
        return Generation(
            content=msg.content or "",
            reasoning=reasoning,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            reasoning_tokens=getattr(details, "reasoning_tokens", None) if details else None,
            finish_reason=choice.finish_reason or "",
            served_model=resp.model,
            latency_s=round(latency, 3),
            cached=False,
        )

    async def _log(self, alias, spec, messages, temperature, sample_key, gen: Generation) -> None:
        rec = {
            "ts": time.time(),
            "alias": alias,
            "model": spec.model,
            "endpoint": spec.endpoint,
            "extras": spec.request_extras(),
            "temperature": temperature,
            "sample_key": sample_key,
            "messages": messages,
            **asdict(gen),
        }
        async with self._log_lock:
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
