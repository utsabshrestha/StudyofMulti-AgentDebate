"""LLMClient must return ONE generation for concurrent identical requests (shared round 1, DESIGN §6)."""
import asyncio
import itertools

from madlab.llm import LLMClient, ModelSpec
from madlab.types import Generation


def test_concurrent_identical_calls_get_same_generation(tmp_path):
    client = LLMClient({"m": ModelSpec(alias="m", model="fake")}, log_path=tmp_path / "calls.jsonl",
                       cache_path=tmp_path / "cache.sqlite")
    counter = itertools.count()

    async def fake_call(spec, messages, temperature, max_tokens):
        await asyncio.sleep(0.05)
        n = next(counter)
        return Generation(content=f"answer-{n}", reasoning="", prompt_tokens=1, completion_tokens=1,
                          reasoning_tokens=None, finish_reason="stop", served_model="fake",
                          latency_s=0.0, cached=False)

    client._call_with_retries = fake_call
    msgs = [{"role": "user", "content": "q"}]

    async def main():
        same = await asyncio.gather(*(client.chat("m", msgs, temperature=0.7, sample_key="shared/x/a0/r1")
                                      for _ in range(5)))
        other = await client.chat("m", msgs, temperature=0.7, sample_key="shared/x/a1/r1")
        again = await client.chat("m", msgs, temperature=0.7, sample_key="shared/x/a0/r1")
        return same, other, again

    same, other, again = asyncio.run(main())
    assert len({g.content for g in same}) == 1          # one real call, everyone shares it
    assert other.content != same[0].content             # different sample_key -> independent sample
    assert again.content == same[0].content and again.cached
    assert next(counter) == 2                           # exactly 2 real calls were made
