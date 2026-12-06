"""Base class for all inference methods. The helper `_ask` is the ONLY way methods should call the LLM:
it parses the answer, records a Step, and accumulates token counts so cost accounting is uniform."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from typing import Any

from madlab.llm import LLMClient
from madlab.parsing import extract_answer
from madlab.types import Item, MethodResult, Step


class Method(ABC):
    type_name: str = "base"

    def __init__(self, name: str, client: LLMClient, params: dict[str, Any]):
        self.name = name
        self.client = client
        self.params = params
        self.temperature: float = params.get("temperature", 0.7)

    @abstractmethod
    async def run(self, item: Item) -> MethodResult: ...

    def new_result(self, item: Item) -> MethodResult:
        return MethodResult(item_id=item.id, dataset=item.dataset, method=self.name,
                            method_type=self.type_name, final_answer=None, gold=item.answer)

    async def _ask(self, res: MethodResult, item: Item, alias: str, messages: list[dict],
                   *, agent: int, round: int) -> Step:
        # Round 1 is SHARED across methods (DESIGN §6): agent i's round-1 answer for a given model/temperature is
        # the same in single, self_consistency (sample i), self_reflection and debate. The method name is not in
        # the key, so the cache returns the identical generation. This pairs the methods: from identical starting
        # answers, any difference comes from what happens in rounds >= 2.
        if round == 1:
            sample_key = f"shared/{item.id}/a{agent}/r1"
        else:
            sample_key = f"{self.name}/{item.id}/a{agent}/r{round}"
        gen = await self.client.chat(alias, messages, temperature=self.temperature, sample_key=sample_key)
        truncated = gen.finish_reason == "length"
        step = Step(agent=agent, model=alias, round=round,
                    parsed_answer=None if truncated else extract_answer(gen.content, item.answer_type),
                    content=gen.content, prompt_tokens=gen.prompt_tokens,
                    completion_tokens=gen.completion_tokens, finish_reason=gen.finish_reason)
        res.steps.append(step)
        res.n_calls += 1
        res.prompt_tokens += gen.prompt_tokens
        res.completion_tokens += gen.completion_tokens
        return step


def majority_vote(answers: list[str | None]) -> str | None:
    """Plurality vote over non-None answers. Tie -> the tied answer given by the lowest agent index
    (deterministic, see DESIGN §6). All None -> None."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counts = Counter(valid)
    top = max(counts.values())
    for a in answers:  # first occurrence in agent order wins ties
        if a is not None and counts[a] == top:
            return a
    return None
