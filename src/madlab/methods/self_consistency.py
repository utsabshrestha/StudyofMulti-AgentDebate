"""self_consistency: k independent samples of initial_prompt (agent=i, round=1), final = majority_vote.
Params: model, k, temperature. Run with k=9 once; analysis derives SC@1..9 by sub-sampling."""
from __future__ import annotations

import asyncio

from madlab.methods.base import Method, majority_vote
from madlab.prompts import initial_prompt
from madlab.types import Item, MethodResult


class SelfConsistency(Method):
    type_name = "self_consistency"

    async def run(self, item: Item) -> MethodResult:
        res = self.new_result(item)
        alias, k = self.params["model"], int(self.params.get("k", 9))
        msgs = initial_prompt(item)
        steps = await asyncio.gather(*(self._ask(res, item, alias, msgs, agent=i, round=1) for i in range(k)))
        res.steps.sort(key=lambda s: (s.round, s.agent))
        res.final_answer = majority_vote([s.parsed_answer for s in steps])
        return res
