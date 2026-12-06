"""debate: agents = list of model aliases (repeat an alias for a homogeneous team), rounds R.
Round 1 = initial_prompt per agent (independent). Rounds 2..R: each agent gets debate_prompt with its own
round r-1 visible answer + all OTHER agents' round r-1 visible answers (fully connected, previous round only).
All agents in a round run concurrently. final = majority_vote over round-R answers.
Params: agents, rounds, temperature, update_rule ("default"|"evidence")."""
from __future__ import annotations

import asyncio

from madlab.methods.base import Method, majority_vote
from madlab.prompts import debate_prompt, initial_prompt
from madlab.types import Item, MethodResult


class Debate(Method):
    type_name = "debate"

    async def run(self, item: Item) -> MethodResult:
        res = self.new_result(item)
        aliases = list(self.params["agents"])
        rounds = int(self.params.get("rounds", 3))
        rule = self.params.get("update_rule", "default")
        prev: list[str] = []  # round r-1 VISIBLE content only (Generation.reasoning is never stored here)
        steps = []
        for r in range(1, rounds + 1):
            if r == 1:
                msgs = [initial_prompt(item) for _ in aliases]
            else:
                msgs = [
                    debate_prompt(item, prev[i], [prev[j] for j in range(len(aliases)) if j != i], rule)
                    for i in range(len(aliases))
                ]
            steps = await asyncio.gather(
                *(self._ask(res, item, a, msgs[i], agent=i, round=r) for i, a in enumerate(aliases))
            )
            prev = [s.content for s in steps]
        res.steps.sort(key=lambda s: (s.round, s.agent))
        res.final_answer = majority_vote([s.parsed_answer for s in steps])
        return res
