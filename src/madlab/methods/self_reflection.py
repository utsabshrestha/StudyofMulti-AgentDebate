"""self_reflection ("isolated self-correction" control — the paper's key baseline):
n_agents agents, each: round 1 = initial_prompt; rounds 2..R = reflection_prompt(own previous only).
Agents never see each other. final = majority_vote over round-R answers.
With n_agents=3, rounds=3 it makes exactly the same number of calls as debate 3x3.

Params: rounds, temperature, and EITHER model + n_agents (homogeneous) OR agents: [aliases] (mixed team;
agent i self-corrects with its own model)."""
from __future__ import annotations

import asyncio

from madlab.methods.base import Method, majority_vote
from madlab.prompts import initial_prompt, reflection_prompt
from madlab.types import Item, MethodResult


def agent_aliases(params: dict) -> list[str]:
    if "agents" in params:
        if "model" in params or "n_agents" in params:
            raise ValueError("give either `agents` or `model` + `n_agents`, not both")
        return list(params["agents"])
    return [params["model"]] * int(params["n_agents"])


class SelfReflection(Method):
    type_name = "self_reflection"

    async def run(self, item: Item) -> MethodResult:
        res = self.new_result(item)
        aliases = agent_aliases(self.params)
        rounds = int(self.params.get("rounds", 3))
        prev: list[str] = []
        steps = []
        for r in range(1, rounds + 1):
            if r == 1:
                msgs = [initial_prompt(item) for _ in aliases]
            else:
                msgs = [reflection_prompt(item, prev[i]) for i in range(len(aliases))]
            steps = await asyncio.gather(
                *(self._ask(res, item, a, msgs[i], agent=i, round=r) for i, a in enumerate(aliases))
            )
            prev = [s.content for s in steps]
        res.steps.sort(key=lambda s: (s.round, s.agent))
        res.final_answer = majority_vote([s.parsed_answer for s in steps])
        return res
