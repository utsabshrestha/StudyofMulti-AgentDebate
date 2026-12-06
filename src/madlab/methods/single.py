"""single: one call with initial_prompt; final = its parsed answer."""
from __future__ import annotations

from madlab.methods.base import Method
from madlab.prompts import initial_prompt
from madlab.types import Item, MethodResult


class Single(Method):
    type_name = "single"

    async def run(self, item: Item) -> MethodResult:
        res = self.new_result(item)
        step = await self._ask(res, item, self.params["model"], initial_prompt(item), agent=0, round=1)
        res.final_answer = step.parsed_answer
        return res
