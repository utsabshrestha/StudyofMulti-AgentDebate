"""Method tests against a fake LLMClient (no network)."""
import asyncio
import re

from madlab.methods import REGISTRY
from madlab.methods.base import majority_vote
from madlab.prompts import initial_text
from madlab.types import Generation, Item

ITEM = Item(id="t/0", dataset="t", question="What is 2+2?", answer="4", answer_type="numeric")


class FakeClient:
    """Answers deterministically from the sample_key ".../a{agent}/r{round}". Visible content and hidden
    reasoning carry unique markers, so tests can check exactly what each prompt contains."""

    def __init__(self, answer_fn=lambda agent, rnd: agent + 1):
        self.calls = []
        self.answer_fn = answer_fn

    async def chat(self, alias, messages, *, temperature, sample_key="0", max_tokens=None):
        m = re.search(r"/a(\d+)/r(\d+)$", sample_key)
        a, r = int(m.group(1)), int(m.group(2))
        self.calls.append({"alias": alias, "agent": a, "round": r, "messages": messages})
        await asyncio.sleep(0)
        return Generation(
            content=f"VISIBLE-a{a}-r{r}\n#### {self.answer_fn(a, r)}",
            reasoning=f"HIDDEN-a{a}-r{r}",
            prompt_tokens=10, completion_tokens=5, reasoning_tokens=None,
            finish_reason="stop", served_model="fake", latency_s=0.0, cached=False,
        )


def run(mtype, params, client):
    method = REGISTRY[mtype]("m", client, params)
    return asyncio.run(method.run(ITEM))


def all_text(messages):
    return "\n".join(m["content"] for m in messages)


def test_debate_structure_and_visibility():
    c = FakeClient()
    res = run("debate", {"agents": ["x", "y", "z"], "rounds": 3}, c)
    assert len(c.calls) == 9 and res.n_calls == 9
    assert res.prompt_tokens == 90 and res.completion_tokens == 45
    assert [(s.round, s.agent) for s in res.steps] == [(r, a) for r in (1, 2, 3) for a in range(3)]
    assert [s.model for s in res.steps[:3]] == ["x", "y", "z"]
    # rounds run in sequence: every round-r call happens after all round-(r-1) calls
    assert [c_["round"] for c_ in c.calls] == sorted(c_["round"] for c_ in c.calls)

    for call in c.calls:
        a, r = call["agent"], call["round"]
        text = all_text(call["messages"])
        assert "HIDDEN" not in text  # never any hidden reasoning
        if r == 1:
            assert call["messages"] == [{"role": "user", "content": initial_text(ITEM)}]
            continue
        msgs = call["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
        assert msgs[1]["content"].startswith(f"VISIBLE-a{a}-r{r - 1}")  # own previous answer
        others = [j for j in range(3) if j != a]
        for k, j in enumerate(others):  # anonymous, in index order, skipping self
            assert f"[Agent {k + 1}]\nVISIBLE-a{j}-r{r - 1}" in msgs[2]["content"]
        assert "[Agent 3]" not in msgs[2]["content"]
        assert f"VISIBLE-a{a}-r{r - 1}" not in msgs[2]["content"]  # self not repeated among "others"
        assert f"-r{r - 2}" not in text or r == 2  # short memory: only the previous round
        assert "Using these solutions as additional information" in msgs[2]["content"]


def test_debate_evidence_rule():
    c = FakeClient()
    run("debate", {"agents": ["x"] * 3, "rounds": 2, "update_rule": "evidence"}, c)
    r2 = [call for call in c.calls if call["round"] == 2]
    assert len(r2) == 3
    for call in r2:
        assert "Change your answer ONLY if you can point to a specific error" in call["messages"][2]["content"]
        assert "Using these solutions" not in call["messages"][2]["content"]


def test_reflection_isolated_homogeneous():
    c = FakeClient()
    res = run("self_reflection", {"model": "x", "n_agents": 3, "rounds": 3}, c)
    assert len(c.calls) == 9 and res.n_calls == 9
    assert [(s.round, s.agent) for s in res.steps] == [(r, a) for r in (1, 2, 3) for a in range(3)]
    for call in c.calls:
        a, r = call["agent"], call["round"]
        text = all_text(call["messages"])
        assert "HIDDEN" not in text
        for j in range(3):
            if j != a:
                assert f"-a{j}-" not in text  # never sees another agent
        if r >= 2:
            assert call["messages"][1]["content"].startswith(f"VISIBLE-a{a}-r{r - 1}")
            assert call["messages"][2]["content"].startswith("Review your solution above carefully")


def test_reflection_mixed_team_uses_each_agents_model():
    c = FakeClient()
    res = run("self_reflection", {"agents": ["x", "y", "z"], "rounds": 3}, c)
    assert len(c.calls) == 9
    for call in c.calls:
        assert call["alias"] == ["x", "y", "z"][call["agent"]]
    assert {s.model for s in res.steps if s.agent == 1} == {"y"}


def test_single_and_sc_call_counts():
    c = FakeClient()
    assert run("single", {"model": "x"}, c).n_calls == 1
    c = FakeClient(answer_fn=lambda a, r: 7 if a in (3, 5) else a)
    res = run("self_consistency", {"model": "x", "k": 9}, c)
    assert res.n_calls == 9 and len({call["agent"] for call in c.calls}) == 9
    assert res.final_answer == "7"  # the only answer given twice


def test_tie_breaking():
    assert majority_vote(["3", "1", "2"]) == "3"  # all differ -> lowest agent index
    assert majority_vote(["2", "1", "1", "2"]) == "2"  # 2-2 tie -> answer of agent 0
    assert majority_vote([None, "5", "6"]) == "5"  # None skipped
    assert majority_vote(["1", "2", "2"]) == "2"  # real plurality beats index
    assert majority_vote([None, None]) is None
    # through a method: final-round answers all differ -> agent 0's answer
    c = FakeClient(answer_fn=lambda a, r: 10 * r + a)
    res = run("debate", {"agents": ["x"] * 3, "rounds": 3}, c)
    assert res.final_answer == "30"


class KeyRecorder(FakeClient):
    def __init__(self, finish_reason="stop"):
        super().__init__()
        self.keys = []
        self.finish_reason = finish_reason

    async def chat(self, alias, messages, *, temperature, sample_key="0", max_tokens=None):
        self.keys.append(sample_key)
        gen = await super().chat(alias, messages, temperature=temperature, sample_key=sample_key)
        gen.finish_reason = self.finish_reason
        return gen


def test_round1_sample_keys_shared_across_methods():
    """DESIGN §6: round-1 answers are shared (same cache key) across methods; later rounds are not."""
    keys = {}
    for mtype, params in [("debate", {"agents": ["x"] * 3, "rounds": 3}),
                          ("self_reflection", {"model": "x", "n_agents": 3, "rounds": 3}),
                          ("self_consistency", {"model": "x", "k": 9})]:
        c = KeyRecorder()
        asyncio.run(REGISTRY[mtype](f"name_{mtype}", c, params).run(ITEM))
        keys[mtype] = set(c.keys)
    r1 = {f"shared/{ITEM.id}/a{i}/r1" for i in range(3)}
    assert r1 <= keys["debate"] and r1 <= keys["self_reflection"] and r1 <= keys["self_consistency"]
    assert not (keys["debate"] - r1) & (keys["self_reflection"] - r1)  # rounds >= 2 never shared


def test_truncated_generation_is_unparseable():
    c = KeyRecorder(finish_reason="length")
    res = run("single", {"model": "x"}, c)
    assert res.steps[0].parsed_answer is None and res.steps[0].finish_reason == "length"
    assert res.final_answer is None
