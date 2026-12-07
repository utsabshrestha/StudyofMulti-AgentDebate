"""Tests for analysis/ on tiny hand-made results (no network, no real runs)."""
from __future__ import annotations

import json
import math

import pytest
import yaml

from analysis import metrics as M
from analysis import tables as T
from analysis.data import load_run, method_infos


# ----------------------------------------------------------------------------------------------- SC@k
def _is(gold):
    return lambda a: a == gold


def test_sck_exact_subsets_with_ties():
    s = ["A", "B", "A"]
    assert M.sc_at_k_item(s, _is("A"), 1) == pytest.approx(2 / 3)
    # subsets: (0,1)=[A,B] tie->A ok; (0,2)=[A,A] ok; (1,2)=[B,A] tie->B (lowest index in subset) wrong
    assert M.sc_at_k_item(s, _is("A"), 2) == pytest.approx(2 / 3)
    assert M.sc_at_k_item(s, _is("A"), 3) == 1.0


def test_sck_unparseable_samples_are_ignored_by_vote():
    s = ["B", None, "A"]
    # (0,1)=[B,None]->B wrong; (0,2)=[B,A] tie->B wrong; (1,2)=[None,A]->A right
    assert M.sc_at_k_item(s, _is("A"), 2) == pytest.approx(1 / 3)
    assert M.sc_at_k_item([None, None], _is("A"), 2) == 0.0


def test_sck_k_equals_K_is_the_runner_vote():
    s = ["7", "3", "3", "7", "5"]
    assert M.sc_at_k_item(s, _is("7"), 5) == 1.0  # 7 and 3 tie at 2; 7 appears first
    with pytest.raises(ValueError):
        M.sc_at_k_item(s, _is("7"), 6)


# ----------------------------------------------------------------------------------------------- flips
def test_conditional_flip_rates():
    corr = [[True, True, False],
            [False, True, False],
            [False, True, True]]
    f = M.flip_counts(corr)
    assert f[2] == {"CW": 1, "CC": 1, "WW": 1}
    assert f[3] == {"WW": 1, "CC": 1, "WC": 1}
    row = T._flip_row({}, [f[2] + f[3]], None)  # one item
    assert row["harmful_rate"] == pytest.approx(1 / 3)   # C at r-1: CC,CW,CC -> 1 of 3 became W
    assert row["helpful_rate"] == pytest.approx(1 / 3)   # W at r-1: WW,WW,WC -> 1 of 3 became C
    assert row["share_CW"] == pytest.approx(1 / 6)


def test_unparseable_and_truncated_count_as_wrong(tmp_path):
    rec = {"item_id": "x/1", "dataset": "gsm_hard", "gold": "5", "final_answer": "5", "correct": True,
           "n_calls": 2, "prompt_tokens": 2, "completion_tokens": 2, "error": None,
           "steps": [{"agent": 0, "model": "m", "round": 1, "parsed_answer": "5", "prompt_tokens": 1,
                      "completion_tokens": 1, "finish_reason": "stop"},
                     {"agent": 0, "model": "m", "round": 2, "parsed_answer": None, "prompt_tokens": 1,
                      "completion_tokens": 1, "finish_reason": "length"}]}
    from analysis.data import _to_rec
    x = _to_rec(rec, "numeric")
    assert x.corr == [[True], [False]]
    assert M.flip_counts(x.corr)[2] == {"CW": 1}


# ----------------------------------------------------------------------------------------------- conformity
def test_conformity_tie_rule_excludes_disagreeing_peers():
    # all three differ -> no agent has agreeing peers -> nothing qualifies
    assert M.conformity_counts([["A", "B", "C"], ["A", "A", "A"]]) == {2: (0, 0)}
    # agent 0 vs peers (B, B): qualifies and adopts. Agents 1, 2 see peers (A, B) that disagree -> excluded.
    assert M.conformity_counts([["A", "B", "B"], ["B", "B", "B"]]) == {2: (1, 1)}
    # qualifies but does not adopt
    assert M.conformity_counts([["A", "B", "B"], ["A", "B", "B"]]) == {2: (1, 0)}
    # unparseable peers never "agree"; an unparseable agent counts as differing from agreeing peers
    assert M.conformity_counts([["A", None, None], ["A", "A", "A"]]) == {2: (0, 0)}
    assert M.conformity_counts([[None, "B", "B"], ["B", "B", "B"]]) == {2: (1, 1)}
    # agent already agreeing with its peers is not a conformity case
    assert M.conformity_counts([["B", "B", "B"], ["A", "B", "B"]]) == {2: (0, 0)}
    # two transitions are keyed separately
    assert M.conformity_counts([["A", "B", "B"], ["A", "B", "B"], ["B", "B", "B"]]) == {2: (1, 0), 3: (1, 1)}


# ----------------------------------------------------------------------------------------------- oracle gap etc.
def test_oracle_gap():
    assert M.oracle_gap_item([[False, False, True], [False, False, False]], final_correct=False) is True
    assert M.oracle_gap_item([[False, False, True], [False, False, False]], final_correct=True) is False
    assert M.oracle_gap_item([[False, False, False], [False, False, False]], final_correct=False) is False


def test_tie_and_unanimity():
    assert M.has_tie(["A", "B", "C"]) and M.has_tie(["A", "B", None])
    assert not M.has_tie(["A", "A", "B"]) and not M.has_tie(["A", None, None]) and not M.has_tie([None, None])
    assert M.unanimous(["A", "A", "A"])
    assert not M.unanimous(["A", "A", None]) and not M.unanimous(["A", "A", "B"])


# ----------------------------------------------------------------------------------------------- statistics
def test_mcnemar_known_table():
    # 8 pairs where only A is right, 2 where only B is right (plus concordant pairs that must not matter)
    a = [True] * 8 + [False] * 2 + [True] * 5 + [False] * 3
    b = [False] * 8 + [True] * 2 + [True] * 5 + [False] * 3
    a_only, b_only, p = M.mcnemar_exact(a, b)
    assert (a_only, b_only) == (8, 2)
    assert p == pytest.approx(112 / 1024)  # 2 * P(X >= 8), X ~ Bin(10, 0.5) = 2 * (45 + 10 + 1) / 1024
    assert M.mcnemar_exact([True, False], [True, False])[2] == 1.0


def test_bootstrap_deterministic_and_paired():
    x = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    m, lo, hi = M.bootstrap_ci(x)
    assert m == 0.7 and lo <= m <= hi
    assert M.bootstrap_ci(x) == (m, lo, hi)  # seed 0 -> reproducible
    assert M.paired_bootstrap(x, x) == (0.0, 0.0, 0.0)
    # stratified: every resample keeps the stratum sizes, so a constant-per-stratum vector has zero width
    m, lo, hi = M.bootstrap_ci([1, 1, 0, 0, 0, 0], strata=["a", "a", "b", "b", "b", "b"])
    assert lo == hi == pytest.approx(1 / 3)


def test_cluster_bootstrap_ratio():
    # point estimate is the pooled ratio sum(num)/sum(den), not the mean of per-item ratios
    m, lo, hi = M.cluster_bootstrap_ratio([1, 0, 2, 0], [1, 3, 2, 0])
    assert m == pytest.approx(3 / 6) and lo <= m <= hi
    assert M.cluster_bootstrap_ratio([1, 0, 2, 0], [1, 3, 2, 0]) == (m, lo, hi)  # seed 0 -> reproducible
    # every item has the same rate -> every resample has that rate -> zero-width CI
    assert M.cluster_bootstrap_ratio([1, 2, 3], [2, 4, 6]) == pytest.approx((0.5, 0.5, 0.5))
    assert all(math.isnan(v) for v in M.cluster_bootstrap_ratio([0, 0], [0, 0]))
    assert all(math.isnan(v) for v in M.cluster_bootstrap_ratio([], []))
    with pytest.raises(ValueError):
        M.cluster_bootstrap_ratio([1], [1, 2])


def test_cluster_bootstrap_wider_than_wilson_when_agents_correlated():
    # 40 items x 3 agents, perfectly correlated within an item (all 3 flip or none): effectively 40 cases, not 120.
    # Wilson treats the 120 agent-rounds as independent and is too narrow; the item-level bootstrap is not.
    num = [3] * 10 + [0] * 30
    den = [3] * 40
    m, lo, hi = M.cluster_bootstrap_ratio(num, den)
    w_lo, w_hi = M.wilson(sum(num), sum(den))
    assert m == pytest.approx(0.25)
    assert (hi - lo) > 1.4 * (w_hi - w_lo)


def test_cluster_bootstrap_stratified():
    # stratum a: rate 1, stratum b: rate 0, equal den -> pooled rate is fixed by the strata sizes
    m, lo, hi = M.cluster_bootstrap_ratio([1, 1, 0, 0], [1, 1, 1, 1], strata=["a", "a", "b", "b"])
    assert m == lo == hi == pytest.approx(0.5)


def test_wilson():
    lo, hi = M.wilson(5, 10)
    assert lo < 0.5 < hi
    assert all(math.isnan(v) for v in M.wilson(0, 0))


# ----------------------------------------------------------------------------------------------- config -> conditions
def test_condition_labels_from_config():
    cfg = {"models": {"q": {"thinking": False}, "q_think": {"thinking": True}, "g": {}},
           "methods": [
               {"name": "sc9_q", "type": "self_consistency", "model": "q", "k": 9},
               {"name": "r_q", "type": "self_reflection", "model": "q", "n_agents": 3, "rounds": 3},
               {"name": "deb", "type": "debate", "agents": ["q", "q", "q"], "rounds": 3},
               {"name": "deb_x", "type": "debate", "agents": ["q", "q", "q"], "rounds": 3, "update_rule": "evidence"},
               {"name": "t", "type": "debate", "agents": ["q_think"] * 3, "rounds": 3},
               {"name": "mix", "type": "self_reflection", "agents": ["g", "q"], "rounds": 3},
           ]}
    mi = method_infos(cfg)
    assert mi["sc9_q"].condition == "q×3" and mi["sc9_q"].kind == "sc" and mi["sc9_q"].k == 9
    assert mi["r_q"].condition == "q×3" and mi["r_q"].kind == "refl"
    assert mi["deb_x"].kind == "debate_evd" and mi["deb"].kind == "debate"
    assert mi["t"].condition == "q-think×3"
    assert mi["mix"].condition == "mixed(g,q)" and mi["mix"].cond_short == "mixed"


# ----------------------------------------------------------------------------------------------- end to end
def _step(agent, rnd, ans, finish="stop"):
    return {"agent": agent, "model": "q", "round": rnd, "parsed_answer": ans, "content": "",
            "prompt_tokens": 10 * rnd, "completion_tokens": 5, "finish_reason": finish}


def _result(item, method, mtype, gold, grid, final):
    steps = [_step(a, r + 1, ans) for r, row in enumerate(grid) for a, ans in enumerate(row)]
    return {"item_id": item, "dataset": "gsm_hard", "method": method, "method_type": mtype,
            "final_answer": final, "gold": gold, "correct": final == gold, "steps": steps, "n_calls": len(steps),
            "prompt_tokens": sum(s["prompt_tokens"] for s in steps),
            "completion_tokens": sum(s["completion_tokens"] for s in steps), "error": None}


@pytest.fixture
def tiny_run(tmp_path):
    d = tmp_path / "tiny"
    d.mkdir()
    cfg = {"run_name": "tiny", "models": {"q": {"thinking": False}},
           "datasets": [{"name": "gsm_hard", "n": 3, "seed": 0}],
           "methods": [{"name": "sc3_q", "type": "self_consistency", "model": "q", "k": 3},
                       {"name": "refl_q", "type": "self_reflection", "model": "q", "n_agents": 3, "rounds": 2},
                       {"name": "deb_q", "type": "debate", "agents": ["q", "q", "q"], "rounds": 2}]}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    r1 = {"i1": ["1", "2", "2"], "i2": ["5", "5", "5"], "i3": ["7", "8", "9"]}
    gold = {"i1": "1", "i2": "5", "i3": "9"}
    sc = [_result(i, "sc3_q", "self_consistency", gold[i], [r1[i]], M.vote(r1[i])) for i in r1]
    refl_r2 = {"i1": ["1", "2", "2"], "i2": ["5", "5", "6"], "i3": ["7", "8", "9"]}
    deb_r2 = {"i1": ["2", "2", "2"], "i2": ["5", "5", "5"], "i3": ["9", "9", "9"]}
    refl = [_result(i, "refl_q", "self_reflection", gold[i], [r1[i], refl_r2[i]], M.vote(refl_r2[i])) for i in r1]
    deb = [_result(i, "deb_q", "debate", gold[i], [r1[i], deb_r2[i]], M.vote(deb_r2[i])) for i in r1]
    for name, recs in (("sc3_q", sc), ("refl_q", refl), ("deb_q", deb)):
        text = "\n".join(json.dumps(r) for r in recs) + "\n{\"truncated line"  # a half-written last line
        (d / f"gsm_hard__{name}.jsonl").write_text(text)
    return load_run("tiny", raw_dir=tmp_path)


def test_end_to_end_tables(tiny_run):
    run = tiny_run
    assert {k: len(v) for k, v in run.results.items()} == {("gsm_hard", n): 3 for n in ("sc3_q", "refl_q", "deb_q")}
    main = T.main_table(run)
    acc = dict(zip(main.kind, main.accuracy))
    assert acc["sc"] == pytest.approx(1 / 3)       # i1 -> 2 (wrong), i2 -> 5 (right), i3 tie -> 7 (wrong)
    assert acc["refl"] == pytest.approx(1 / 3)
    assert acc["debate"] == pytest.approx(2 / 3)   # i2, i3 right
    assert acc["single_derived"] == pytest.approx(2 / 3)  # sample 0: 1, 5, 7

    sck = T.sck_table(run)
    assert sck[sck.k == 3].accuracy.iloc[0] == pytest.approx(acc["sc"])
    assert not run.warnings

    br = T.by_round_table(run)
    r1 = br[br["round"] == 1].set_index("kind").accuracy
    assert r1["refl"] == r1["debate"]  # shared round 1 -> identical starting accuracy

    fl = T.flips_table(run)
    d = fl[(fl.kind == "debate") & (fl.transition == "pooled")].iloc[0]
    # debate r1->r2 correctness: i1 [T,F,F]->[F,F,F]: CW + 2 WW; i2 all CC; i3 [F,F,T]->[T,T,T]: 2 WC + CC
    assert (d.n_CC, d.n_CW, d.n_WC, d.n_WW) == (4, 1, 2, 2)
    assert d.harmful_rate == pytest.approx(1 / 5) and d.helpful_rate == pytest.approx(2 / 4)
    for col in ("harmful", "helpful"):  # cluster-bootstrap CI columns exist and bracket the point estimate
        assert d[f"{col}_ci_lo"] <= d[f"{col}_rate"] <= d[f"{col}_ci_hi"]

    conf = T.conformity_table(run, fl).set_index("kind")
    # debate: i1 agent0 (peers 2,2) adopts; i2 none differ; i3 all differ -> excluded
    assert conf.loc["debate", "conf_n_qualifying"] == 1 and conf.loc["debate", "conformity"] == 1.0
    assert conf.loc["refl", "conf_n_qualifying"] == 1 and conf.loc["refl", "conformity"] == 0.0
    # oracle gap: debate i1 (agent 0 was right in round 1, final wrong)
    assert conf.loc["debate", "oracle_gap"] == pytest.approx(1 / 3)
    assert conf.loc["debate", "unanimity"] == 1.0

    paired = T.paired_table(run).set_index("comparison")
    p = paired.loc["debate - refl"]
    assert p["diff"] == pytest.approx(1 / 3) and (p.n_a_only, p.n_b_only) == (1, 0) and p.mcnemar_p == 1.0


# ----------------------------------------------------------------------------------------------- handoff 005
from analysis import extra as X  # noqa: E402
from analysis.data import ItemRec  # noqa: E402


def test_contested_filter_unparseable_is_its_own_answer():
    assert not X.contested(["7", "7", "7"])
    assert X.contested(["7", "7", "8"])
    assert X.contested(["7", "7", None])          # None differs from "7"
    assert X.contested([None, None, None])        # None is never equal to another None
    assert X.contested(["A", "B", "C"])


def test_holm_known_vector():
    # sorted p: .01*4=.04, .02*3=.06, .03*2=.06 (monotone), .04*1=.04 -> max-so-far .06
    adj = M.holm([0.04, 0.01, 0.03, 0.02])
    assert adj == pytest.approx([0.06, 0.04, 0.06, 0.06])
    adj = M.holm([0.5, float("nan"), 0.001])       # NaN stays out of the family (m = 2)
    assert adj[0] == pytest.approx(0.5) and math.isnan(adj[1]) and adj[2] == pytest.approx(0.002)
    assert M.holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])  # 0.8*2 capped at 1; monotone


def test_holm_column_only_pooled_rows():
    import pandas as pd
    df = pd.DataFrame({"dataset": ["pooled", "gsm_hard", "pooled"], "mcnemar_p": [0.01, 0.001, 0.04]})
    out = X.holm_column(df)
    assert out[0] == pytest.approx(0.02) and math.isnan(out[1]) and out[2] == pytest.approx(0.04)


def test_sign_test_equals_mcnemar_on_binary():
    a = [1, 1, 1, 0, 1, 0, 1, 1]
    b = [0, 0, 1, 0, 0, 1, 0, 1]
    assert M.sign_test(a, b) == M.mcnemar_exact([bool(v) for v in a], [bool(v) for v in b])


def _item(ans, gold, final):
    corr = [[a == gold for a in row] for row in ans]
    return ItemRec(item_id="t/1", dataset="gsm_hard", gold=gold, atype="numeric", final=final, correct=final == gold,
                   ans=ans, corr=corr, finish=[[""] * 3] * len(ans), pt=[[0] * 3] * len(ans),
                   ct=[[0] * 3] * len(ans), n_calls=9, prompt_tokens=0, completion_tokens=0)


def test_per_member_attribution():
    # agent 1 is the lone dissenter at r1 (wrong) and adopts its agreeing peers' answer at r2 (conformity 1/1,
    # helpful flip); agent 2 flips C->W at r3. The final answer equals agents 0 and 2's round-1 answer.
    ans = [["5", "9", "5"],
           ["5", "5", "5"],
           ["5", "5", "4"]]
    x = _item(ans, gold="5", final="5")
    assert X.conformity_counts_agent(ans, 1) == (1, 1)
    assert X.conformity_counts_agent(ans, 0) == (0, 0)
    assert X.conformity_counts_agent(ans, 2) == (0, 0)
    # per-agent counts add up to the team-level DESIGN §8 counts
    team = M.conformity_counts(ans)
    assert sum(X.conformity_counts_agent(ans, i)[0] for i in range(3)) == sum(q for q, _ in team.values())
    assert X.flip_counts_agent(x.corr, 1) == {"WC": 1, "CC": 1}
    assert X.flip_counts_agent(x.corr, 2) == {"CC": 1, "CW": 1}
    rows = X._member_rows({}, [x], ["g", "o", "q"], None, {"t/1"})
    by = {r["member"]: r for r in rows}
    assert by["g"]["r1_win_share"] == 1.0 and by["o"]["r1_win_share"] == 0.0 and by["q"]["r1_win_share"] == 1.0
    assert by["o"]["helpful_rate"] == 1.0 and by["q"]["harmful_rate"] == pytest.approx(0.5)
    assert by["o"]["n_r1_alone"] == 1 and by["o"]["n_r1_alone_won"] == 0
    assert by["g"]["n_r1_alone"] == 0                      # "5" is shared with agent 2
    assert X.vote_correct(ans[0], x.corr[0]) is True
