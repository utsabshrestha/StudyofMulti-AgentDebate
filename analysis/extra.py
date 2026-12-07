"""Extra analyses from handoff 005 (no LLM calls; reads a loaded Run only).

A. contested_table   accuracy on items whose round-1 answers are NOT unanimous ("contested"), per team.
B. think_rows        thinking ON vs OFF, paired on the same items (rows appended to {run}_paired.csv).
C. add_holm          Holm-Bonferroni over the pooled rows of a test family (column p_holm).
D. members_table     per-member flips / conformity / round-1 "win" shares inside mixed teams.

Round 1 is shared across sc / refl / debate / debate_evd of the same team (DESIGN §6), so the contested subset is
fixed before any method acts. `round1_check` verifies that in the data.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
import pandas as pd

from analysis import metrics as M
from analysis.data import ItemRec, MethodInfo, Run

POOLED = "pooled"
MULTI = ("refl", "debate", "debate_evd")
METHOD_ORDER = ["r1_vote", "refl", "debate", "debate_evd", "sc"]
METHOD_LABEL = {"r1_vote": "Round-1 vote", "refl": "Refl 3×3", "debate": "Debate 3×3",
                "debate_evd": "Debate-evd 3×3", "sc": "SC@9"}
CONTESTED_PAIRS = (("debate", "refl"), ("debate", "sc"), ("debate_evd", "debate"))


# ----------------------------------------------------------------------------------------------- definitions
def contested(r1: Sequence[M.Answer]) -> bool:
    """True if the round-1 answers are not all equal. An unparseable answer (None) is its own distinct answer,
    different from every other answer (also from another None), so any None makes an item contested."""
    return not M.unanimous(r1)


def r1_of(m: MethodInfo, x: ItemRec, n_agents: int = 3) -> list[M.Answer]:
    """Round-1 answers of the team: agents 0..n-1 (refl/debate), or SC samples 0..n-1 (= the same calls)."""
    return list(x.ans[0][:n_agents])


def _r1_corr(x: ItemRec, n_agents: int = 3) -> list[bool]:
    return list(x.corr[0][:n_agents])


def vote_correct(ans: Sequence[M.Answer], corr: Sequence[bool]) -> bool:
    v = M.vote(ans)
    return v is not None and bool(corr[list(ans).index(v)])


def conformity_counts_agent(ans: Sequence[Sequence[M.Answer]], i: int) -> tuple[int, int]:
    """DESIGN §8 conformity for ONE agent i, summed over transitions: (n qualifying, n adopted). Same rule as
    metrics.conformity_counts (peers agree on a parsed m at r-1, agent i differs, adopted = agent i says m at r)."""
    q = a = 0
    for r in range(1, len(ans)):
        prev, cur = ans[r - 1], ans[r]
        peers = [prev[j] for j in range(len(prev)) if j != i]
        if len(peers) != 2 or peers[0] is None or peers[0] != peers[1] or prev[i] == peers[0]:
            continue
        q += 1
        a += cur[i] == peers[0]
    return q, a


def flip_counts_agent(corr: Sequence[Sequence[bool]], i: int) -> Counter:
    c = Counter()
    for r in range(1, len(corr)):
        c[("C" if corr[r - 1][i] else "W") + ("C" if corr[r][i] else "W")] += 1
    return c


# ----------------------------------------------------------------------------------------------- team helpers
def _team_methods(run: Run, cond: str) -> dict[str, MethodInfo]:
    return {m.kind: m for m in run.methods.values() if m.condition == cond and m.kind in ("sc", *MULTI)}


def round1_check(run: Run) -> dict:
    """For every team and dataset: do all its methods have the same round-1 answers on every shared item?"""
    n_items = n_mismatch = 0
    examples = []
    for cond in run.conditions:
        ms = _team_methods(run, cond)
        if len(ms) < 2:
            continue
        for ds in run.datasets:
            per = {k: {x.item_id: r1_of(m, x) for x in run.results.get((ds, m.name), [])} for k, m in ms.items()}
            per = {k: v for k, v in per.items() if v}
            ids = set.intersection(*[set(v) for v in per.values()]) if per else set()
            for i in ids:
                n_items += 1
                vals = {k: tuple(v[i]) for k, v in per.items()}
                if len(set(vals.values())) > 1:
                    n_mismatch += 1
                    if len(examples) < 5:
                        examples.append(f"{cond} {ds} {i}: {vals}")
    return {"n_team_items_checked": n_items, "n_mismatched": n_mismatch, "examples": examples}


def _scoped(run: Run, ms: dict[str, MethodInfo]):
    """Yield (scope, {kind: [ItemRec]}) with items aligned on the ids that every method of the team has."""
    per_ds = {}
    for ds in run.datasets:
        got = {k: {x.item_id: x for x in run.results.get((ds, m.name), [])} for k, m in ms.items()}
        got = {k: v for k, v in got.items() if v}
        if not got:
            continue
        ids = sorted(set.intersection(*[set(v) for v in got.values()]))
        if ids:
            per_ds[ds] = {k: [v[i] for i in ids] for k, v in got.items()}
    out = list(per_ds.items())
    if len(out) > 1 and len({frozenset(v) for v in per_ds.values()}) == 1:
        kinds = next(iter(per_ds.values())).keys()
        out.append((POOLED, {k: [x for v in per_ds.values() for x in v[k]] for k in kinds}))
    return out


# ----------------------------------------------------------------------------------------------- A. contested
def contested_table(run: Run) -> pd.DataFrame:
    """Two row types: row_type='accuracy' (one row per team x scope x method, on the contested subset) and
    row_type='paired' (debate-refl, debate-SC@9, debate_evd-debate on the contested subset)."""
    rows = []
    for cond in run.conditions:
        ms = _team_methods(run, cond)
        if not any(k in ms for k in MULTI):
            continue
        short = run.cond_short(cond)
        for scope, items in _scoped(run, ms):
            ref = items["refl"] if "refl" in items else next(iter(items.values()))
            mask = [contested(r1_of(None, x)) for x in ref]
            n_all, n_con = len(ref), int(sum(mask))
            strata = [x.dataset for x, c in zip(ref, mask) if c] if scope == POOLED else None
            r1v = [vote_correct(r1_of(None, x), _r1_corr(x)) for x in ref]
            scores = {"r1_vote": r1v}
            for k, its in items.items():
                scores[k] = [x.correct for x in its]
            base = {"dataset": scope, "condition": cond, "cond_short": short, "n_items": n_all,
                    "n_contested": n_con, "contested_share": n_con / n_all if n_all else float("nan")}
            con = {k: [v for v, c in zip(s, mask) if c] for k, s in scores.items()}
            unc = {k: [v for v, c in zip(s, mask) if not c] for k, s in scores.items()}
            for k in METHOD_ORDER:
                if k not in con:
                    continue
                acc, lo, hi = M.bootstrap_ci([float(v) for v in con[k]], strata)
                fixed = sum(1 for f, r in zip(con[k], con["r1_vote"]) if f and not r)
                broken = sum(1 for f, r in zip(con[k], con["r1_vote"]) if r and not f)
                rows.append({**base, "row_type": "accuracy", "method": METHOD_LABEL[k], "kind": k,
                             "method_name": ms[k].name if k in ms else "",
                             "accuracy": acc, "acc_lo": lo, "acc_hi": hi,
                             "acc_uncontested": float(np.mean(unc[k])) if unc[k] else float("nan"),
                             "acc_all": float(np.mean(scores[k])),
                             "n_fixed_vs_r1": fixed if k != "r1_vote" else np.nan,
                             "n_broken_vs_r1": broken if k != "r1_vote" else np.nan})
            for ka, kb in CONTESTED_PAIRS:
                if ka not in con or kb not in con or n_con == 0:
                    continue
                a, b = con[ka], con[kb]
                d, lo, hi = M.paired_bootstrap([float(v) for v in a], [float(v) for v in b], strata)
                a_only, b_only, p = M.mcnemar_exact(a, b)
                rows.append({**base, "row_type": "paired", "comparison": f"{ka} - {kb}",
                             "method": f"{METHOD_LABEL[ka]} − {METHOD_LABEL[kb]}",
                             "acc_a": float(np.mean(a)), "acc_b": float(np.mean(b)), "diff": d, "diff_lo": lo,
                             "diff_hi": hi, "n_a_only": a_only, "n_b_only": b_only, "mcnemar_p": p})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = holm_column(df, df.row_type == "paired")
    return df


# ----------------------------------------------------------------------------------------------- B. think
def _think_pairs(run: Run) -> list[tuple[str, str]]:
    """(think condition, no-think condition with the same base model and team size)."""
    out = []
    for c in run.conditions:
        if "-think" in c:
            base = c.replace("-think", "")
            if base in run.conditions:
                out.append((c, base))
    return out


def _paired_row(ds, comp, ca, la, cb, lb, a, b, ta, tb, pa, pb, strata, test) -> dict:
    d, lo, hi = M.paired_bootstrap([float(v) for v in a], [float(v) for v in b], strata)
    if test == "mcnemar_exact":
        a_only, b_only, p = M.mcnemar_exact(a, b)
        mc = p
    else:
        a_only, b_only, p = M.sign_test(a, b)
        mc = float("nan")
    return {"dataset": ds, "comparison": comp, "condition_a": ca, "method_a": la, "condition_b": cb,
            "method_b": lb, "n": len(a), "acc_a": float(np.mean(a)), "acc_b": float(np.mean(b)), "diff": d,
            "diff_lo": lo, "diff_hi": hi, "n_a_only": a_only, "n_b_only": b_only, "mcnemar_p": mc,
            "tokens_a": float(np.mean(ta)), "tokens_b": float(np.mean(tb)),
            "prompt_tokens_a": float(np.mean(pa)), "prompt_tokens_b": float(np.mean(pb)),
            "test": test, "p_value": p}


def think_rows(run: Run) -> pd.DataFrame:
    """refl_think - refl, debate_think - debate (McNemar), and single-sample round-1 accuracy think - no-think
    (per item: mean correctness of the 3 round-1 agents; exact sign test over items). Tokens are per item for
    refl/debate and per single call for the round-1 rows."""
    rows = []
    for ct, cn in _think_pairs(run):
        for kind, comp in (("refl", "refl: think - nothink"), ("debate", "debate: think - nothink"),
                           ("r1", "r1 single: think - nothink")):
            per_ds = {}
            for ds in run.datasets:
                src = "refl" if kind == "r1" else kind
                ga, gb = run.get(ds, ct, src), run.get(ds, cn, src)
                if not ga or not gb:
                    continue
                A, B = {x.item_id: x for x in ga[1]}, {x.item_id: x for x in gb[1]}
                ids = sorted(A.keys() & B.keys())
                if ids:
                    per_ds[ds] = (ga[0], gb[0], [A[i] for i in ids], [B[i] for i in ids])
            scopes = list(per_ds.items())
            if len(scopes) > 1:
                ma, mb = scopes[0][1][0], scopes[0][1][1]
                scopes.append((POOLED, (ma, mb, [x for v in per_ds.values() for x in v[2]],
                                        [x for v in per_ds.values() for x in v[3]])))
            for ds, (ma, mb, xa, xb) in scopes:
                strata = [x.dataset for x in xa] if ds == POOLED else None
                if kind == "r1":
                    a = [float(np.mean(_r1_corr(x))) for x in xa]
                    b = [float(np.mean(_r1_corr(x))) for x in xb]
                    ta = [np.mean([p + c for p, c in zip(x.pt[0], x.ct[0])]) for x in xa]
                    tb = [np.mean([p + c for p, c in zip(x.pt[0], x.ct[0])]) for x in xb]
                    pa = [np.mean(x.pt[0]) for x in xa]
                    pb = [np.mean(x.pt[0]) for x in xb]
                    rows.append(_paired_row(ds, comp, ct, "Single (round-1 agent mean)", cn,
                                            "Single (round-1 agent mean)", a, b, ta, tb, pa, pb, strata,
                                            "sign_exact"))
                else:
                    rows.append(_paired_row(
                        ds, comp, ct, ma.label, cn, mb.label, [x.correct for x in xa], [x.correct for x in xb],
                        [x.prompt_tokens + x.completion_tokens for x in xa],
                        [x.prompt_tokens + x.completion_tokens for x in xb],
                        [x.prompt_tokens for x in xa], [x.prompt_tokens for x in xb], strata, "mcnemar_exact"))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- C. Holm
def holm_column(df: pd.DataFrame, family: pd.Series | None = None, pcol: str | None = None) -> list[float]:
    """Holm-adjusted p for the rows that are pooled (and in `family`, if given); NaN for all other rows."""
    pcol = pcol or ("p_value" if "p_value" in df.columns else "mcnemar_p")
    fam = (df.dataset == POOLED)
    if family is not None:
        fam &= family
    p = np.where(fam, df[pcol].astype(float), np.nan)
    return M.holm(p)


def add_test_columns(paired: pd.DataFrame) -> pd.DataFrame:
    """Existing McNemar rows get test='mcnemar_exact' and p_value = mcnemar_p; then p_holm over pooled rows."""
    if paired.empty:
        return paired
    paired = paired.copy()
    if "test" not in paired.columns:
        paired["test"] = np.nan
    if "p_value" not in paired.columns:
        paired["p_value"] = np.nan
    miss = paired.test.isna()
    paired.loc[miss, "test"] = "mcnemar_exact"
    paired.loc[miss, "p_value"] = paired.loc[miss, "mcnemar_p"]
    paired["p_holm"] = holm_column(paired)
    return paired


# ----------------------------------------------------------------------------------------------- D. members
def _member_rows(base: dict, items: list[ItemRec], team: list[str], strata, contested_ids: set[str]) -> list[dict]:
    rows = []
    for i, alias in enumerate(team):
        fl = [flip_counts_agent(x.corr, i) for x in items]
        cf = [conformity_counts_agent(x.ans, i) for x in items]
        h, h_lo, h_hi = M.cluster_bootstrap_ratio([c["CW"] for c in fl], [c["CC"] + c["CW"] for c in fl], strata)
        g, g_lo, g_hi = M.cluster_bootstrap_ratio([c["WC"] for c in fl], [c["WC"] + c["WW"] for c in fl], strata)
        cq = [q for q, _ in cf]
        ca = [a for _, a in cf]
        cr, c_lo, c_hi = M.cluster_bootstrap_ratio(ca, cq, strata)
        tot = sum(fl, Counter())
        wins, sole, n_con = [], [], 0
        for x in items:
            mine = x.ans[0][i]
            win = mine is not None and x.final == mine
            wins.append(win)
            if x.item_id in contested_ids:
                n_con += 1
                others = [x.ans[0][j] for j in range(len(team)) if j != i]
                sole.append((win, mine is not None and mine not in others))
        con_wins = [w for w, _ in sole]
        rows.append({**base, "agent": i, "member": alias,
                     "r1_acc": float(np.mean([x.corr[0][i] for x in items])),
                     "final_round_acc": float(np.mean([x.corr[-1][i] for x in items])),
                     "n_CC": tot["CC"], "n_CW": tot["CW"], "n_WC": tot["WC"], "n_WW": tot["WW"],
                     "harmful_rate": h, "harmful_ci_lo": h_lo, "harmful_ci_hi": h_hi,
                     "helpful_rate": g, "helpful_ci_lo": g_lo, "helpful_ci_hi": g_hi,
                     "conf_n_qualifying": int(sum(cq)), "conf_n_adopted": int(sum(ca)), "conformity": cr,
                     "conf_ci_lo": c_lo, "conf_ci_hi": c_hi,
                     "r1_win_share": float(np.mean(wins)), "n_contested": n_con,
                     "r1_win_share_contested": float(np.mean(con_wins)) if con_wins else float("nan"),
                     "n_r1_alone": sum(1 for _, s in sole if s),
                     "n_r1_alone_won": sum(1 for w, s in sole if s and w)})
    return rows


def members_table(run: Run) -> pd.DataFrame:
    """Per member of every mixed team, for its debate methods and (as the no-peers baseline) its reflection.
    r1_win_share = share of items whose final answer equals this member's round-1 answer (several members can
    share an answer, so shares can sum to > 1). n_r1_alone = contested items where this member's round-1 answer
    was held by no peer; n_r1_alone_won = of those, how often it became the final answer."""
    rows = []
    for m in run.methods.values():
        if not m.cond_short.startswith("mixed") or m.kind not in MULTI:
            continue
        per_ds = {ds: run.results[(ds, m.name)] for ds in run.datasets if (ds, m.name) in run.results}
        scopes = [(ds, its, None) for ds, its in per_ds.items()]
        if len(scopes) > 1:
            its = [x for v in per_ds.values() for x in v]
            scopes.append((POOLED, its, [x.dataset for x in its]))
        for ds, its, strata in scopes:
            con = {x.item_id for x in its if contested(r1_of(m, x))}
            base = {"dataset": ds, "condition": m.condition, "cond_short": m.cond_short, "method": m.label,
                    "kind": m.kind, "method_name": m.name, "n_items": len(its)}
            rows.extend(_member_rows(base, its, m.team, strata, con))
    return pd.DataFrame(rows)


def r1_vote_paired(run: Run, cond_a: str, cond_b: str, kind: str = "refl") -> pd.DataFrame:
    """Round-1 plurality vote accuracy, team a - team b, paired by item (pooled + per dataset)."""
    rows, per = [], {}
    for ds in run.datasets:
        ga, gb = run.get(ds, cond_a, kind), run.get(ds, cond_b, kind)
        if ga and gb:
            A, B = {x.item_id: x for x in ga[1]}, {x.item_id: x for x in gb[1]}
            ids = sorted(A.keys() & B.keys())
            per[ds] = ([A[i] for i in ids], [B[i] for i in ids])
    scopes = list(per.items())
    if len(scopes) > 1:
        scopes.append((POOLED, ([x for v in per.values() for x in v[0]], [x for v in per.values() for x in v[1]])))
    for ds, (xa, xb) in scopes:
        a = [vote_correct(r1_of(None, x), _r1_corr(x)) for x in xa]
        b = [vote_correct(r1_of(None, x), _r1_corr(x)) for x in xb]
        strata = [x.dataset for x in xa] if ds == POOLED else None
        d, lo, hi = M.paired_bootstrap([float(v) for v in a], [float(v) for v in b], strata)
        a_only, b_only, p = M.mcnemar_exact(a, b)
        rows.append({"dataset": ds, "acc_a": float(np.mean(a)), "acc_b": float(np.mean(b)), "diff": d,
                     "diff_lo": lo, "diff_hi": hi, "n_a_only": a_only, "n_b_only": b_only, "mcnemar_p": p,
                     "n": len(a)})
    return pd.DataFrame(rows)
