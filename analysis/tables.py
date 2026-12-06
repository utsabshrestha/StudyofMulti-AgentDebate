"""Turn a loaded Run into tidy DataFrames (one per output CSV). All numbers are fractions in [0, 1] unless the
column name ends in _pct."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import metrics as M
from analysis.data import KIND_ORDER, ItemRec, MethodInfo, Run

POOLED = "pooled"
MULTI = ("refl", "debate", "debate_evd")


def _ordered_methods(run: Run, condition: str) -> list[MethodInfo]:
    ms = [m for m in run.methods.values() if m.condition == condition]
    return sorted(ms, key=lambda m: KIND_ORDER.index(m.kind))


def _scopes(run: Run, m: MethodInfo) -> list[tuple[str, list[ItemRec], list[str] | None]]:
    """(dataset label, items, strata) for each dataset with data, plus a pooled scope if >1 dataset has data."""
    out = []
    for ds in run.datasets:
        items = run.results.get((ds, m.name))
        if items:
            out.append((ds, items, None))
    if len(out) > 1:
        items = [x for _, its, _ in out for x in its]
        out.append((POOLED, items, [x.dataset for x in items]))
    return out


def _steps(items: list[ItemRec], field: str) -> list:
    return [v for x in items for row in getattr(x, field) for v in row]


# ----------------------------------------------------------------------------------------------- 1. main
def _row(run, m, label, kind, ds, items, strata, correct, calls, pt, ct, final_none, step_none, step_trunc, ties):
    acc, lo, hi = M.bootstrap_ci([float(c) for c in correct], strata)
    n_err = (sum(run.n_errors.get((d, m.name), 0) for d in run.datasets) if ds == POOLED
             else run.n_errors.get((ds, m.name), 0))
    return {
        "dataset": ds, "condition": m.condition, "cond_short": m.cond_short, "method": label, "kind": kind,
        "method_name": m.name, "n": len(items), "n_errors": n_err,
        "accuracy": acc, "acc_lo": lo, "acc_hi": hi,
        "mean_calls": float(np.mean(calls)), "mean_prompt_tokens": float(np.mean(pt)),
        "mean_completion_tokens": float(np.mean(ct)), "mean_total_tokens": float(np.mean(pt) + np.mean(ct)),
        "unparseable_pct": 100 * float(np.mean(final_none)),
        "step_unparseable_pct": 100 * float(np.mean(step_none)) if len(step_none) else float("nan"),
        "truncated_pct": 100 * float(np.mean(step_trunc)) if len(step_trunc) else float("nan"),
        "tie_pct": 100 * float(np.mean(ties)) if len(ties) else float("nan"),
    }


def main_table(run: Run) -> pd.DataFrame:
    rows = []
    for cond in run.conditions:
        for m in _ordered_methods(run, cond):
            for ds, items, strata in _scopes(run, m):
                if m.kind == "sc":
                    # derived "single" = SC sample 0 (DESIGN §6: single is the same distribution as SC sample 0)
                    s0 = [x for x in items if x.ans and x.ans[0]]
                    rows.append(_row(
                        run, m, "Single (SC sample 0)", "single_derived", ds, s0,
                        [x.dataset for x in s0] if strata else None,
                        [x.corr[0][0] for x in s0], [1] * len(s0), [x.pt[0][0] for x in s0],
                        [x.ct[0][0] for x in s0], [x.ans[0][0] is None for x in s0],
                        [x.ans[0][0] is None for x in s0], [x.finish[0][0] == "length" for x in s0], []))
                last = [x.ans[-1] for x in items if x.ans]
                rows.append(_row(
                    run, m, m.label, m.kind, ds, items, strata, [x.correct for x in items],
                    [x.n_calls for x in items], [x.prompt_tokens for x in items],
                    [x.completion_tokens for x in items], [x.final is None for x in items],
                    [a is None for a in _steps(items, "ans")], [f == "length" for f in _steps(items, "finish")],
                    [M.has_tie(a) for a in last] if m.kind != "single" else []))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- 3. SC@k
def sck_table(run: Run) -> pd.DataFrame:
    rows = []
    for m in run.methods.values():
        if m.kind != "sc":
            continue
        for ds, items, strata in _scopes(run, m):
            K = min(len(x.ans[0]) for x in items)
            if any(len(x.ans[0]) != K for x in items):
                run.warnings.append(f"{ds}/{m.name}: items have different sample counts; using the first {K}")
            tok_p = np.mean([v for x in items for v in x.pt[0][:K]])
            tok_c = np.mean([v for x in items for v in x.ct[0][:K]])
            for k in range(1, K + 1):
                per_item = []
                for x in items:
                    def is_correct(a, x=x):
                        return a is not None and x.corr[0][x.ans[0].index(a)]
                    per_item.append(M.sc_at_k_item(x.ans[0][:K], is_correct, k))
                acc, lo, hi = M.bootstrap_ci(per_item, strata)
                rows.append({"dataset": ds, "condition": m.condition, "cond_short": m.cond_short,
                             "method_name": m.name, "k": k, "n": len(items), "accuracy": acc, "acc_lo": lo,
                             "acc_hi": hi, "mean_tokens_per_sample": float(tok_p + tok_c),
                             "cost_prompt_tokens": k * float(tok_p), "cost_completion_tokens": k * float(tok_c),
                             "cost_tokens": k * float(tok_p + tok_c)})
                if k == K:
                    final = float(np.mean([x.correct for x in items]))
                    if abs(final - acc) > 1e-9:
                        run.warnings.append(f"{ds}/{m.name}: SC@{K} from samples ({acc:.4f}) != stored final "
                                            f"vote accuracy ({final:.4f})")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- 5. by round
def by_round_table(run: Run) -> pd.DataFrame:
    """Plurality-vote accuracy after each round. Restricted, per (condition, dataset), to the items that ALL
    reflection/debate methods of that condition have finished, so the curves are paired and (with shared round 1)
    start from the same point even while a run is incomplete."""
    rows = []
    for m in run.methods.values():
        if m.kind not in MULTI:
            continue
        sib = [s for s in run.methods.values() if s.condition == m.condition and s.kind in MULTI]
        common = {}
        for ds in run.datasets:
            sets = [{x.item_id for x in run.results.get((ds, s.name), [])} for s in sib]
            sets = [st for st in sets if st]
            common[ds] = set.intersection(*sets) if sets else set()
        for ds, items, strata in _scopes(run, m):
            items = [x for x in items if x.item_id in common[x.dataset]]
            if not items:
                continue
            strata = [x.dataset for x in items] if strata is not None else None
            R = min(len(x.ans) for x in items)
            for r in range(R):
                corr = []
                for x in items:
                    v = M.vote(x.ans[r])
                    corr.append(float(v is not None and x.corr[r][x.ans[r].index(v)]))
                acc, lo, hi = M.bootstrap_ci(corr, strata)
                rows.append({"dataset": ds, "condition": m.condition, "cond_short": m.cond_short,
                             "method": m.label, "kind": m.kind, "method_name": m.name, "round": r + 1,
                             "n": len(items), "accuracy": acc, "acc_lo": lo, "acc_hi": hi})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- 6. flips
def _flip_row(base: dict, per_item: list, strata) -> dict:
    """per_item: one Counter (CC/CW/WC/WW) per item. Rates pool all agent-rounds; CIs (`*_ci_lo/hi`) are an
    item-level cluster bootstrap (DESIGN §8). Wilson intervals are kept as `*_wilson_lo/hi` for comparison only."""
    from collections import Counter
    c = sum(per_item, Counter())
    n_c, n_w = c["CC"] + c["CW"], c["WC"] + c["WW"]
    tot = n_c + n_w
    _, h_lo, h_hi = M.cluster_bootstrap_ratio([x["CW"] for x in per_item],
                                              [x["CC"] + x["CW"] for x in per_item], strata)
    _, g_lo, g_hi = M.cluster_bootstrap_ratio([x["WC"] for x in per_item],
                                              [x["WC"] + x["WW"] for x in per_item], strata)
    hw_lo, hw_hi = M.wilson(c["CW"], n_c)
    gw_lo, gw_hi = M.wilson(c["WC"], n_w)
    return {**base, "n_transitions": tot, "n_CC": c["CC"], "n_CW": c["CW"], "n_WC": c["WC"], "n_WW": c["WW"],
            "harmful_rate": M.rate(c["CW"], n_c), "harmful_ci_lo": h_lo, "harmful_ci_hi": h_hi,
            "helpful_rate": M.rate(c["WC"], n_w), "helpful_ci_lo": g_lo, "helpful_ci_hi": g_hi,
            "harmful_wilson_lo": hw_lo, "harmful_wilson_hi": hw_hi,
            "helpful_wilson_lo": gw_lo, "helpful_wilson_hi": gw_hi,
            "share_CC": M.rate(c["CC"], tot), "share_CW": M.rate(c["CW"], tot),
            "share_WC": M.rate(c["WC"], tot), "share_WW": M.rate(c["WW"], tot)}


def flips_table(run: Run) -> pd.DataFrame:
    from collections import Counter
    rows = []
    for m in run.methods.values():
        if m.kind not in MULTI:
            continue
        for ds, items, strata in _scopes(run, m):
            per_item = [M.flip_counts(x.corr) for x in items]       # [item] -> {r: Counter}
            rs = sorted({r for d in per_item for r in d})
            base = {"dataset": ds, "condition": m.condition, "cond_short": m.cond_short, "method": m.label,
                    "kind": m.kind, "method_name": m.name, "n_items": len(items)}
            for r in rs:
                rows.append(_flip_row({**base, "transition": f"{r - 1}->{r}"},
                                      [d.get(r, Counter()) for d in per_item], strata))
            rows.append(_flip_row({**base, "transition": POOLED},
                                  [sum(d.values(), Counter()) for d in per_item], strata))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- 7. conformity
def conformity_table(run: Run, flips: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in run.methods.values():
        if m.kind not in MULTI:
            continue
        for ds, items, strata in _scopes(run, m):
            q = {}
            item_q, item_a = [], []   # per item, summed over transitions (for the cluster bootstrap)
            for x in items:
                cc = M.conformity_counts(x.ans)
                item_q.append(sum(v[0] for v in cc.values()))
                item_a.append(sum(v[1] for v in cc.values()))
                for r, (nq, na) in cc.items():
                    a, b = q.get(r, (0, 0))
                    q[r] = (a + nq, b + na)
            nq, na = sum(v[0] for v in q.values()), sum(v[1] for v in q.values())
            _, lo, hi = M.cluster_bootstrap_ratio(item_a, item_q, strata)
            w_lo, w_hi = M.wilson(na, nq)
            gap, gap_lo, gap_hi = M.bootstrap_ci([float(M.oracle_gap_item(x.corr, x.correct)) for x in items],
                                                 strata)
            unan = [M.unanimous(x.ans[-1]) for x in items]
            acc_u = [x.correct for x, u in zip(items, unan) if u]
            acc_n = [x.correct for x, u in zip(items, unan) if not u]
            f = flips[(flips.method_name == m.name) & (flips.dataset == ds) & (flips.transition == POOLED)]
            row = {"dataset": ds, "condition": m.condition, "cond_short": m.cond_short, "method": m.label,
                   "kind": m.kind, "method_name": m.name, "n_items": len(items),
                   "accuracy": float(np.mean([x.correct for x in items])),
                   "conf_n_qualifying": nq, "conf_n_adopted": na, "conformity": M.rate(na, nq),
                   "conf_ci_lo": lo, "conf_ci_hi": hi, "conf_wilson_lo": w_lo, "conf_wilson_hi": w_hi}
            for r in sorted(q):
                row[f"conformity_r{r}"] = M.rate(q[r][1], q[r][0])
                row[f"conf_n_r{r}"] = q[r][0]
            row.update({
                **{col: (float(f[col].iloc[0]) if len(f) else float("nan"))
                   for col in ("harmful_rate", "harmful_ci_lo", "harmful_ci_hi",
                               "helpful_rate", "helpful_ci_lo", "helpful_ci_hi")},
                "oracle_gap": gap, "oracle_gap_lo": gap_lo, "oracle_gap_hi": gap_hi,
                "oracle_any_correct": float(np.mean([any(any(rw) for rw in x.corr) for x in items])),
                "unanimity": float(np.mean(unan)), "n_unanimous": len(acc_u),
                "acc_unanimous": float(np.mean(acc_u)) if acc_u else float("nan"),
                "acc_not_unanimous": float(np.mean(acc_n)) if acc_n else float("nan"),
                "tie_rate": float(np.mean([M.has_tie(x.ans[-1]) for x in items])),
            })
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- 2. paired
def _pairs(run: Run) -> list[tuple[str, str, str, str, str]]:
    """(comparison, condition_a, kind_a, condition_b, kind_b)."""
    out = []
    for cond in run.conditions:
        for ka, kb in (("debate", "refl"), ("debate", "sc"), ("debate_evd", "debate"), ("refl", "sc")):
            out.append((f"{ka} - {kb}", cond, ka, cond, kb))
    # RQ2: mixed team vs the homogeneous teams of its members (same method)
    for m in run.methods.values():
        if m.cond_short.startswith("mixed") and m.kind in ("refl", "debate"):
            for alias in dict.fromkeys(m.team):
                hom = next((h for h in run.methods.values() if h.kind == m.kind and h.team == [alias] * len(m.team)),
                           None)
                if hom:
                    out.append((f"{m.kind}: mixed - member", m.condition, m.kind, hom.condition, m.kind))
    return list(dict.fromkeys(out))


def paired_table(run: Run) -> pd.DataFrame:
    rows = []
    for comp, ca, ka, cb, kb in _pairs(run):
        per_ds = {}
        for ds in run.datasets:
            ga, gb = run.get(ds, ca, ka), run.get(ds, cb, kb)
            if not ga or not gb:
                continue
            A = {x.item_id: x for x in ga[1]}
            B = {x.item_id: x for x in gb[1]}
            ids = sorted(A.keys() & B.keys())
            if ids:
                per_ds[ds] = (ga[0], gb[0], [A[i] for i in ids], [B[i] for i in ids])
        scopes = list(per_ds.items())
        if len(scopes) > 1:
            ma, mb = scopes[0][1][0], scopes[0][1][1]
            scopes.append((POOLED, (ma, mb, [x for v in per_ds.values() for x in v[2]],
                                    [x for v in per_ds.values() for x in v[3]])))
        for ds, (ma, mb, xa, xb) in scopes:
            a, b = [x.correct for x in xa], [x.correct for x in xb]
            strata = [x.dataset for x in xa] if ds == POOLED else None
            d, lo, hi = M.paired_bootstrap([float(v) for v in a], [float(v) for v in b], strata)
            a_only, b_only, p = M.mcnemar_exact(a, b)
            rows.append({"dataset": ds, "comparison": comp, "condition_a": ca, "method_a": ma.label,
                         "condition_b": cb, "method_b": mb.label, "n": len(a),
                         "acc_a": float(np.mean(a)), "acc_b": float(np.mean(b)), "diff": d, "diff_lo": lo,
                         "diff_hi": hi, "n_a_only": a_only, "n_b_only": b_only, "mcnemar_p": p,
                         "tokens_a": float(np.mean([x.prompt_tokens + x.completion_tokens for x in xa])),
                         "tokens_b": float(np.mean([x.prompt_tokens + x.completion_tokens for x in xb])),
                         "prompt_tokens_a": float(np.mean([x.prompt_tokens for x in xa])),
                         "prompt_tokens_b": float(np.mean([x.prompt_tokens for x in xb]))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- calls/latency
def calls_table(calls: list[dict]) -> pd.DataFrame:
    if not calls:
        return pd.DataFrame()
    df = pd.DataFrame(calls)
    rows = []
    for alias, g in df.groupby("alias", sort=False):
        u = g[g.cached == False]  # noqa: E712  (DESIGN §8: latency only from real, uncached calls)
        lat = u.latency_s.astype(float)
        rows.append({"alias": alias, "endpoint_model": ",".join(sorted(set(map(str, g.model.dropna())))),
                     "served_models": ",".join(sorted(set(map(str, g.served_model.dropna())))),
                     "n_calls_logged": len(g), "n_uncached": len(u),
                     "latency_mean_s": float(lat.mean()) if len(u) else float("nan"),
                     "latency_median_s": float(lat.median()) if len(u) else float("nan"),
                     "latency_p90_s": float(lat.quantile(0.9)) if len(u) else float("nan"),
                     "truncated_pct_uncached": 100 * float((u.finish_reason == "length").mean()) if len(u)
                     else float("nan")})
    return pd.DataFrame(rows)
