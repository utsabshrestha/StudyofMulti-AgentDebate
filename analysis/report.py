"""Phase-4 analysis for one run.

    uv run python -m analysis.report --run main

Reads results/raw/{run}/ only (never calls an LLM). Works on incomplete runs: every output is built from what
exists, and outputs that need missing methods are skipped with a printed note.

Writes
  results/summary/{run}_main.csv, _paired.csv, _sck.csv, _by_round.csv, _flips.csv, _conformity.csv, _calls.csv,
  results/summary/{run}_contested.csv, _mixed_members.csv     (handoff 005 extra analyses)
  results/summary/{run}_headline.md
  paper/tables/{run}_main.tex, {run}_conformity.tex, {run}_contested.tex  (booktabs tabular, no table environment)
  paper/figures/acc_vs_tokens.pdf, acc_by_round.pdf, flips.pdf  (main run)  |  {run}_*.pdf (any other run)
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import extra as X
from analysis import figures as F
from analysis import tables as T
from analysis.data import DATASET_LABEL, ROOT, Run, load_run, read_calls

SUMMARY = ROOT / "results" / "summary"
PAPER_TABLES = ROOT / "paper" / "tables"
PAPER_FIGS = ROOT / "paper" / "figures"


# ----------------------------------------------------------------------------------------------- latex
def _tex(s: str) -> str:
    return (s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
            .replace("×", "$\\times$").replace("->", "$\\to$"))


def _k(v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    return f"{v / 1000:.1f}k" if v >= 1000 else f"{v:.0f}"


def _pct(v: float, d: int = 1) -> str:
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.{d}f}"


TEX_KIND = {"single": "Single", "single_derived": "Single$^{*}$", "refl": "Reflection", "debate": "Debate",
            "debate_evd": "Debate-evd"}


def _tex_method(kind: str, label: str) -> str:
    """Short method label for LaTeX (all multi-agent methods are 3 agents x 3 rounds, see Table I)."""
    return TEX_KIND.get(kind, _tex(label))


def _tex_cond(run: Run, cond: str) -> str:
    """Homogeneous: 'qwen27b$\\times$3'. Mixed teams use their short name ('mixed'); the paper text gives the team."""
    short = run.cond_short(cond)
    return _tex(short) if short.startswith("mixed") else _tex(cond)


def main_tex(main: pd.DataFrame, run: Run) -> str:
    dss = [d for d in run.datasets if d in set(main.dataset)]
    rows = main[main.dataset.isin(dss)]
    n_ds = len(dss)
    cols = "@{}ll" + "cc" * n_ds + "ccc@{}"
    head1 = " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DATASET_LABEL.get(d, _tex(d))}}}" for d in dss) \
            + " & & & \\\\"
    cmid = "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(n_ds))
    head2 = "Condition & Method & " + " & ".join("Acc. [95\\% CI] & PT / CT" for _ in dss) \
            + " & Calls & Unp.\\,\\% & Trunc.\\,\\% \\\\"
    lines = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule", head1, cmid, head2, "\\midrule"]
    first = True
    for cond in run.conditions:
        sub = rows[rows.condition == cond]
        if sub.empty:
            continue
        if not first:
            lines.append("\\midrule")
        first = False
        order = list(dict.fromkeys(sub.sort_values("kind", key=lambda s: s.map(
            {"single": 0, "single_derived": 0, "sc": 1, "refl": 2, "debate": 3, "debate_evd": 4})).method))
        for i, meth in enumerate(order):
            kind = sub[sub.method == meth].kind.iloc[0]
            cells = [_tex_cond(run, cond) if i == 0 else "", _tex_method(kind, meth)]
            unp, trn, calls = [], [], None
            for d in dss:
                r = sub[(sub.dataset == d) & (sub.method == meth)]
                if r.empty:
                    cells += ["--", "--"]
                    continue
                r = r.iloc[0]
                cells.append(f"{_pct(r.accuracy)} [{_pct(r.acc_lo, 0)}, {_pct(r.acc_hi, 0)}]")
                cells.append(f"{_k(r.mean_prompt_tokens)} / {_k(r.mean_completion_tokens)}")
                unp.append((r.unparseable_pct, r.n))
                trn.append((r.truncated_pct, r.n))
                calls = r.mean_calls
            wavg = (lambda xs: sum(v * n for v, n in xs) / sum(n for _, n in xs) if xs else float("nan"))
            cells += [f"{calls:.0f}" if calls is not None else "--", f"{wavg(unp):.1f}", f"{wavg(trn):.1f}"]
            lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def conformity_tex(conf: pd.DataFrame, run: Run) -> str:
    scope = "pooled" if "pooled" in set(conf.dataset) else conf.dataset.iloc[0]
    c = conf[conf.dataset == scope]
    lines = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
             "Condition / method & Conf. & $n_{\\mathrm{conf}}$ & C$\\to$W & W$\\to$C & Gap & Unan. & Tie \\\\",
             "\\midrule"]
    first = True
    for cond in run.conditions:
        sub = c[c.condition == cond]
        if sub.empty:
            continue
        if not first:
            lines.append("\\midrule")
        first = False
        for _, r in sub.iterrows():
            lines.append(" & ".join([
                f"{_tex(r.cond_short)} {_tex_method(r.kind, r.method).lower()}" + ("$^\\dagger$" if r.kind == "refl"
                                                                                  else ""),
                _pct(r.conformity), str(int(r.conf_n_qualifying)), _pct(r.harmful_rate), _pct(r.helpful_rate),
                _pct(r.oracle_gap), _pct(r.unanimity), _pct(r.tie_rate)]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- headline
def _fmt_diff(r) -> str:
    return (f"{100 * r['diff']:+.1f} pts [95% CI {100 * r['diff_lo']:+.1f}, {100 * r['diff_hi']:+.1f}], "
            f"McNemar p={r['mcnemar_p']:.3g} ({r['n_a_only']} vs {r['n_b_only']} discordant, n={r['n']})")


def _acc(main, ds, cond, kind) -> str:
    r = main[(main.dataset == ds) & (main.condition == cond) & (main.kind == kind)]
    if r.empty:
        return "n/a"
    r = r.iloc[0]
    return (f"{100 * r.accuracy:.1f}% [{100 * r.acc_lo:.1f}, {100 * r.acc_hi:.1f}] "
            f"(~{r.mean_total_tokens:,.0f} tok/item; PT {r.mean_prompt_tokens:,.0f}, n={r.n})")


def _sc_at_tokens(sck: pd.DataFrame, ds: str, cond: str, tokens: float) -> str:
    s = sck[(sck.dataset == ds) & (sck.condition == cond)].sort_values("k")
    if s.empty:
        return "no SC curve"
    x, y = np.log(s.cost_tokens.values), s.accuracy.values
    t = math.log(tokens)
    kmax = int(s.k.max())
    if t > x[-1]:
        return (f"beyond the SC curve: it uses {tokens / s.cost_tokens.values[-1]:.1f}x the tokens of SC@{kmax} "
                f"({100 * y[-1]:.1f}%)")
    if t < x[0]:
        return f"cheaper than SC@1 ({100 * y[0]:.1f}%)"
    return f"SC@k interpolated at equal tokens = {100 * float(np.interp(t, x, y)):.1f}%"


def headline(run: Run, main, paired, sck, flips, conf, calls) -> str:
    L = [f"# Headline numbers: run `{run.name}`", "",
         "_Auto-generated by `analysis/report.py`. Numbers only, no interpretation. "
         "Accuracy is % with 95% bootstrap CI; differences are paired (same items)._", ""]
    scopes = [d for d in run.datasets if d in set(main.dataset)] + (["pooled"] if "pooled" in set(main.dataset)
                                                                    else [])
    # data status
    L.append("## Data status")
    for _, r in main[main.dataset != "pooled"].iterrows():
        if r.kind == "single_derived":
            continue
        L.append(f"- {r.dataset} / {r.method_name}: n={r.n}, errors={r.n_errors}, final unparseable "
                 f"{r.unparseable_pct:.1f}%, step truncated {r.truncated_pct:.1f}%")
    missing = [f"{ds}/{m}" for m in run.methods for ds in run.datasets if (ds, m) not in run.results]
    if missing:
        L.append(f"- **Missing (not run yet / no data):** {', '.join(missing)}")
    for w in run.warnings:
        L.append(f"- WARNING: {w}")
    L.append("")

    def pairs(comp, cond=None):
        if paired.empty:
            return paired
        p = paired[paired.comparison == comp]
        return p if cond is None else p[p.condition_a == cond]

    hom = [c for c in run.conditions if not run.cond_short(c).startswith("mixed") and "-think" not in c]
    mixed = [c for c in run.conditions if run.cond_short(c).startswith("mixed")]
    think = [c for c in run.conditions if "-think" in c]

    L.append("## RQ1: homogeneous debate vs. cost-matched baselines (reflection, SC)")
    for cond in hom:
        for ds in scopes:
            if main[(main.dataset == ds) & (main.condition == cond)].empty:
                continue
            L.append(f"- **{cond}, {ds}**: SC {_acc(main, ds, cond, 'sc')}; Refl {_acc(main, ds, cond, 'refl')}; "
                     f"Debate {_acc(main, ds, cond, 'debate')}")
            for comp in ("debate - refl", "debate - sc", "refl - sc"):
                p = pairs(comp, cond)
                p = p[p.dataset == ds] if len(p) else p
                if len(p):
                    L.append(f"  - {comp}: {_fmt_diff(p.iloc[0])}")
            p = pairs("debate - refl", cond)
            p = p[p.dataset == ds] if len(p) else p
            if len(p):
                r = p.iloc[0]
                L.append(f"  - prompt tokens debate/refl = {r.prompt_tokens_a / r.prompt_tokens_b:.2f}x; "
                         f"total tokens debate/refl = {r.tokens_a / r.tokens_b:.2f}x")
            for kind in ("refl", "debate"):
                r = main[(main.dataset == ds) & (main.condition == cond) & (main.kind == kind)]
                if len(r) and ds != "pooled":
                    L.append(f"  - {kind} at its token cost: {_sc_at_tokens(sck, ds, cond, r.iloc[0].mean_total_tokens)}")
    L.append("")

    L.append("## RQ2: mixed teams")
    n0 = len(L)
    for cond in mixed:
        for ds in scopes:
            if main[(main.dataset == ds) & (main.condition == cond)].empty:
                continue
            L.append(f"- **{cond}, {ds}**: Refl {_acc(main, ds, cond, 'refl')}; Debate {_acc(main, ds, cond, 'debate')}")
            p = pairs("debate - refl", cond)
            p = p[p.dataset == ds] if len(p) else p
            if len(p):
                L.append(f"  - debate - refl: {_fmt_diff(p.iloc[0])}")
            p = pairs("debate: mixed - member", cond)
            p = p[p.dataset == ds] if len(p) else p
            for _, r in p.iterrows():
                L.append(f"  - mixed debate - {r.condition_b} debate: {_fmt_diff(r)}")
    if len(L) == n0:
        L.append("- no mixed condition in this run" if not mixed else "- no mixed-team results yet")
    L.append("")

    L.append("## Conformity, oracle gap, unanimity (all reflection/debate methods; reflection = chance baseline)")
    if conf.empty:
        L.append("- no reflection/debate results in this run")
    else:
        cs = conf[conf.dataset == ("pooled" if "pooled" in set(conf.dataset) else conf.dataset.iloc[0])]
        L.append(f"- scope: {cs.dataset.iloc[0]}; conformity uses the DESIGN §8 rule (peers agree at r-1, agent "
                 f"differs), pooled over rounds 2 and 3")
        for _, r in cs.iterrows():
            L.append(f"  - {r.condition} {r.method}: conformity {100 * r.conformity:.1f}% of "
                     f"{int(r.conf_n_qualifying)} qualifying cases; oracle gap {100 * r.oracle_gap:.1f}%; "
                     f"unanimity {100 * r.unanimity:.1f}% (acc {100 * r.acc_unanimous:.1f}% when unanimous vs "
                     f"{100 * r.acc_not_unanimous:.1f}% not); final-vote ties {100 * r.tie_rate:.1f}%")
    L.append("")

    L.append("## RQ3: thinking mode")
    if not think:
        L.append("- no thinking-on condition in this run")
    for cond in think:
        for ds in scopes:
            if main[(main.dataset == ds) & (main.condition == cond)].empty:
                continue
            L.append(f"- **{cond}, {ds}**: Refl {_acc(main, ds, cond, 'refl')}; Debate {_acc(main, ds, cond, 'debate')}")
            p = pairs("debate - refl", cond)
            p = p[p.dataset == ds] if len(p) else p
            if len(p):
                L.append(f"  - debate - refl: {_fmt_diff(p.iloc[0])}")
    if think and L[-1] == "## RQ3: thinking mode":
        L.append("- no thinking-on results yet")
    L.append("")

    L.append("## RQ4: evidence-required update rule")
    evd = [c for c in run.conditions if not main[(main.condition == c) & (main.kind == "debate_evd")].empty]
    if not evd:
        L.append("- no debate_evd results in this run")
    for cond in evd:
        for ds in scopes:
            p = pairs("debate_evd - debate", cond)
            p = p[p.dataset == ds] if len(p) else p
            if len(p):
                L.append(f"- **{cond}, {ds}**: evd - default debate: {_fmt_diff(p.iloc[0])}")
    L.append("")

    L.append("## Flip rates (per agent, transitions pooled; unparseable = wrong)")
    if flips.empty:
        L.append("- no reflection/debate results in this run")
    else:
        fs = flips[(flips.transition == "pooled") &
                   (flips.dataset == ("pooled" if "pooled" in set(flips.dataset) else flips.dataset.iloc[0]))]
        for _, r in fs.iterrows():
            L.append(f"- {r.condition} {r.method}: harmful C->W {100 * r.harmful_rate:.1f}% ({r.n_CW}/{r.n_CC + r.n_CW});"
                     f" helpful W->C {100 * r.helpful_rate:.1f}% ({r.n_WC}/{r.n_WC + r.n_WW})")
    L.append("")
    if len(calls):
        L.append("## Served models and latency (uncached calls only)")
        for _, r in calls.iterrows():
            L.append(f"- {r.alias}: served `{r.served_models}`; {r.n_uncached} uncached calls, median latency "
                     f"{r.latency_median_s:.1f} s, p90 {r.latency_p90_s:.1f} s")
        L.append("")
    return "\n".join(L)


def contested_tex(con: pd.DataFrame, run: Run) -> str:
    """Pooled contested-item table (005-A): accuracy (%) on items whose round-1 answers were not unanimous."""
    scope = "pooled" if "pooled" in set(con.dataset) else con.dataset.iloc[0]
    c = con[con.dataset == scope]
    lines = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
             "Condition & $n$ & R1 vote & Refl. & Debate & Deb.-evd & SC@9 & Debate$-$Refl. [95\\% CI] \\\\",
             "\\midrule"]
    for cond in run.conditions:
        sub = c[c.condition == cond]
        if sub.empty:
            continue
        acc = sub[sub.row_type == "accuracy"].set_index("kind")
        cell = (lambda k: _pct(acc.loc[k, "accuracy"]) if k in acc.index else "--")
        pr = sub[(sub.row_type == "paired") & (sub.comparison == "debate - refl")]
        sg = (lambda v: f"{100 * v:+.1f}".replace("-", "$-$"))
        d = "--" if pr.empty else f"{sg(pr.iloc[0]['diff'])} [{sg(pr.iloc[0].diff_lo)}, {sg(pr.iloc[0].diff_hi)}]"
        lines.append(" & ".join([_tex_cond(run, cond), str(int(sub.n_contested.iloc[0])), cell("r1_vote"),
                                 cell("refl"), cell("debate"), cell("debate_evd"), cell("sc"), d]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def _p(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3g}"


def extra_headline(run: Run, paired, contested, members, flips, conf, r1chk) -> str:
    """'Extra analyses (005)' section appended to {run}_headline.md. Numbers only."""
    L = ["", "## Extra analyses (005)", "",
         f"Round-1 sharing check: {r1chk['n_team_items_checked']} (team, dataset, item) cases compared across "
         f"SC samples 0-2 / refl / debate / debate_evd; {r1chk['n_mismatched']} mismatched.", ""]
    L.append("### A. Contested items (round-1 answers not unanimous; unparseable = its own answer)")
    if contested.empty:
        L.append("- no reflection/debate results")
    else:
        for scope in ["pooled"] + [d for d in run.datasets]:
            sub = contested[contested.dataset == scope]
            if sub.empty:
                continue
            L.append(f"- **{scope}**")
            for cond in run.conditions:
                s = sub[sub.condition == cond]
                if s.empty:
                    continue
                acc = s[s.row_type == "accuracy"]
                n, nall = int(s.n_contested.iloc[0]), int(s.n_items.iloc[0])
                parts = []
                for _, r in acc.iterrows():
                    fb = ("" if r.kind == "r1_vote" else
                          f", fixed {int(r.n_fixed_vs_r1)} / broke {int(r.n_broken_vs_r1)}")
                    parts.append(f"{r.method} {100 * r.accuracy:.1f} [{100 * r.acc_lo:.1f}, {100 * r.acc_hi:.1f}]{fb}")
                L.append(f"  - {cond}: n contested {n}/{nall} ({100 * n / nall:.1f}%); " + "; ".join(parts))
                for _, r in s[s.row_type == "paired"].iterrows():
                    holm = f", p_holm={_p(r.p_holm)}" if scope == "pooled" else ""
                    L.append(f"    - {r.comparison}: {100 * r['diff']:+.1f} pts [{100 * r.diff_lo:+.1f}, "
                             f"{100 * r.diff_hi:+.1f}], McNemar p={_p(r.mcnemar_p)}{holm} "
                             f"({int(r.n_a_only)} vs {int(r.n_b_only)})")
    L.append("")
    L.append("### B. Thinking ON vs OFF (paired, same items; tokens per item, or per call for round-1 single)")
    th = paired[paired.comparison.astype(str).str.contains("think - nothink")] if len(paired) else paired
    if th.empty:
        L.append("- no thinking-on / thinking-off pair in this run")
    for _, r in th.iterrows():
        L.append(f"- {r.dataset} {r.comparison}: {100 * r.acc_a:.1f} vs {100 * r.acc_b:.1f}, "
                 f"diff {100 * r['diff']:+.1f} [{100 * r.diff_lo:+.1f}, {100 * r.diff_hi:+.1f}], {r.test} "
                 f"p={_p(r.p_value)} ({int(r.n_a_only)} vs {int(r.n_b_only)}); tokens {r.tokens_a:,.0f} vs "
                 f"{r.tokens_b:,.0f}" + (f"; p_holm={_p(r.p_holm)}" if r.dataset == "pooled" else ""))
    L.append("")
    L.append("### C. Holm-Bonferroni (pooled rows only)")
    if len(paired):
        pp = paired[paired.dataset == "pooled"]
        surv = pp[pp.p_holm < 0.05]
        L.append(f"- `{run.name}_paired.csv`: {len(pp)} pooled tests, {int((pp.p_value < 0.05).sum())} with raw "
                 f"p<0.05, {len(surv)} with p_holm<0.05")
        for _, r in surv.iterrows():
            L.append(f"  - {r.comparison} ({r.condition_a} vs {r.condition_b}): p={_p(r.p_value)}, "
                     f"p_holm={_p(r.p_holm)}")
    if not contested.empty:
        cp = contested[(contested.dataset == "pooled") & (contested.row_type == "paired")]
        L.append(f"- `{run.name}_contested.csv`: {len(cp)} pooled tests, {int((cp.mcnemar_p < 0.05).sum())} with raw "
                 f"p<0.05, {int((cp.p_holm < 0.05).sum())} with p_holm<0.05")
    L.append("")
    L.append("### D. Mixed-team members (pooled; CIs = item-level cluster bootstrap)")
    if members.empty:
        L.append("- no mixed team in this run")
    else:
        for _, r in members[members.dataset == "pooled"].iterrows():
            L.append(f"- {r.method_name} / {r.member}: r1 acc {100 * r.r1_acc:.1f} -> final-round {100 * r.final_round_acc:.1f}; "
                     f"C->W {100 * r.harmful_rate:.1f} [{100 * r.harmful_ci_lo:.1f}, {100 * r.harmful_ci_hi:.1f}]; "
                     f"W->C {100 * r.helpful_rate:.1f} [{100 * r.helpful_ci_lo:.1f}, {100 * r.helpful_ci_hi:.1f}]; "
                     f"conformity {100 * r.conformity:.1f} [{100 * r.conf_ci_lo:.1f}, {100 * r.conf_ci_hi:.1f}] "
                     f"(n={int(r.conf_n_qualifying)}); r1 answer = final {100 * r.r1_win_share:.1f}% of all items, "
                     f"{100 * r.r1_win_share_contested:.1f}% of {int(r.n_contested)} contested; lone r1 answer won "
                     f"{int(r.n_r1_alone_won)}/{int(r.n_r1_alone)}")
        for mcond in dict.fromkeys(members.condition):
            team = next(m.team for m in run.methods.values() if m.condition == mcond)
            for alias in dict.fromkeys(team):
                hom = next((m.condition for m in run.methods.values() if m.team == [alias] * len(team)), None)
                if hom is None:
                    continue
                v = X.r1_vote_paired(run, mcond, hom)
                v = v[v.dataset == "pooled"]
                if len(v):
                    r = v.iloc[0]
                    L.append(f"- round-1 vote, {run.cond_short(mcond)} - {hom} (before any exchange): "
                             f"{100 * r.acc_a:.1f} vs {100 * r.acc_b:.1f}, {100 * r['diff']:+.1f} "
                             f"[{100 * r.diff_lo:+.1f}, {100 * r.diff_hi:+.1f}], McNemar p={_p(r.mcnemar_p)} "
                             f"({int(r.n_a_only)} vs {int(r.n_b_only)}; not in the Holm family)")
    L.append("")
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------- main
def run_report(name: str, fig_prefix: str | None = None) -> dict[str, Path]:
    t0 = time.time()
    SUMMARY.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    prefix = fig_prefix if fig_prefix is not None else ("" if name == "main" else f"{name}_")
    run = load_run(name)
    print(f"[{name}] loaded {sum(len(v) for v in run.results.values())} item results from "
          f"{len(run.results)} (dataset, method) files in {time.time() - t0:.1f}s")
    written: dict[str, Path] = {}

    def save_csv(df: pd.DataFrame, key: str):
        p = SUMMARY / f"{name}_{key}.csv"
        df.to_csv(p, index=False, float_format="%.6g")
        written[key] = p

    main = T.main_table(run)
    if main.empty:
        print(f"[{name}] no results found, nothing to do")
        return written
    save_csv(main, "main")
    (PAPER_TABLES / f"{name}_main.tex").write_text(main_tex(main, run))
    written["main_tex"] = PAPER_TABLES / f"{name}_main.tex"

    paired = T.paired_table(run)
    if paired.empty:
        print(f"[{name}] note: no method pairs on shared items -> no paired tests")
    think = X.think_rows(run)                      # 005-B: thinking ON vs OFF, appended rows
    if not think.empty:
        paired = pd.concat([paired, think], ignore_index=True)
    paired = X.add_test_columns(paired)           # 005-C: test, p_value, p_holm (pooled rows = one family)
    save_csv(paired, "paired")

    r1chk = X.round1_check(run)                    # 005-A
    if r1chk["n_mismatched"]:
        run.warnings.append(f"round 1 differs between methods of the same team on {r1chk['n_mismatched']} items: "
                            f"{r1chk['examples']}")
    contested = X.contested_table(run)
    if not contested.empty:
        save_csv(contested, "contested")
        (PAPER_TABLES / f"{name}_contested.tex").write_text(contested_tex(contested, run))
        written["contested_tex"] = PAPER_TABLES / f"{name}_contested.tex"
    members = X.members_table(run)                 # 005-D
    if not members.empty:
        save_csv(members, "mixed_members")

    sck = T.sck_table(run)
    if sck.empty:
        print(f"[{name}] note: no self_consistency results -> no SC@k curve")
    save_csv(sck, "sck")

    br = T.by_round_table(run)
    flips = T.flips_table(run)
    conf = T.conformity_table(run, flips) if not flips.empty else pd.DataFrame()
    if br.empty:
        print(f"[{name}] note: no reflection/debate results -> skipping by-round, flips, conformity outputs")
    else:
        save_csv(br, "by_round")
        save_csv(flips, "flips")
        save_csv(conf, "conformity")
        (PAPER_TABLES / f"{name}_conformity.tex").write_text(conformity_tex(conf, run))
        written["conformity_tex"] = PAPER_TABLES / f"{name}_conformity.tex"

    calls = T.calls_table(read_calls(name))
    if not calls.empty:
        save_csv(calls, "calls")

    colors = F.colors_for(run.conditions)
    shorts = {c: run.cond_short(c) for c in run.conditions}
    for key, ok in (
        ("acc_vs_tokens", lambda p: F.acc_vs_tokens(main[main.dataset != "pooled"], sck, run.datasets,
                                                    run.conditions, colors, shorts, p)),
        ("acc_by_round", lambda p: F.acc_by_round(br, run.datasets, run.conditions, colors, shorts, p)),
        ("flips", lambda p: F.flips(flips, run.conditions, colors, shorts, p)),
    ):
        p = PAPER_FIGS / f"{prefix}{key}.pdf"
        if ok(p):
            written[f"fig_{key}"] = p
        else:
            print(f"[{name}] note: no data for figure {key}, skipped")

    hl = SUMMARY / f"{name}_headline.md"
    hl.write_text(headline(run, main, paired, sck, flips, conf, calls)
                  + extra_headline(run, paired, contested, members, flips, conf, r1chk))
    written["headline"] = hl
    for w in run.warnings:
        print(f"[{name}] WARNING: {w}")
    print(f"[{name}] wrote {len(written)} outputs in {time.time() - t0:.1f}s:")
    for k, p in written.items():
        print(f"  {k:15s} {p.relative_to(ROOT)}")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name under results/raw/")
    ap.add_argument("--fig-prefix", default=None,
                    help="prefix for figure files (default: '' for run 'main', '{run}_' otherwise)")
    args = ap.parse_args()
    run_report(args.run, args.fig_prefix)


if __name__ == "__main__":
    main()
