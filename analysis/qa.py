"""Data QA for one run (handoff 004 B). Reads results/raw/{run}/ only; never calls an LLM.

    uv run python -m analysis.qa --run main

Checks
  1. Completeness: per dataset x method: lines, error lines, duplicate item_ids, items missing vs the frozen split.
  2. Answer quality: final unparseable %, step unparseable %, step truncated %, and "no answer marker" % (the step did
     not use the required format: `####` for numeric, `Answer: X` for MC, so the parser fell back to a weaker rule;
     that is where a parser miss could hide). Rows with any of the first three > 2% are flagged, and up to 3
     unparseable examples per flagged row are written to the markdown report for manual classification.
  3. Pairing: round-1 content identical for every (item, agent index, model alias) across methods.
  4. Model drift: the set of served_model values per alias over the run, with first/last time seen.
  5. NRP behavior: uncached calls and latency p50/p90 per alias, retries/errors from the stdout logs, wall time per
     stage (stages read from scripts/run_main.sh) and gaps in the call log (> 5 min = restart or stall).

Writes results/summary/{run}_qa.csv (one row per dataset x method) and results/summary/{run}_qa.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analysis.data import RAW, ROOT, SPLITS

SUMMARY = ROOT / "results" / "summary"
FLAG_PCT = 2.0
GAP_S = 300  # a gap between consecutive logged calls longer than this is reported

_MARKER = {"numeric": re.compile(r"####\s*\S"), "mc": re.compile(r"answer\s*\**\s*(?:is)?\s*[:：]", re.I)}


def _ts(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%H:%M:%S")


def _split_ids(cfg: dict) -> dict[str, tuple[set[str], dict[str, str]]]:
    out = {}
    for d in cfg.get("datasets", []):
        f = SPLITS / f"{d['name']}_n{d['n']}_seed{d.get('seed', 0)}.jsonl"
        ids, at = set(), {}
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip():
                    it = json.loads(line)
                    ids.add(it["id"])
                    at[it["id"]] = it["answer_type"]
        out[d["name"]] = (ids, at)
    return out


def _read_jsonl(f: Path) -> list[dict]:
    out = []
    with f.open() as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"_corrupt": True})
    return out


# ----------------------------------------------------------------------------------------------- 1 + 2
def check_files(rdir: Path, cfg: dict) -> tuple[pd.DataFrame, list[str], dict]:
    splits = _split_ids(cfg)
    rows, examples = [], []
    pair = defaultdict(lambda: defaultdict(set))  # (dataset, item, agent, alias) -> content hash -> {methods}
    for d in cfg.get("datasets", []):
        ds = d["name"]
        ids, atypes = splits.get(ds, (set(), {}))
        for m in cfg.get("methods", []):
            f = rdir / f"{ds}__{m['name']}.jsonl"
            if not f.exists():
                rows.append({"dataset": ds, "method": m["name"], "file": "MISSING"})
                continue
            recs = _read_jsonl(f)
            corrupt = sum(1 for r in recs if r.get("_corrupt"))
            errs = [r for r in recs if not r.get("_corrupt") and r.get("error")]
            ok = [r for r in recs if not r.get("_corrupt") and not r.get("error")]
            cnt = Counter(r["item_id"] for r in ok)
            dups = sum(v - 1 for v in cnt.values() if v > 1)
            done = set(cnt)
            steps = [(r, s) for r in ok for s in r.get("steps") or []]
            trunc = [s.get("finish_reason") == "length" for _, s in steps]
            unp = [s.get("parsed_answer") is None for _, s in steps]
            nomark = [not _MARKER[atypes.get(r["item_id"], "mc" if ds.startswith("mmlu") else "numeric")]
                      .search(s.get("content") or "") for r, s in steps]
            final_unp = [r.get("final_answer") is None for r in ok]
            row = {"dataset": ds, "method": m["name"], "file": "ok", "lines": len(recs), "n": len(done),
                   "errors": len(errs), "corrupt": corrupt, "duplicates": dups,
                   "missing_vs_split": len(ids - done) if ids else np.nan,
                   "not_in_split": len(done - ids) if ids else np.nan,
                   "n_steps": len(steps),
                   "final_unp_pct": 100 * float(np.mean(final_unp)) if ok else np.nan,
                   "step_unp_pct": 100 * float(np.mean(unp)) if steps else np.nan,
                   "step_trunc_pct": 100 * float(np.mean(trunc)) if steps else np.nan,
                   "step_unp_not_trunc_pct": 100 * float(np.mean([u and not t for u, t in zip(unp, trunc)]))
                   if steps else np.nan,
                   "step_no_marker_pct": 100 * float(np.mean(nomark)) if steps else np.nan,
                   "error_items": ";".join(sorted({r["item_id"] for r in errs}))}
            row["flag"] = ",".join(k for k in ("final_unp_pct", "step_unp_pct", "step_trunc_pct")
                                   if row[k] > FLAG_PCT)
            rows.append(row)
            if row["flag"]:
                bad = [(r, s) for r, s in steps if s.get("parsed_answer") is None]
                bad.sort(key=lambda rs: rs[1].get("finish_reason") == "length")  # non-truncated first
                for r, s in bad[:3]:
                    txt = (s.get("content") or "").strip().replace("\n", " ")
                    examples.append(f"- `{ds}/{m['name']}` {r['item_id']} a{s['agent']} r{s['round']} "
                                    f"finish={s.get('finish_reason')} ct={s.get('completion_tokens')} gold={r['gold']}"
                                    f"\n  - tail: `{txt[-300:]}`")
            for r in ok:
                for s in r.get("steps") or []:
                    if s["round"] == 1:
                        h = hashlib.sha1((s.get("content") or "").encode()).hexdigest()
                        pair[(ds, r["item_id"], s["agent"], s["model"])][h].add(m["name"])
    return pd.DataFrame(rows), examples, pair


def check_pairing(pair: dict) -> dict:
    multi = {k: v for k, v in pair.items() if sum(len(ms) for ms in v.values()) > 1}  # slot used by >1 method
    mism = {k: v for k, v in multi.items() if len(v) > 1}
    by_method = Counter()
    for v in mism.values():
        for ms in v.values():
            by_method.update(ms)
    return {"slots_shared": len(multi), "mismatched": len(mism),
            "examples": [f"{k}: {[sorted(ms) for ms in v.values()]}" for k, v in list(mism.items())[:5]],
            "methods_in_mismatch": dict(by_method)}


# ----------------------------------------------------------------------------------------------- 4 + 5
def _stages(script: Path) -> dict[str, list[str]]:
    if not script.exists():
        return {}
    return {k: v.split() for k, v in re.findall(r'^(P\d)="([^"]*)"', script.read_text(), re.M)}


def check_calls(rdir: Path, cfg: dict, stages: dict[str, list[str]]) -> dict:
    keep = ("ts", "alias", "served_model", "latency_s", "cached", "sample_key", "finish_reason")
    rows = []
    with (rdir / "calls.jsonl").open() as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append({k: d.get(k) for k in keep})
    df = pd.DataFrame(rows).sort_values("ts")
    out: dict = {"n_logged": len(df), "n_uncached": int((~df.cached.astype(bool)).sum())}

    # drift
    drift = []
    for alias, g in df.groupby("alias", sort=False):
        served = g.groupby("served_model").ts.agg(["min", "max", "count"]).sort_values("min")
        ent = {"alias": alias, "served": [(s, int(r["count"]), _ts(r["min"]), _ts(r["max"]))
                                          for s, r in served.iterrows()]}
        if len(served) > 1:
            first = served.index[0]
            later = g[g.served_model != first]
            keys = later.sample_key.dropna()
            ent["affected_methods"] = sorted({k.split("/")[0] for k in keys})
            ent["affected_items"] = sorted({"/".join(k.split("/")[1:4]) for k in keys})
        drift.append(ent)
    out["drift"] = drift

    # latency per alias (uncached only, DESIGN §8)
    u = df[~df.cached.astype(bool)]
    lat = []
    for alias, g in u.groupby("alias", sort=False):
        lt = g.latency_s.astype(float)
        lat.append({"alias": alias, "n_uncached": len(g), "p50_s": float(lt.median()),
                    "p90_s": float(lt.quantile(0.9)), "max_s": float(lt.max()),
                    "trunc_pct": 100 * float((g.finish_reason == "length").mean())})
    out["latency"] = lat

    # stage of each uncached call: method calls by method name; shared round-1 calls by the first stage using the alias
    m_stage = {m: s for s, ms in stages.items() for m in ms}
    alias_stage: dict[str, str] = {}
    for s, ms in stages.items():
        for mm in cfg.get("methods", []):
            if mm["name"] in ms:
                for a in mm.get("agents") or [mm.get("model")]:
                    alias_stage.setdefault(a, s)

    def stage_of(row) -> str:
        k = row.sample_key or ""
        if k.startswith("shared/"):
            return alias_stage.get(row.alias, "?")
        return m_stage.get(k.split("/")[0], "?")

    u = u.assign(stage=u.apply(stage_of, axis=1))
    st = []
    for s, g in u.groupby("stage"):
        t = np.sort(g.ts.to_numpy())
        gaps = np.diff(t)
        active = float(gaps[gaps < GAP_S].sum())
        st.append({"stage": s, "n_uncached": len(g), "first": _ts(t[0]), "last": _ts(t[-1]),
                   "span_min": (t[-1] - t[0]) / 60, "active_min": active / 60})
    out["stages"] = st

    t = u.ts.to_numpy()
    gaps = np.diff(t)
    big = np.flatnonzero(gaps > GAP_S)
    out["gaps"] = [(_ts(t[i]), _ts(t[i + 1]), gaps[i] / 60) for i in big]
    out["first_call"], out["last_call"] = _ts(t[0]), _ts(t[-1])
    return out


def check_logs(rundir_parent: Path, run: str) -> list[str]:
    """Per-invocation retry/error summary lines from every saved stdout log of the run."""
    out = []
    for f in sorted(rundir_parent.glob(f"{run}_stdout*.txt")):
        txt = f.read_text(errors="replace").replace("\r", "\n")
        for line in txt.splitlines():
            if line.startswith("=====") or "errors this run" in line or line.startswith("[error]"):
                out.append(f"{f.name}: {line.strip()[:200]}")
    return out


# ----------------------------------------------------------------------------------------------- report
def _md_table(df: pd.DataFrame, cols: list[str], fmt: dict | None = None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt[c].format(v) if c in fmt and isinstance(v, (int, float)) and v == v else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--script", default="scripts/run_main.sh", help="stage definitions (P1=..., P2=...)")
    args = ap.parse_args()
    rdir = RAW / args.run
    cfg = yaml.safe_load((rdir / "config.yaml").read_text())

    files, examples, pair = check_files(rdir, cfg)
    pairing = check_pairing(pair)
    calls = check_calls(rdir, cfg, _stages(ROOT / args.script))
    logs = check_logs(RAW, args.run)

    SUMMARY.mkdir(parents=True, exist_ok=True)
    files.to_csv(SUMMARY / f"{args.run}_qa.csv", index=False)

    ok = files[files.file == "ok"]
    n_items = {d["name"]: d["n"] for d in cfg.get("datasets", [])}
    complete = (ok.errors.sum() == 0 and ok.duplicates.sum() == 0 and ok.corrupt.sum() == 0
                and (ok.n == ok.dataset.map(n_items)).all() and (files.file == "ok").all())
    pct = {"final_unp_pct": "{:.1f}", "step_unp_pct": "{:.1f}", "step_trunc_pct": "{:.1f}",
           "step_unp_not_trunc_pct": "{:.1f}", "step_no_marker_pct": "{:.1f}"}
    md = [f"# QA: run `{args.run}`", "",
          f"Generated by `uv run python -m analysis.qa --run {args.run}` at {datetime.now():%Y-%m-%d %H:%M}.", "",
          "## 1. Completeness",
          f"**{'PASS' if complete else 'FAIL'}**: {len(files)} dataset x method files, "
          f"{int(ok.errors.sum())} error lines, {int(ok.duplicates.sum())} duplicates, {int(ok.corrupt.sum())} corrupt "
          f"lines, items per file: {sorted(set(ok.n.astype(int)))} (expected {sorted(set(n_items.values()))}).", ""]
    if not complete:
        bad = files[(files.file != "ok") | (files.errors > 0) | (files.duplicates > 0) |
                    (files.n != files.dataset.map(n_items))]
        md += [_md_table(bad, ["dataset", "method", "file", "n", "errors", "duplicates", "error_items"]), ""]
    md += ["## 2. Answer quality (flag: > 2%)",
           _md_table(files[files.file == "ok"], ["dataset", "method", "n", "errors", "final_unp_pct", "step_unp_pct",
                                                 "step_trunc_pct", "step_unp_not_trunc_pct", "step_no_marker_pct",
                                                 "flag"], pct), ""]
    if examples:
        md += ["### Examples from flagged rows (unparseable steps; non-truncated first)", *examples, ""]
    md += ["## 3. Pairing (round-1 content identical across methods)",
           f"{pairing['slots_shared']} (dataset, item, agent, alias) slots are used by more than one method; "
           f"**{pairing['mismatched']} mismatched**.", *[f"- {e}" for e in pairing["examples"]], "",
           "## 4. Model drift (served_model per alias, uncached + cached calls)"]
    for d in calls["drift"]:
        md.append(f"- `{d['alias']}`: " + "; ".join(f"{s} (n={n}, {a}-{b})" for s, n, a, b in d["served"])
                  + (f" **DRIFT: affected methods {d['affected_methods']}, {len(d['affected_items'])} items**"
                     if "affected_methods" in d else ""))
    md += ["", "## 5. NRP behavior",
           f"Calls logged: {calls['n_logged']}, uncached: {calls['n_uncached']}. "
           f"First uncached call {calls['first_call']}, last {calls['last_call']}.", "",
           _md_table(pd.DataFrame(calls["latency"]), ["alias", "n_uncached", "p50_s", "p90_s", "max_s", "trunc_pct"],
                     {"p50_s": "{:.1f}", "p90_s": "{:.1f}", "max_s": "{:.0f}", "trunc_pct": "{:.2f}"}), "",
           "Stages (uncached calls; active = sum of inter-call gaps < 5 min):", "",
           _md_table(pd.DataFrame(calls["stages"]), ["stage", "n_uncached", "first", "last", "span_min", "active_min"],
                     {"span_min": "{:.0f}", "active_min": "{:.0f}"}), "",
           "Gaps > 5 min between uncached calls: "
           + ("; ".join(f"{a} -> {b} ({m:.0f} min)" for a, b, m in calls["gaps"]) or "none"), "",
           "Runner log lines (stage markers, per-invocation errors/retries):", "```", *logs, "```"]
    (SUMMARY / f"{args.run}_qa.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {SUMMARY / f'{args.run}_qa.md'} and {args.run}_qa.csv")


if __name__ == "__main__":
    main()
