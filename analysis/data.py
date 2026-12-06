"""Load one run: config -> method structure (condition labels), raw results -> per-item records.

Method structure is derived from results/raw/{run}/config.yaml (type, team, update_rule, thinking flag), never
from the method name.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from madlab.parsing import answers_match
from madlab.scoring import read_results

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
SPLITS = ROOT / "data" / "splits"

DATASET_LABEL = {"gsm_hard": "GSM-Hard", "mmlu_pro": "MMLU-Pro", "gsm8k": "GSM8K"}
KIND_ORDER = ["single", "sc", "refl", "debate", "debate_evd"]


@dataclass
class MethodInfo:
    name: str                 # config method name (file name part)
    type: str                 # single | self_consistency | self_reflection | debate
    kind: str                 # single | sc | refl | debate | debate_evd
    team: list[str]           # model aliases, one per agent (sc/single: [model])
    condition: str            # e.g. "qwen27b×3", "qwen27b-think×3", "mixed(gemma31b,gptoss,qwen27b)"
    cond_short: str           # short label for plots: "qwen27b", "mixed"
    k: int | None = None      # SC sample count
    rounds: int | None = None
    update_rule: str = "default"

    @property
    def label(self) -> str:
        """Display name of the method inside its condition."""
        n, r = len(self.team), self.rounds or 1
        return {
            "single": "Single",
            "sc": f"SC@{self.k}",
            "refl": f"Refl {n}×{r}",
            "debate": f"Debate {n}×{r}",
            "debate_evd": f"Debate-evd {n}×{r}",
        }[self.kind]


@dataclass
class ItemRec:
    item_id: str
    dataset: str
    gold: str
    atype: str
    final: str | None
    correct: bool
    ans: list[list[str | None]]        # [round][agent] parsed answers (round 1 first)
    corr: list[list[bool]]             # [round][agent] correctness (unparseable = wrong)
    finish: list[list[str]]            # [round][agent] finish_reason
    pt: list[list[int]]                # [round][agent] prompt tokens of that call
    ct: list[list[int]]                # [round][agent] completion tokens of that call
    n_calls: int
    prompt_tokens: int
    completion_tokens: int
    stored_correct: bool | None = None


@dataclass
class Run:
    name: str
    config: dict
    methods: dict[str, MethodInfo]                                   # by method name, config order
    results: dict[tuple[str, str], list[ItemRec]] = field(default_factory=dict)  # (dataset, method) -> items
    n_errors: dict[tuple[str, str], int] = field(default_factory=dict)
    datasets: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)              # config order of first appearance
    warnings: list[str] = field(default_factory=list)

    def get(self, dataset: str, condition: str, kind: str) -> tuple[MethodInfo, list[ItemRec]] | None:
        for m in self.methods.values():
            if m.condition == condition and m.kind == kind and (dataset, m.name) in self.results:
                return m, self.results[(dataset, m.name)]
        return None

    def cond_short(self, condition: str) -> str:
        return next(m.cond_short for m in self.methods.values() if m.condition == condition)


# ----------------------------------------------------------------------------------------------- config
def _alias_label(alias: str, models: dict) -> str:
    spec = models.get(alias, {}) or {}
    if spec.get("thinking") is True:
        base = alias[: -len("_think")] if alias.endswith("_think") else alias
        return f"{base}-think"
    return alias


def _team(m: dict) -> list[str]:
    if "agents" in m:
        return list(m["agents"])
    if m["type"] == "self_reflection":
        return [m["model"]] * int(m.get("n_agents", 3))
    return [m["model"]]


def method_infos(cfg: dict) -> dict[str, MethodInfo]:
    models = cfg.get("models", {})
    raw = cfg.get("methods", [])
    # team size of homogeneous multi-agent methods per alias, so SC/single join the "alias×N" condition
    team_size: dict[str, int] = {}
    for m in raw:
        if m["type"] in ("self_reflection", "debate"):
            t = _team(m)
            if len(set(t)) == 1:
                team_size.setdefault(t[0], len(t))
    infos: dict[str, MethodInfo] = {}
    mixed_teams: list[tuple[str, ...]] = []
    for m in raw:
        t = _team(m)
        rule = m.get("update_rule", "default")
        kind = {"single": "single", "self_consistency": "sc", "self_reflection": "refl"}.get(m["type"])
        if m["type"] == "debate":
            kind = "debate_evd" if rule == "evidence" else "debate"
        if kind is None:
            continue
        labs = [_alias_label(a, models) for a in t]
        if len(set(t)) == 1:
            n = len(t) if m["type"] in ("self_reflection", "debate") else team_size.get(t[0], 3)
            cond, short = f"{labs[0]}×{n}", labs[0]
        else:
            key = tuple(t)
            if key not in mixed_teams:
                mixed_teams.append(key)
            cond = f"mixed({','.join(labs)})"
            short = "mixed" if len(mixed_teams) == 1 else f"mixed{mixed_teams.index(key) + 1}"
        infos[m["name"]] = MethodInfo(
            name=m["name"], type=m["type"], kind=kind, team=t, condition=cond, cond_short=short,
            k=int(m.get("k", 9)) if kind == "sc" else (1 if kind == "single" else None),
            rounds=int(m.get("rounds", 3)) if kind in ("refl", "debate", "debate_evd") else 1,
            update_rule=rule,
        )
    # a second mixed team renames the first one's short label too
    if len(mixed_teams) > 1:
        for mi in infos.values():
            if mi.cond_short == "mixed":
                mi.cond_short = "mixed1"
    return infos


def _answer_types(cfg: dict) -> dict[str, str]:
    out = {}
    for d in cfg.get("datasets", []):
        f = SPLITS / f"{d['name']}_n{d['n']}_seed{d.get('seed', 0)}.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip():
                    it = json.loads(line)
                    out[it["id"]] = it["answer_type"]
    return out


def _infer_type(dataset: str) -> str:
    return "mc" if dataset.startswith("mmlu") else "numeric"


# ----------------------------------------------------------------------------------------------- results
def _to_rec(r: dict, atype: str) -> ItemRec:
    steps = r.get("steps") or []
    R = max((s["round"] for s in steps), default=0)
    A = max((s["agent"] for s in steps), default=-1) + 1
    ans = [[None] * A for _ in range(R)]
    fin = [[""] * A for _ in range(R)]
    pt = [[0] * A for _ in range(R)]
    ct = [[0] * A for _ in range(R)]
    for s in steps:
        ans[s["round"] - 1][s["agent"]] = s.get("parsed_answer")
        fin[s["round"] - 1][s["agent"]] = s.get("finish_reason") or ""
        pt[s["round"] - 1][s["agent"]] = int(s.get("prompt_tokens") or 0)
        ct[s["round"] - 1][s["agent"]] = int(s.get("completion_tokens") or 0)
    corr = [[answers_match(a, r["gold"], atype) for a in row] for row in ans]
    return ItemRec(
        item_id=r["item_id"], dataset=r["dataset"], gold=r["gold"], atype=atype, final=r.get("final_answer"),
        correct=answers_match(r.get("final_answer"), r["gold"], atype), ans=ans, corr=corr, finish=fin, pt=pt, ct=ct,
        n_calls=int(r.get("n_calls") or 0), prompt_tokens=int(r.get("prompt_tokens") or 0),
        completion_tokens=int(r.get("completion_tokens") or 0), stored_correct=r.get("correct"),
    )


def load_run(name: str, raw_dir: Path = RAW) -> Run:
    rdir = raw_dir / name
    cfg = yaml.safe_load((rdir / "config.yaml").read_text())
    run = Run(name=name, config=cfg, methods=method_infos(cfg))
    atypes = _answer_types(cfg)
    run.datasets = [d["name"] for d in cfg.get("datasets", [])]
    for mi in run.methods.values():
        if mi.condition not in run.conditions:
            run.conditions.append(mi.condition)
    for ds in run.datasets:
        for mi in run.methods.values():
            f = rdir / f"{ds}__{mi.name}.jsonl"
            if not f.exists():
                continue
            recs = read_results(f)
            by_id: dict[str, dict] = {}
            n_err = 0
            for r in recs:
                if r.get("error"):
                    n_err += 1
                    continue
                by_id[r["item_id"]] = r  # last line wins if an item appears twice (resume)
            items = [_to_rec(r, atypes.get(r["item_id"], _infer_type(ds))) for r in by_id.values()]
            items.sort(key=lambda x: x.item_id)
            mism = sum(1 for x in items if x.stored_correct is not None and bool(x.stored_correct) != x.correct)
            if mism:
                run.warnings.append(f"{ds}/{mi.name}: {mism} items where stored `correct` != recomputed")
            if len(recs) - n_err != len(by_id):
                run.warnings.append(f"{ds}/{mi.name}: duplicate item lines ({len(recs) - n_err} lines, "
                                    f"{len(by_id)} unique items)")
            if items:
                run.results[(ds, mi.name)] = items
            run.n_errors[(ds, mi.name)] = n_err
    return run


def read_calls(name: str, raw_dir: Path = RAW) -> list[dict]:
    """Slim view of calls.jsonl (no prompt/response text)."""
    f = raw_dir / name / "calls.jsonl"
    if not f.exists():
        return []
    keep = ("alias", "model", "served_model", "latency_s", "cached", "prompt_tokens", "completion_tokens",
            "reasoning_tokens", "finish_reason", "sample_key")
    out = []
    with f.open() as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            out.append({k: d.get(k) for k in keep})
    return out


def group_by_condition(run: Run) -> dict[str, list[MethodInfo]]:
    g: dict[str, list[MethodInfo]] = defaultdict(list)
    for m in run.methods.values():
        g[m.condition].append(m)
    return g
