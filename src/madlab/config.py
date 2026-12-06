"""Load an experiment YAML config (see configs/smoke.yaml for the format)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from madlab.llm import ModelSpec


@dataclass
class DatasetCfg:
    name: str          # "gsm8k" | "gsm_hard" | "mmlu_pro"
    n: int             # number of items to sample
    seed: int = 0


@dataclass
class MethodCfg:
    name: str          # unique instance name, used in output file names and plots
    type: str          # "single" | "self_consistency" | "self_reflection" | "debate"
    params: dict[str, Any] = field(default_factory=dict)  # everything else from the YAML entry


@dataclass
class ExperimentCfg:
    run_name: str
    models: dict[str, ModelSpec]
    datasets: list[DatasetCfg]
    methods: list[MethodCfg]
    max_concurrency: int = 8
    source_path: str = ""


def load_config(path: str | Path) -> ExperimentCfg:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    models = {alias: ModelSpec(alias=alias, **spec) for alias, spec in raw["models"].items()}
    datasets = [DatasetCfg(**d) for d in raw["datasets"]]
    methods = []
    for m in raw["methods"]:
        m = dict(m)
        name, mtype = m.pop("name"), m.pop("type")
        methods.append(MethodCfg(name=name, type=mtype, params=m))
    names = [m.name for m in methods]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate method names in {path}")
    for m in methods:
        for alias in _aliases(m):
            if alias not in models:
                raise ValueError(f"method {m.name!r} uses unknown model alias {alias!r}")
    return ExperimentCfg(
        run_name=raw["run_name"],
        models=models,
        datasets=datasets,
        methods=methods,
        max_concurrency=raw.get("max_concurrency", 8),
        source_path=str(path),
    )


def _aliases(m: MethodCfg) -> list[str]:
    if "agents" in m.params:
        return list(m.params["agents"])
    return [m.params["model"]] if "model" in m.params else []
