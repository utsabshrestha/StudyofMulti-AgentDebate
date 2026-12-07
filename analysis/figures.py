"""Figures for the paper. Encoding is fixed across all figures:
  color  = condition (team), from a colorblind-checked categorical palette in fixed order (config order);
  marker = method (single "P", SC "o" line, reflection "s", debate "^", debate-evd "D");
  line style (by-round plot) = method; hatching (flip bars) = method.
All text is >= 7 pt. Single-column figures are 3.5 in wide; acc_by_round is a full-width (7.16 in) figure.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from analysis.data import DATASET_LABEL  # noqa: E402

# Validated with the dataviz skill's validate_palette.js (light mode, 6 slots): all hard checks pass;
# the low-contrast slots get relief from the legend + the CSV tables.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKER = {"single": "P", "single_derived": "P", "sc": "o", "refl": "s", "debate": "^", "debate_evd": "D"}
LINESTYLE = {"refl": (0, (3, 1.5)), "debate": "-", "debate_evd": (0, (1, 1))}
HATCH = {"refl": "////", "debate": "", "debate_evd": "xxxx"}
KIND_LABEL = {"single": "Single", "sc": "SC@k", "refl": "Reflection", "debate": "Debate",
              "debate_evd": "Debate (evidence rule)"}
TEXT = "#191919"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "xtick.color": TEXT,
    "ytick.color": TEXT, "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "lines.linewidth": 1.2, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def colors_for(conditions: list[str]) -> dict[str, str]:
    """Fixed order, never cycled. >8 conditions would need folding (not expected here)."""
    if len(conditions) > len(PALETTE):
        raise ValueError(f"{len(conditions)} conditions > {len(PALETTE)} palette slots")
    return {c: PALETTE[i] for i, c in enumerate(conditions)}


def _tok(v, _pos=None) -> str:
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def _log_tokens_axis(ax):
    """Log x axis with plain labels at 1, 2, 5 x 10^n (no overlapping minor labels)."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
    ax.xaxis.set_major_formatter(FuncFormatter(_tok))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _grid(ax):
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _datasets(df: pd.DataFrame, run_datasets: list[str]) -> list[str]:
    return [d for d in run_datasets if d in set(df.dataset)]


def _legends(fig, conds: list[str], shorts: dict[str, str], colors: dict[str, str], kinds: list[str],
             method_handles=None, ncol_c: int = 3):
    ch = [Line2D([], [], color=colors[c], lw=2, label=shorts[c]) for c in conds]
    mh = method_handles or [Line2D([], [], color="#555555", marker=MARKER[k], lw=0, markersize=5,
                                   label=KIND_LABEL[k]) for k in kinds]
    leg1 = fig.legend(handles=ch, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=min(ncol_c, len(ch)),
                      frameon=False, title="Team (color)", title_fontsize=7, columnspacing=1.0,
                      handlelength=1.6)
    fig.legend(handles=mh, loc="upper center", bbox_to_anchor=(0.5, -0.03 - 0.07 * ((len(ch) - 1) // ncol_c + 2)),
               ncol=min(3, len(mh)), frameon=False, title="Method", title_fontsize=7, columnspacing=1.0,
               handlelength=1.6)
    fig.add_artist(leg1)


# ----------------------------------------------------------------------------------------------- acc vs tokens
def acc_vs_tokens(main: pd.DataFrame, sck: pd.DataFrame, run_datasets: list[str], conds: list[str],
                  colors: dict[str, str], shorts: dict[str, str], out: Path) -> bool:
    dss = _datasets(main, run_datasets)
    if not dss:
        return False
    fig, axes = plt.subplots(1, len(dss), figsize=(3.5, 2.0), squeeze=False)
    kinds_used = set()
    for ax, ds in zip(axes[0], dss):
        for c in conds:
            s = sck[(sck.dataset == ds) & (sck.condition == c)] if len(sck) else sck
            if len(s):
                ax.plot(s.cost_tokens, 100 * s.accuracy, color=colors[c], marker="o", markersize=2.5, lw=1.0,
                        zorder=2)
                kinds_used.add("sc")
            pts = main[(main.dataset == ds) & (main.condition == c) & main.kind.isin(["single", "refl", "debate",
                                                                                       "debate_evd"])]
            for _, r in pts.iterrows():
                ax.plot(r.mean_total_tokens, 100 * r.accuracy, marker=MARKER[r.kind], color=colors[c],
                        markersize=5, lw=0, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
                kinds_used.add(r.kind)
        _log_tokens_axis(ax)
        ax.set_title(DATASET_LABEL.get(ds, ds))
        ax.set_xlabel("Mean tokens/item (log)")
        _grid(ax)
    axes[0][0].set_ylabel("Accuracy (%)")
    kinds = [k for k in ("sc", "single", "refl", "debate", "debate_evd") if k in kinds_used]
    mh = [Line2D([], [], color="#555555", marker=MARKER[k], lw=1.0 if k == "sc" else 0,
                 markersize=2.5 if k == "sc" else 5, label=KIND_LABEL[k]) for k in kinds]
    present = [c for c in conds if c in set(main[main.dataset.isin(dss)].condition)]
    fig.tight_layout(w_pad=0.8)
    _legends(fig, present, shorts, colors, kinds, mh)
    fig.savefig(out)
    plt.close(fig)
    return True


# ----------------------------------------------------------------------------------------------- acc by round
def acc_by_round(br: pd.DataFrame, run_datasets: list[str], conds: list[str], colors: dict[str, str],
                 shorts: dict[str, str], out: Path) -> bool:
    if br.empty:
        return False
    dss = _datasets(br, run_datasets)
    cs = [c for c in conds if c in set(br.condition)]
    width = min(7.16, 0.6 + 1.15 * len(cs))
    fig, axes = plt.subplots(len(dss), len(cs), figsize=(width, 0.4 + 1.25 * len(dss)), squeeze=False,
                             sharex=True, sharey="row")
    kinds_used = []
    for i, ds in enumerate(dss):
        for j, c in enumerate(cs):
            ax = axes[i][j]
            for kind in ("refl", "debate", "debate_evd"):
                s = br[(br.dataset == ds) & (br.condition == c) & (br.kind == kind)].sort_values("round")
                if s.empty:
                    continue
                if kind not in kinds_used:
                    kinds_used.append(kind)
                ax.plot(s["round"], 100 * s.accuracy, color=colors[c], marker=MARKER[kind], markersize=4,
                        linestyle=LINESTYLE[kind], markeredgecolor="white", markeredgewidth=0.5)
            ax.set_xticks([1, 2, 3])
            _grid(ax)
            if i == 0:
                ax.set_title(shorts[c])
            if i == len(dss) - 1:
                ax.set_xlabel("Round")
            if j == 0:
                ax.set_ylabel(f"{DATASET_LABEL.get(ds, ds)}\nvote acc. (%)")
    mh = [Line2D([], [], color="#555555", marker=MARKER[k], linestyle=LINESTYLE[k], markersize=4,
                 label=KIND_LABEL[k]) for k in kinds_used]
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    fig.legend(handles=mh, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(mh), frameon=False,
               handlelength=2.4)
    fig.savefig(out)
    plt.close(fig)
    return True


# ----------------------------------------------------------------------------------------------- flips
def flips(fl: pd.DataFrame, conds: list[str], colors: dict[str, str], shorts: dict[str, str], out: Path) -> bool:
    if fl.empty:
        return False
    pooled_ds = "pooled" if "pooled" in set(fl.dataset) else fl.dataset.iloc[0]
    f = fl[(fl.dataset == pooled_ds) & (fl.transition == "pooled")]
    cs = [c for c in conds if c in set(f.condition)]
    kinds = [k for k in ("refl", "debate", "debate_evd") if k in set(f.kind)]
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.9), sharex=True)
    w = 0.8 / len(kinds)
    for ax, col, ylab in ((axes[0], "harmful_rate", "Harmful flips\nP(W$_r$ | C$_{r-1}$) (%)"),
                          (axes[1], "helpful_rate", "Helpful flips\nP(C$_r$ | W$_{r-1}$) (%)")):
        for j, c in enumerate(cs):
            for t, kind in enumerate(kinds):
                s = f[(f.condition == c) & (f.kind == kind)]
                if s.empty:
                    continue
                v = 100 * float(s[col].iloc[0])
                if np.isnan(v):
                    continue
                x = j - 0.4 + w * (t + 0.5)
                if kind == "debate_evd":
                    # Hatching is drawn in the edge colour, so a team-coloured edge hides it on a team-coloured
                    # fill. Draw the hatch in white, then the team-coloured outline as a separate unfilled bar.
                    ax.bar(x, v, width=w * 0.9, color=colors[c], edgecolor="white", hatch=HATCH[kind],
                           linewidth=0)
                    ax.bar(x, v, width=w * 0.9, fill=False, edgecolor=colors[c], linewidth=0.8)
                else:
                    ax.bar(x, v, width=w * 0.9, color=colors[c] if kind != "refl" else "white",
                           edgecolor=colors[c], hatch=HATCH[kind], linewidth=0.8)
        ax.set_ylabel(ylab)
        _grid(ax)
        ax.grid(axis="x", visible=False)
    axes[1].set_xticks(range(len(cs)))
    axes[1].set_xticklabels([shorts[c] for c in cs], rotation=20 if len(cs) > 4 else 0, ha="right" if len(cs) > 4
                            else "center")
    scope = "both datasets" if pooled_ds == "pooled" else DATASET_LABEL.get(pooled_ds, pooled_ds)
    axes[0].set_title(f"Per agent, rounds 1→2 and 2→3 pooled, {scope}", fontsize=7)
    # Legend swatches are drawn the same way as the bars (evidence rule: white hatch on a filled swatch, with a
    # separate dark outline overlaid through HandlerTuple).
    mh, labels = [], []
    for k in kinds:
        if k == "debate_evd":
            mh.append((Patch(facecolor="#777777", edgecolor="white", hatch=HATCH[k], linewidth=0),
                       Patch(fill=False, edgecolor="#555555")))
        else:
            mh.append(Patch(facecolor={"refl": "white", "debate": "#777777"}[k], edgecolor="#555555",
                            hatch=HATCH[k]))
        labels.append(KIND_LABEL[k])
    fig.tight_layout(h_pad=0.5)
    fig.legend(handles=mh, labels=labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(mh),
               frameon=False, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})
    fig.savefig(out)
    plt.close(fig)
    return True
