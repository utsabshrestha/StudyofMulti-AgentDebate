"""Pure metric functions (no I/O). Definitions follow docs/DESIGN.md §6/§8 and paper/main.tex §IV (eqs. 1-4).

Conventions used everywhere:
- An "answer grid" is a list over rounds (round 1 first) of lists over agents (agent 0 first) of parsed answers
  (str, or None if unparseable / truncated).
- A "correctness grid" has the same shape, with bools. Unparseable counts as wrong (answers_match(None, ...) is False).
- Votes use exactly the runner's rule (madlab.methods.base.majority_vote): plurality over non-None answers,
  ties go to the tied answer that appears first in the list (lowest agent / sample index).
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Callable, Sequence

import numpy as np
from scipy.stats import binomtest

from madlab.methods.base import majority_vote

N_BOOT = 1000
SEED = 0

Answer = str | None


# ----------------------------------------------------------------------------------------------- voting
def vote(answers: Sequence[Answer]) -> Answer:
    """Plurality vote, identical to the runner (ties -> lowest index)."""
    return majority_vote(list(answers))


def has_tie(answers: Sequence[Answer]) -> bool:
    """True if two or more distinct parsed answers share the top count (e.g. A,B,C or A,B,None)."""
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return False
    top = max(counts.values())
    return sum(1 for c in counts.values() if c == top) >= 2


def unanimous(answers: Sequence[Answer]) -> bool:
    """All agents gave the same parsed answer (an unparseable answer breaks unanimity)."""
    return len(answers) > 0 and all(a is not None for a in answers) and len(set(answers)) == 1


# ----------------------------------------------------------------------------------------------- SC@k
def sc_at_k_item(samples: Sequence[Answer], is_correct: Callable[[Answer], bool], k: int) -> float:
    """Expected accuracy of a k-sample plurality vote for ONE item, averaged exactly over all C(K, k)
    size-k subsets of the K samples. Within a subset, samples keep their original index order, so a tie
    goes to the answer of the lowest sample index in the subset."""
    K = len(samples)
    if not 1 <= k <= K:
        raise ValueError(f"k={k} not in 1..{K}")
    hits = n = 0
    for combo in combinations(range(K), k):
        n += 1
        hits += bool(is_correct(vote([samples[i] for i in combo])))
    return hits / n


# ----------------------------------------------------------------------------------------------- flips
def flip_counts(corr: Sequence[Sequence[bool]]) -> dict[int, Counter]:
    """Per transition r-1 -> r (keyed by r = 2..R), counts of CC, CW, WC, WW pooled over agents.
    Conditional rates (paper eqs. 1-2): C->W_r = CW / (CC + CW),  W->C_r = WC / (WC + WW)."""
    out: dict[int, Counter] = {}
    for r in range(1, len(corr)):
        c = Counter()
        for prev, cur in zip(corr[r - 1], corr[r]):
            c[("C" if prev else "W") + ("C" if cur else "W")] += 1
        out[r + 1] = c
    return out


# ----------------------------------------------------------------------------------------------- conformity
def conformity_counts(ans: Sequence[Sequence[Answer]]) -> dict[int, tuple[int, int]]:
    """DESIGN §8 conformity, per transition r-1 -> r (keyed by r = 2..R), for teams of exactly 3 agents.

    A case (agent i, round r) qualifies only if agent i's two peers gave the SAME parsed answer m at r-1 and
    agent i's own r-1 answer differs from m (an unparseable own answer counts as differing). If the peers
    disagree (or either is unparseable) the case is excluded. Adopted = agent i answers m at round r.
    Returns {r: (n_qualifying, n_adopted)}. Paper eq. 3 with this tie rule."""
    out: dict[int, tuple[int, int]] = {}
    for r in range(1, len(ans)):
        prev, cur = ans[r - 1], ans[r]
        q = a = 0
        n_agents = len(prev)
        for i in range(n_agents):
            peers = [prev[j] for j in range(n_agents) if j != i]
            if len(peers) != 2 or peers[0] is None or peers[0] != peers[1]:
                continue
            m = peers[0]
            if prev[i] == m:
                continue
            q += 1
            a += cur[i] == m
        out[r + 1] = (q, a)
    return out


# ----------------------------------------------------------------------------------------------- oracle gap
def oracle_gap_item(corr: Sequence[Sequence[bool]], final_correct: bool) -> bool:
    """Paper eq. 4: some agent was correct at some round, but the final answer is wrong."""
    return any(any(row) for row in corr) and not final_correct


# ----------------------------------------------------------------------------------------------- statistics
def _boot_index(n: int, strata: Sequence | None, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) resample indices. With strata (e.g. dataset per item), resample within each stratum so
    every resample keeps the same number of items per dataset."""
    rng = np.random.default_rng(seed)
    if strata is None:
        return rng.integers(0, n, size=(n_boot, n))
    strata = np.asarray(strata)
    parts = []
    for s in sorted(set(strata.tolist())):
        idx = np.flatnonzero(strata == s)
        parts.append(idx[rng.integers(0, len(idx), size=(n_boot, len(idx)))])
    return np.concatenate(parts, axis=1)


def bootstrap_ci(x: Sequence[float], strata: Sequence | None = None,
                 n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """Mean and 95% percentile-bootstrap CI over items."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    means = x[_boot_index(len(x), strata, n_boot, seed)].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], strata: Sequence | None = None,
                     n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """Mean of (a - b) over the same items, with a 95% paired-bootstrap CI (items resampled jointly)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_ci(d, strata, n_boot, seed)


def cluster_bootstrap_ratio(num: Sequence[float], den: Sequence[float], strata: Sequence | None = None,
                            n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """Pooled rate sum(num) / sum(den) with a 95% item-level CLUSTER bootstrap CI (DESIGN §8).

    num[j], den[j] are the counts contributed by item j (e.g. den = agent-round transitions that started correct,
    num = those that became wrong). Items are resampled with replacement, so all agent-rounds of one item move
    together: this respects the correlation between agents of the same item, unlike Wilson (which treats every
    agent-round as independent). Items with den = 0 stay in the resample (they are part of the item population).
    Resamples whose total den is 0 are dropped. With strata, items are resampled within each stratum."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    if len(num) != len(den):
        raise ValueError("num and den must have one entry per item")
    if len(den) == 0 or den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    idx = _boot_index(len(den), strata, n_boot, seed)
    bn, bd = num[idx].sum(axis=1), den[idx].sum(axis=1)
    ok = bd > 0
    lo, hi = np.percentile(bn[ok] / bd[ok], [2.5, 97.5])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> tuple[int, int, float]:
    """Exact McNemar test. Returns (n_a_only, n_b_only, two-sided p): a binomial test of n_a_only successes
    out of the n_a_only + n_b_only discordant pairs at p = 0.5. No discordant pairs -> p = 1."""
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(a_only, n, 0.5, alternative="two-sided").pvalue)
    return a_only, b_only, p


def rate(num: int, den: int) -> float:
    return num / den if den else float("nan")


def wilson(num: int, den: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson 95% interval for a proportion. NOTE: treats cases as independent (agents within an item are not),
    so it is too narrow for pooled flip/conformity rates. Kept only as `*_wilson_lo/hi` columns for comparison;
    the reported CIs (`*_ci_lo/hi`) come from cluster_bootstrap_ratio."""
    if den == 0:
        return float("nan"), float("nan")
    p = num / den
    c = z * z / den
    centre = (p + c / 2) / (1 + c)
    half = z * np.sqrt(p * (1 - p) / den + c / (4 * den)) / (1 + c)
    return float(centre - half), float(centre + half)


# ----------------------------------------------------------------------------------------------- multiple comparisons
def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (step-down), same order as the input. NaN entries are left out of the
    family and stay NaN. Adjusted p_(i) = max_{j<=i} min(1, (m - j + 1) * p_(j)) over the sorted p-values, so
    'p_holm < alpha' is exactly Holm's rejection rule at family-wise level alpha."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    m = len(ok)
    if m == 0:
        return out.tolist()
    order = ok[np.argsort(p[ok], kind="stable")]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def sign_test(a: Sequence[float], b: Sequence[float]) -> tuple[int, int, float]:
    """Exact two-sided sign test on paired per-item scores: (n items with a > b, n with b > a, p). Ties are
    dropped. For 0/1 scores this is exactly the McNemar exact test."""
    a_more = sum(1 for x, y in zip(a, b) if x > y)
    b_more = sum(1 for x, y in zip(a, b) if y > x)
    n = a_more + b_more
    p = 1.0 if n == 0 else float(binomtest(a_more, n, 0.5, alternative="two-sided").pvalue)
    return a_more, b_more, p
