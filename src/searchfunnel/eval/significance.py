"""Paired per-query bootstrap test for comparing two systems on one metric."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BootstrapResult:
    delta: float  # mean(b - a) over queries scored by both systems
    ci_low: float
    ci_high: float
    p_value: float  # two-sided, H0: mean difference is 0
    n: int


def paired_bootstrap(
    a: pd.Series, b: pd.Series, n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> BootstrapResult:
    """Resample queries with replacement and look at the mean per-query difference b - a.

    `a` and `b` are per-query scores indexed by qid (a column of `per_query`). Queries
    are paired by qid; queries where either score is NaN are dropped. The p-value uses
    the bootstrap distribution shifted to mean 0 (Efron & Tibshirani, ch. 16).
    """
    diff = (b - a).dropna().to_numpy()
    n = len(diff)
    if n == 0:
        raise ValueError("no queries scored by both systems")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    observed = diff.mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    extreme = np.abs(means - observed) >= abs(observed)
    p = (extreme.sum() + 1) / (n_resamples + 1)
    return BootstrapResult(float(observed), float(lo), float(hi), float(p), n)
