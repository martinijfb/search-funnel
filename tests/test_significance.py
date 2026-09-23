import numpy as np
import pandas as pd
import pytest

from searchfunnel.eval.significance import paired_bootstrap


def scores(values, prefix="q"):
    return pd.Series(values, index=[f"{prefix}{i}" for i in range(len(values))])


def test_identical_systems_are_not_significant():
    a = scores(np.random.default_rng(0).random(500))
    res = paired_bootstrap(a, a.copy())
    assert res.delta == 0 and res.p_value == pytest.approx(1.0)


def test_consistent_small_gain_is_significant():
    rng = np.random.default_rng(1)
    a = scores(rng.random(500))
    b = a + 0.02 + rng.normal(0, 0.05, 500)
    res = paired_bootstrap(a, b)
    assert res.p_value < 0.01
    assert res.ci_low < res.delta < res.ci_high and res.ci_low > 0


def test_noise_is_not_significant():
    rng = np.random.default_rng(2)
    a = scores(rng.random(300))
    b = a + rng.normal(0, 0.1, 300)  # no real difference
    assert paired_bootstrap(a, b).p_value > 0.05


def test_pairs_by_qid_and_drops_nan():
    a = pd.Series({"q1": 0.5, "q2": 0.2, "q3": np.nan})
    b = pd.Series({"q2": 0.4, "q1": 0.7, "q3": 0.9})  # different order on purpose
    res = paired_bootstrap(a, b, n_resamples=200)
    assert res.n == 2 and res.delta == pytest.approx(0.2)
