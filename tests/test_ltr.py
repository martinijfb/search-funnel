import numpy as np
import pandas as pd
import pytest

from searchfunnel.eval.trec import ranked
from searchfunnel.features.extract import FEATURES
from searchfunnel.ranking.ltr import in_holdout, rank, to_dataset, train


@pytest.fixture(scope="module")
def table():
    """200 queries x 30 docs where the gain depends only on `cosine`; 1 in 3 is unjudged."""
    rng = np.random.default_rng(0)
    n_q, n_d = 200, 30
    t = pd.DataFrame(rng.normal(size=(n_q * n_d, len(FEATURES))), columns=FEATURES)
    t["query_id"] = np.repeat([f"q{i}" for i in range(n_q)], n_d)
    t["product_id"] = np.tile([f"d{i}" for i in range(n_d)], n_q)
    t["rank"] = np.tile(np.arange(1, n_d + 1), n_q)
    t["gain"] = np.digitize(t.cosine, [-0.5, 0.5, 1.2]).astype("float32")
    t.loc[rng.random(len(t)) < 1 / 3, "gain"] = np.nan
    return t


def test_holdout_keeps_queries_whole(table):
    held = in_holdout(table.query_id)
    assert 0.05 < held.mean() < 0.3
    assert not set(table.query_id[held]) & set(table.query_id[~held])


def test_unjudged_options(table):
    judged = to_dataset(table, FEATURES, "judged").construct()
    zero = to_dataset(table, FEATURES, "zero").construct()
    assert judged.num_data() == table.gain.notna().sum()
    assert zero.num_data() == len(table)
    assert (zero.get_label() == 0).sum() == (table.gain.fillna(0) == 0).sum()
    # rows and groups must describe the same queries, whatever order the table is in
    shuffled = to_dataset(table.sample(frac=1, random_state=1), FEATURES, "zero").construct()
    np.testing.assert_array_equal(shuffled.get_label(), zero.get_label())
    assert set(zero.get_group()) == {30}


@pytest.mark.parametrize("objective", ["pointwise", "lambdamart"])
def test_learns_the_signal(table, objective):
    model = train(table, objective, "judged", params={"min_data_in_leaf": 20}, num_threads=2)
    run = rank(model, table)
    g = table[table.query_id == "q0"].set_index("product_id")
    top = ranked(run["q0"])[:5]
    assert g.cosine[top].min() > g.cosine.median()
