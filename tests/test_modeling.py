import numpy as np
import pandas as pd

from holdout import modeling
from holdout.config import load_config


def _toy(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < np.where(t == 1, 0.06, 0.01)).astype(int)
    return pd.DataFrame({"data_id": np.arange(n), "is_treat": t, "label": y, "f0": rng.normal(size=n)})


def test_split_is_stratified_disjoint_and_reproducible():
    cfg, df = load_config(), _toy()
    a, b = modeling.make_split(df, cfg), modeling.make_split(df, cfg)
    assert a.equals(b)
    assert set(a.unique()) == {"train", "valid"}
    assert abs((a == "valid").mean() - cfg["split"]["valid_fraction"]) < 0.002
    r = df.assign(fold=a).groupby(["fold", "is_treat"])["label"].mean().unstack()
    assert (r.loc["train"] - r.loc["valid"]).abs().max() < 0.004


def test_fit_rows_keeps_only_treated():
    cfg, df = load_config(), _toy()
    assert (modeling.fit_rows(df, cfg)["is_treat"] == 1).all()


def test_decile_table_sorted_and_cumulative():
    rng = np.random.default_rng(1)
    p = rng.random(5000)
    y = (rng.random(5000) < p).astype(int)
    t = modeling.decile_table(y, p)
    assert len(t) == 10 and t["n"].sum() == 5000
    assert t["observed"].iloc[0] > t["observed"].iloc[-1]
    assert t["cum_share_of_positives"].iloc[-1] == 1.0


def test_features_exclude_constant():
    assert "f70" not in modeling.model_features(load_config())
    assert len(modeling.model_features(load_config())) == 82
