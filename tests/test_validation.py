import numpy as np
import pandas as pd
import pytest

from holdout import validation as v


def test_smd_zero_for_identical_groups():
    x = pd.Series([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    t = pd.Series([1, 1, 1, 0, 0, 0])
    assert v.standardized_mean_diff(x, t) == pytest.approx(0.0)


def test_smd_known_value():
    # means 2 vs 0, both groups have sd 1 -> SMD = 2
    x = pd.Series([1.0, 3.0, -1.0, 1.0])
    t = pd.Series([1, 1, 0, 0])
    assert v.standardized_mean_diff(x, t) == pytest.approx(2.0)


def test_smd_constant_feature_is_zero_not_nan():
    x = pd.Series([5.0] * 6)
    t = pd.Series([1, 1, 1, 0, 0, 0])
    assert v.standardized_mean_diff(x, t) == 0.0


def test_treatment_auc_near_half_when_random():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(4000, 3)), columns=["a", "b", "c"])
    df["t"] = rng.integers(0, 2, 4000)
    assert abs(v.treatment_auc(df, ["a", "b", "c"], "t", seed=1) - 0.5) < 0.04


def test_treatment_auc_high_when_selected():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(4000, 2)), columns=["a", "b"])
    df["t"] = (df["a"] + rng.normal(scale=0.5, size=4000) > 0).astype(int)
    assert v.treatment_auc(df, ["a", "b"], "t", seed=1) > 0.85
