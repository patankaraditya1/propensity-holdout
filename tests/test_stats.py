import numpy as np
import pytest

from holdout import stats


def test_two_prop_test_known_case():
    r = stats.two_prop_test(150, 1000, 100, 1000)
    assert r["diff"] == pytest.approx(0.05)
    assert r["ci_low"] < 0.05 < r["ci_high"]
    assert r["p_value"] < 0.01


def test_two_prop_test_null_is_not_significant():
    r = stats.two_prop_test(100, 1000, 100, 1000)
    assert r["diff"] == 0 and r["p_value"] > 0.9
    assert r["ci_low"] < 0 < r["ci_high"]


def test_bootstrap_ci_close_to_asymptotic():
    a = stats.two_prop_test(1100, 10000, 1000, 10000)
    b = stats.bootstrap_diff(1100, 10000, 1000, 10000, n_boot=20000, seed=0)
    assert b["ci_low"] == pytest.approx(a["ci_low"], abs=0.002)
    assert b["ci_high"] == pytest.approx(a["ci_high"], abs=0.002)


def test_power_increases_with_n_and_equals_alpha_at_no_effect():
    assert stats.power_two_prop(0.1, 0.1, 1000, 1000) == pytest.approx(0.05, abs=1e-6)
    assert stats.power_two_prop(0.1, 0.11, 20000, 20000) > stats.power_two_prop(0.1, 0.11, 2000, 2000)


def test_required_n_hits_target_power():
    n0 = stats.required_control_n(0.10, 0.12, ratio=1.0, power=0.8)
    assert stats.power_two_prop(0.10, 0.12, n0, n0) >= 0.8
    assert stats.power_two_prop(0.10, 0.12, n0 - 50, n0 - 50) < 0.8


def test_min_detectable_lift_roundtrip():
    lift = stats.min_detectable_lift(0.10, 5000, 5000, power=0.8)
    assert stats.power_two_prop(0.10, 0.10 + lift, 5000, 5000) == pytest.approx(0.8, abs=1e-4)


def test_known_sample_size_value():
    # textbook check: 10% vs 12%, 80% power, alpha 0.05 -> about 3,840 per arm
    n = stats.required_control_n(0.10, 0.12, ratio=1.0)
    assert 3700 < n < 3950
