import numpy as np

from holdout import uplift


def _synthetic(n=60000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    base = 0.05 + 0.10 * (x > 1)            # baseline conversion depends on x
    lift = 0.10 * (x < -1)                  # only customers with x < -1 are persuadable
    y = (rng.random(n) < base + t * lift).astype(int)
    return x, t, y


def test_qini_prefers_true_uplift_ranking_over_baseline_ranking():
    x, t, y = _synthetic()
    q_true = uplift.qini_coefficient(y, t, -x)       # ranks persuadable customers first
    q_prop = uplift.qini_coefficient(y, t, x)        # ranks high-baseline customers first
    assert q_true > 0 > q_prop or q_true > q_prop + 1.0


def test_random_score_has_near_zero_qini():
    x, t, y = _synthetic()
    rng = np.random.default_rng(1)
    assert abs(uplift.qini_coefficient(y, t, rng.random(len(y)))) < 1.0


def test_curve_endpoint_equals_overall_uplift():
    x, t, y = _synthetic()
    frac, q = uplift.qini_curve(y, t, x)
    overall = (y[t == 1].mean() - y[t == 0].mean()) * 1000
    assert frac[-1] == 1.0 and abs(q[-1] - overall) < 1e-9


def test_top_mask_size_and_slice_lift():
    x, t, y = _synthetic()
    m = uplift.top_mask(-x, 0.2)
    assert m.sum() == int(round(0.2 * len(x)))
    assert uplift.slice_lift(y, t, m) > uplift.slice_lift(y, t, uplift.top_mask(x, 0.2))
