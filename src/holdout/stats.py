"""Two-proportion inference and power. Pure functions, no I/O, unit-tested."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
from statsmodels.stats.proportion import confint_proportions_2indep, test_proportions_2indep


def two_prop_test(x1: int, n1: int, x0: int, n0: int, alpha: float = 0.05) -> dict:
    """Treated (1) minus control (0) difference in rates, Newcombe CI, score-test p-value."""
    lo, hi = confint_proportions_2indep(x1, n1, x0, n0, method="newcomb", compare="diff", alpha=alpha)
    res = test_proportions_2indep(x1, n1, x0, n0, method="score", compare="diff")
    return {
        "rate_treated": x1 / n1, "rate_control": x0 / n0, "diff": x1 / n1 - x0 / n0,
        "ci_low": float(lo), "ci_high": float(hi), "z": float(res.statistic), "p_value": float(res.pvalue),
    }


def bootstrap_diff(x1: int, n1: int, x0: int, n0: int, n_boot: int, seed: int, alpha: float = 0.05) -> dict:
    """Stratified nonparametric bootstrap of the rate difference. For a 0/1 outcome, resampling
    n rows with replacement is exactly Binomial(n, observed rate), so we draw that directly."""
    rng = np.random.default_rng(seed)
    d = rng.binomial(n1, x1 / n1, n_boot) / n1 - rng.binomial(n0, x0 / n0, n_boot) / n0
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return {"ci_low": float(lo), "ci_high": float(hi), "se": float(d.std(ddof=1))}


def power_two_prop(p0: float, p1: float, n0: int, n1: int, alpha: float = 0.05) -> float:
    """Approximate power of a two-sided two-proportion z-test (unpooled variance)."""
    se = np.sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
    z = norm.ppf(1 - alpha / 2)
    return float(norm.cdf(abs(p1 - p0) / se - z) + norm.cdf(-abs(p1 - p0) / se - z))


def required_control_n(p0: float, p1: float, ratio: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Smallest control size n0 giving the target power, with n1 = ratio * n0."""
    f = lambda n0: power_two_prop(p0, p1, n0, ratio * n0, alpha) - power
    return int(np.ceil(brentq(f, 10, 1e9)))


def min_detectable_lift(p0: float, n0: int, n1: int, power: float = 0.8, alpha: float = 0.05) -> float:
    """Smallest absolute lift (p1 - p0) detectable with the target power at these sample sizes."""
    f = lambda p1: power_two_prop(p0, p1, n0, n1, alpha) - power
    return float(brentq(f, p0 + 1e-9, min(1 - 1e-9, p0 + 0.5)) - p0)
