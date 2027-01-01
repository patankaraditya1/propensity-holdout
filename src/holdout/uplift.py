"""Uplift evaluation helpers: Qini curve/coefficient and slice lift. Pure functions."""
from __future__ import annotations

import numpy as np


def qini_curve(y, t, score, n_points: int = 200):
    """Incremental conversions per 1,000 customers if we target the top fraction by `score`.

    At each cut, incremental = (rate_treated - rate_control) * customers_in_cut, estimated from the
    randomized arms inside the cut. Returns (fraction_targeted, incremental_per_1000)."""
    y, t, score = np.asarray(y), np.asarray(t), np.asarray(score)
    order = np.argsort(-score, kind="stable")
    y, t = y[order], t[order]
    cy1, cy0 = np.cumsum(y * t), np.cumsum(y * (1 - t))
    cn1, cn0 = np.cumsum(t), np.cumsum(1 - t)
    idx = np.unique(np.linspace(1, len(y), n_points).astype(int)) - 1
    r1, r0 = cy1[idx] / np.maximum(cn1[idx], 1), cy0[idx] / np.maximum(cn0[idx], 1)
    frac = (idx + 1) / len(y)
    return frac, (r1 - r0) * (idx + 1) / len(y) * 1000


def qini_coefficient(y, t, score, n_points: int = 200) -> float:
    """Area between the Qini curve and the random-targeting line (units: incremental/1,000, averaged over cuts)."""
    frac, q = qini_curve(y, t, score, n_points)
    return float(np.trapezoid(q - frac * q[-1], frac))


def slice_lift(y, t, mask) -> float:
    """Treated-minus-control outcome rate inside a boolean mask."""
    y, t, mask = np.asarray(y), np.asarray(t), np.asarray(mask)
    return float(y[mask & (t == 1)].mean() - y[mask & (t == 0)].mean())


def top_mask(score, frac: float) -> np.ndarray:
    score = np.asarray(score)
    k = int(round(frac * len(score)))
    m = np.zeros(len(score), bool)
    m[np.argsort(-score, kind="stable")[:k]] = True
    return m
