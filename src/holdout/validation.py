"""Data-quality and design checks. Each check returns a Check; none print or exit."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PASS, WARN, FAIL = "pass", "warn", "fail"


@dataclass
class Check:
    name: str
    status: str
    detail: str

    def as_dict(self) -> dict:
        return asdict(self)


def standardized_mean_diff(x: pd.Series, treated: pd.Series) -> float:
    """(mean_treated - mean_control) / pooled sd. |SMD| < 0.1 is the usual 'balanced' rule."""
    a, b = x[treated == 1], x[treated == 0]
    pooled = np.sqrt((a.var(ddof=0) + b.var(ddof=0)) / 2)
    return 0.0 if pooled == 0 else float((a.mean() - b.mean()) / pooled)


def smd_table(df: pd.DataFrame, features: list[str], treat_col: str) -> pd.Series:
    return pd.Series({f: standardized_mean_diff(df[f], df[treat_col]) for f in features})


def check_schema(df, cfg, split) -> Check:
    d = cfg["dataset"]
    expected = [d["id_col"], d["outcome_col"], d["treatment_col"]] + [f"f{i}" for i in range(d["n_features"])]
    if list(df.columns) == expected:
        return Check(f"{split}: schema", PASS, f"{len(expected)} columns in expected order")
    missing = sorted(set(expected) - set(df.columns))
    extra = sorted(set(df.columns) - set(expected))
    return Check(f"{split}: schema", FAIL, f"missing={missing[:5]} extra={extra[:5]}")


def check_nulls_and_inf(df, split) -> Check:
    nulls = int(df.isna().sum().sum())
    infs = int(np.isinf(df.select_dtypes("number")).sum().sum())
    ok = nulls == 0 and infs == 0
    return Check(f"{split}: nulls/inf", PASS if ok else FAIL, f"nulls={nulls}, inf={infs}")


def check_binary(df, cfg, split) -> Check:
    d = cfg["dataset"]
    bad = [c for c in (d["treatment_col"], d["outcome_col"]) if not set(df[c].unique()) <= {0, 1}]
    return Check(f"{split}: treatment/outcome binary", FAIL if bad else PASS, f"non-binary columns: {bad}" if bad else "both are 0/1")


def check_duplicates(df, cfg, split) -> Check:
    n = int(df[cfg["dataset"]["id_col"]].duplicated().sum())
    return Check(f"{split}: duplicate ids", PASS if n == 0 else FAIL, f"{n} duplicated {cfg['dataset']['id_col']}")


def check_id_overlap(train, test, cfg) -> Check:
    col = cfg["dataset"]["id_col"]
    n = len(set(train[col]) & set(test[col]))
    return Check("train/test id overlap", PASS if n == 0 else FAIL, f"{n} ids appear in both files")


def check_group_counts(df, cfg, split) -> Check:
    d = cfg["dataset"]
    exp = cfg["expected"][split]
    problems = []
    for name, t in (("treated", 1), ("untreated", 0)):
        g = df[df[d["treatment_col"]] == t]
        n, pos = len(g), int(g[d["outcome_col"]].sum())
        if (n, pos) != (exp[name]["n"], exp[name]["positives"]):
            problems.append(f"{name}: got n={n}, pos={pos}; README says n={exp[name]['n']}, pos={exp[name]['positives']}")
    return Check(f"{split}: group counts match README", FAIL if problems else PASS, "; ".join(problems) or "all four groups match")


def check_constant_features(df, features, split) -> Check:
    const = [f for f in features if df[f].nunique() == 1]
    return Check(f"{split}: constant features", WARN if const else PASS, f"constant: {const}" if const else "none")


def treatment_auc(df, features, treat_col, seed, max_rows=None) -> float:
    """Cross-validated AUC of predicting treatment from features.
    ~0.5 means treatment is unrelated to features (randomized); high means selection."""
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed)
    feats = [f for f in features if df[f].nunique() > 1]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    p = cross_val_predict(model, df[feats], df[treat_col], cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(df[treat_col], p))


def ipw_effect(df, features, cfg) -> tuple[float, float]:
    """(raw difference, inverse-propensity-weighted difference) in outcome rate, treated minus control."""
    d = cfg["dataset"]
    y, t = df[d["outcome_col"]].to_numpy(), df[d["treatment_col"]].to_numpy()
    feats = [f for f in features if df[f].nunique() > 1]
    X = StandardScaler().fit_transform(df[feats])
    ps = LogisticRegression(max_iter=500).fit(X, t).predict_proba(X)[:, 1]
    w1, w0 = t / ps, (1 - t) / (1 - ps)
    raw = y[t == 1].mean() - y[t == 0].mean()
    adj = (w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum()
    return float(raw), float(adj)


def check_randomization(df, features, cfg, seed) -> list[Check]:
    """Balance on a randomized file. Hard-fail only on practically large imbalance; a small but
    statistically detectable imbalance is a warning, and we measure how much it moves the effect."""
    v, t = cfg["validation"], cfg["dataset"]["treatment_col"]
    feats = [f for f in features if df[f].nunique() > 1]
    smd = smd_table(df, feats, t)
    worst = smd.abs().sort_values(ascending=False)
    n1, n0 = int((df[t] == 1).sum()), int((df[t] == 0).sum())
    se = float(np.sqrt(1 / n1 + 1 / n0))
    n_extreme = int((smd.abs() / se > 3).sum())
    auc = treatment_auc(df, features, t, seed)
    raw, adj = ipw_effect(df, features, cfg)
    shift_pp = 100 * abs(raw - adj)
    return [
        Check("test: covariate balance (SMD)", PASS if worst.iloc[0] < v["max_abs_smd_randomized"] else FAIL,
              f"max |SMD| = {worst.iloc[0]:.3f} ({worst.index[0]}); fail threshold {v['max_abs_smd_randomized']}"),
        Check("test: residual imbalance vs chance", PASS if n_extreme <= 1 else WARN,
              f"{n_extreme}/{len(feats)} features beyond 3 standard errors (chance expects ~{len(feats) * 0.0027:.1f}); "
              f"largest: {', '.join(worst.index[:3])}"),
        Check("test: treatment predictable from features?", PASS if auc <= v["max_treatment_auc_randomized"] else WARN,
              f"CV AUC = {auc:.3f} (0.5 means no); warn above {v['max_treatment_auc_randomized']}"),
        Check("test: effect robust to residual imbalance", PASS if shift_pp < v["max_effect_shift_pp"] else FAIL,
              f"raw difference {100 * raw:.3f} pp vs propensity-weighted {100 * adj:.3f} pp (shift {shift_pp:.3f} pp; limit {v['max_effect_shift_pp']})"),
    ]


def check_selection(df, features, cfg, seed) -> list[Check]:
    v, t = cfg["validation"], cfg["dataset"]["treatment_col"]
    smd = smd_table(df, [f for f in features if df[f].nunique() > 1], t).abs()
    auc = treatment_auc(df, features, t, seed, max_rows=v["treatment_auc_train_sample"])
    return [Check("train: selection bias present (expected)", PASS if auc > 0.7 else WARN,
                  f"median |SMD| = {smd.median():.2f}, max = {smd.max():.2f}, {int((smd > 0.1).sum())}/{len(smd)} features above 0.1; "
                  f"treatment CV AUC = {auc:.3f} on a {v['treatment_auc_train_sample']:,}-row sample")]


def check_rates(df, cfg, split) -> Check:
    d = cfg["dataset"]
    r = df.groupby(d["treatment_col"])[d["outcome_col"]].mean()
    return Check(f"{split}: outcome rate by arm", PASS,
                 f"untreated {100 * r[0]:.2f}%, treated {100 * r[1]:.2f}%, difference {100 * (r[1] - r[0]):+.2f} pp")
