"""Splitting, feature selection and metrics shared by the training/evaluation scripts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from holdout.data import feature_columns


def model_features(cfg: dict) -> list[str]:
    drop = set(cfg["modeling"]["drop_features"])
    return [f for f in feature_columns(cfg) if f not in drop]


def make_split(train: pd.DataFrame, cfg: dict) -> pd.Series:
    """Label each training-file row 'train' or 'valid', stratified on (voucher x outcome)."""
    d = cfg["dataset"]
    strata = train[d["treatment_col"]] * 2 + train[d["outcome_col"]]
    idx_train, idx_valid = train_test_split(
        train.index, test_size=cfg["split"]["valid_fraction"], stratify=strata, random_state=cfg["seed"]
    )
    fold = pd.Series("train", index=train.index, name="fold")
    fold.loc[idx_valid] = "valid"
    return fold


def fit_rows(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows the propensity model learns from (default: customers who received the voucher)."""
    if cfg["modeling"]["fit_on"] == "treated":
        return df[df[cfg["dataset"]["treatment_col"]] == 1]
    return df


def binary_metrics(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "base_rate": float(np.mean(y)),
    }


def decile_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Customers sorted by score, cut into equal bins (1 = highest score)."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).sort_values("p", ascending=False)
    df["bin"] = np.arange(len(df)) * n_bins // len(df) + 1
    g = df.groupby("bin").agg(n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean"), positives=("y", "sum"))
    g["lift_vs_avg"] = g["observed"] / df["y"].mean()
    g["cum_share_of_positives"] = g["positives"].cumsum() / g["positives"].sum()
    return g.reset_index()


# --- XGBoost persistence -------------------------------------------------------------------
# xgboost 2.1.4's sklearn wrapper cannot save under scikit-learn 1.9 (`_estimator_type`), so we
# persist and score with the native Booster and always use the early-stopped tree count.
import xgboost as xgb  # noqa: E402


def save_booster(model: xgb.XGBClassifier, path) -> None:
    booster = model.get_booster()
    booster.set_attr(best_iteration=str(model.best_iteration))
    booster.save_model(path)


def load_booster(path) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(path)
    return booster


def booster_score(booster: xgb.Booster, X: pd.DataFrame) -> np.ndarray:
    n_trees = int(booster.attr("best_iteration")) + 1
    return booster.predict(xgb.DMatrix(X), iteration_range=(0, n_trees))
