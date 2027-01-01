"""Step 5: train the propensity models. Logistic-regression baseline, then tuned XGBoost."""
import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from scipy.stats import loguniform, randint, uniform
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from holdout.config import get_logger, load_config
from holdout.modeling import binary_metrics, booster_score, fit_rows, load_booster, model_features, save_booster

log = get_logger("05_train")


def main() -> None:
    cfg = load_config()
    d, m, seed = cfg["dataset"], cfg["modeling"], cfg["seed"]
    interim, models = cfg["abs_paths"]["interim_dir"], cfg["abs_paths"]["models_dir"]
    feats = model_features(cfg)

    train = pd.read_parquet(interim / "train.parquet")
    split = pd.read_parquet(interim / "split.parquet")
    train = train.merge(split, on=d["id_col"], validate="one_to_one")
    tr, va = fit_rows(train[train.fold == "train"], cfg), fit_rows(train[train.fold == "valid"], cfg)
    Xtr, ytr, Xva, yva = tr[feats], tr[d["outcome_col"]], va[feats], va[d["outcome_col"]]
    log.info("Fitting on %s rows: train %s (%.2f%% positive), valid %s", m["fit_on"], Xtr.shape, 100 * ytr.mean(), Xva.shape)

    # 1) Baseline: standardized logistic regression.
    t0 = time.time()
    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0)).fit(Xtr, ytr)
    base_valid = binary_metrics(yva, base.predict_proba(Xva)[:, 1])
    log.info("Baseline valid: %s (%.0fs)", {k: round(v, 4) for k, v in base_valid.items()}, time.time() - t0)

    # 2) XGBoost: randomized search with stratified CV on the training part only.
    estimator = xgb.XGBClassifier(
        objective="binary:logistic", tree_method="hist", n_estimators=m["search_n_estimators"],
        learning_rate=m["search_learning_rate"], n_jobs=m["n_jobs"], random_state=seed, verbosity=0,
    )
    space = {
        "max_depth": randint(2, 9),
        "min_child_weight": loguniform(1, 100),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.4, 0.6),
        "reg_lambda": loguniform(1, 100),
        "reg_alpha": loguniform(1e-3, 10),
        "gamma": uniform(0, 5),
    }
    search = RandomizedSearchCV(
        estimator, space, n_iter=m["search_iterations"], random_state=seed, refit=False,
        cv=StratifiedKFold(m["cv_folds"], shuffle=True, random_state=seed),
        scoring={"auc": "roc_auc", "pr_auc": "average_precision", "log_loss": "neg_log_loss"},
    )
    t0 = time.time()
    search.fit(Xtr, ytr)
    log.info("Search done in %.0fs", time.time() - t0)
    cv = pd.DataFrame(search.cv_results_)
    cols = ["rank_test_auc", "mean_test_auc", "std_test_auc", "mean_test_pr_auc", "mean_test_log_loss"] + [f"param_{k}" for k in space]
    cv = cv[cols].sort_values("rank_test_auc")
    cv.to_csv(cfg["abs_paths"]["reports_dir"] / "cv_results.csv", index=False)
    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.cv_results_["params"][int(cv.index[0])].items()}
    log.info("Best CV AUC %.4f (+/- %.4f); params %s", cv.iloc[0]["mean_test_auc"], cv.iloc[0]["std_test_auc"], best)

    # 3) Final model: best params, lower learning rate, early stopping on the validation fold.
    final = xgb.XGBClassifier(
        objective="binary:logistic", tree_method="hist", eval_metric="logloss", n_jobs=m["n_jobs"], random_state=seed, verbosity=0,
        n_estimators=m["max_estimators"], learning_rate=m["final_learning_rate"],
        early_stopping_rounds=m["early_stopping_rounds"], **best,
    )
    t0 = time.time()
    final.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    xgb_valid = binary_metrics(yva, final.predict_proba(Xva)[:, 1])
    log.info("XGBoost valid: %s; best iteration %d (%.0fs)", {k: round(v, 4) for k, v in xgb_valid.items()}, final.best_iteration, time.time() - t0)

    models.mkdir(parents=True, exist_ok=True)
    save_booster(final, models / "xgb_propensity.json")
    reloaded = booster_score(load_booster(models / "xgb_propensity.json"), Xva)
    assert np.allclose(reloaded, final.predict_proba(Xva)[:, 1], atol=1e-6), "reloaded booster differs from trained model"
    joblib.dump(base, models / "baseline_logreg.joblib")
    summary = {
        "seed": seed, "fit_on": m["fit_on"], "n_features": len(feats), "features": feats,
        "rows": {"train": int(len(tr)), "valid": int(len(va))},
        "best_params": best, "final_learning_rate": m["final_learning_rate"], "best_iteration": int(final.best_iteration),
        "cv": {"auc_mean": float(cv.iloc[0]["mean_test_auc"]), "auc_std": float(cv.iloc[0]["std_test_auc"]),
               "folds": m["cv_folds"], "iterations": m["search_iterations"]},
        "valid_metrics": {"baseline_logreg": base_valid, "xgboost": xgb_valid},
        "versions": {"xgboost": xgb.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "note": "Validation fold is used for early stopping; use 06_evaluate/07_holdout for reporting.",
    }
    (cfg["abs_paths"]["reports_dir"] / "train_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Saved models/ and reports/train_summary.json")


if __name__ == "__main__":
    main()
