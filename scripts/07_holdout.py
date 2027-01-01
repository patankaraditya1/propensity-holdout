"""Step 7: the holdout experiment on the randomized file.

The model is frozen. We score every customer in the randomized test file, take the top
`cutoff` share as the "targeted list", and compare voucher vs no-voucher customers inside it.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from holdout.config import get_logger, load_config
from holdout.modeling import booster_score, load_booster, model_features
from holdout.stats import two_prop_test

log = get_logger("07_holdout")


def slice_summary(df: pd.DataFrame, d: dict, alpha: float) -> dict:
    t, y = df[d["treatment_col"]], df[d["outcome_col"]]
    x1, n1, x0, n0 = int(y[t == 1].sum()), int((t == 1).sum()), int(y[t == 0].sum()), int((t == 0).sum())
    r = two_prop_test(x1, n1, x0, n0, alpha)
    return {"n": len(df), "n_treated": n1, "n_control": n0, "treated_share": n1 / len(df),
            "converters_treated": x1, "converters_control": x0,
            "reported_rate": r["rate_treated"], "control_rate": r["rate_control"], "lift": r["diff"],
            "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_value": r["p_value"],
            "share_incremental": r["diff"] / r["rate_treated"], "mean_score": float(df["score"].mean())}


def main() -> None:
    cfg = load_config()
    d, h, st = cfg["dataset"], cfg["holdout"], cfg["stats"]
    interim, models, rep = (cfg["abs_paths"][k] for k in ("interim_dir", "models_dir", "reports_dir"))
    feats = model_features(cfg)

    test = pd.read_parquet(interim / "test.parquet")
    booster, baseline = load_booster(models / "xgb_propensity.json"), joblib.load(models / "baseline_logreg.joblib")
    test["score"] = booster_score(booster, test[feats])
    test["score_baseline"] = baseline.predict_proba(test[feats])[:, 1]
    test[[d["id_col"], d["treatment_col"], d["outcome_col"], "score", "score_baseline"]].to_parquet(interim / "test_scored.parquet", index=False)

    t, y = test[d["treatment_col"]], test[d["outcome_col"]]
    perf = {
        "xgboost_auc_treated": float(roc_auc_score(y[t == 1], test.loc[t == 1, "score"])),
        "xgboost_auc_control": float(roc_auc_score(y[t == 0], test.loc[t == 0, "score"])),
        "baseline_auc_treated": float(roc_auc_score(y[t == 1], test.loc[t == 1, "score_baseline"])),
    }
    log.info("Model AUC on the randomized file: %s", {k: round(v, 4) for k, v in perf.items()})

    ranks = test["score"].rank(method="first", ascending=False)
    rows = {}
    for c in sorted(set(h["sensitivity_cutoffs"]) | {h["cutoff"]}):
        sl = test[ranks <= int(round(c * len(test)))]
        rows[c] = slice_summary(sl, d, st["alpha"])
    overall = slice_summary(test, d, st["alpha"])
    head = rows[h["cutoff"]]

    tr = pd.read_parquet(interim / "train.parquet", columns=[d["treatment_col"], d["outcome_col"]])
    rt = tr.groupby(d["treatment_col"])[d["outcome_col"]].mean()
    train_gap = float(rt[1] - rt[0])

    out = {"cutoff": h["cutoff"], "headline": head, "sensitivity": rows, "whole_test_file": overall,
           "model_performance_on_randomized_file": perf, "naive_training_file_gap": train_gap,
           "naive_overstatement_vs_headline": train_gap / head["lift"]}
    (rep / "holdout_results.json").write_text(json.dumps(out, indent=2, default=float))

    log.info("HEADLINE top %.0f%% (n=%s: %s treated, %s control)", 100 * h["cutoff"], f"{head['n']:,}", f"{head['n_treated']:,}", f"{head['n_control']:,}")
    log.info("  reported (voucher) %.2f%% | control %.2f%% | lift %+.2f pp [%+.2f, %+.2f] | incremental share %.0f%%",
             100 * head["reported_rate"], 100 * head["control_rate"], 100 * head["lift"], 100 * head["ci_low"], 100 * head["ci_high"], 100 * head["share_incremental"])
    log.info("  whole file: reported %.2f%% | control %.2f%% | lift %+.2f pp", 100 * overall["reported_rate"], 100 * overall["control_rate"], 100 * overall["lift"])
    for c, r in rows.items():
        log.info("  top %3.0f%%: n=%7s reported %.2f%% control %.2f%% lift %+.2f pp [%+.2f, %+.2f] p=%.3g", 100 * c, f"{r['n']:,}",
                 100 * r["reported_rate"], 100 * r["control_rate"], 100 * r["lift"], 100 * r["ci_low"], 100 * r["ci_high"], r["p_value"])


if __name__ == "__main__":
    main()
