"""Step 6: evaluate the models on the validation fold. The randomized test file is not used here."""
import json

import joblib
import numpy as np
import pandas as pd

from holdout.config import get_logger, load_config
from holdout.modeling import binary_metrics, booster_score, decile_table, fit_rows, load_booster, model_features
from holdout.plotting import BLUE, INK, INK2, ORANGE, finish, new_fig
from sklearn.metrics import roc_auc_score

log = get_logger("06_evaluate")


def permutation_importance(score_fn, X, y, features, n_repeats, seed):
    """Drop in AUC when one feature is shuffled (model-agnostic, on held-out rows)."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, score_fn(X))
    out = {}
    for f in features:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].to_numpy())
            drops.append(base - roc_auc_score(y, score_fn(Xp)))
        out[f] = float(np.mean(drops))
    return base, pd.Series(out).sort_values(ascending=False)


def main() -> None:
    cfg = load_config()
    d, m, seed = cfg["dataset"], cfg["modeling"], cfg["seed"]
    interim, models, rep, figs = (cfg["abs_paths"][k] for k in ("interim_dir", "models_dir", "reports_dir", "figures_dir"))
    feats = model_features(cfg)

    train = pd.read_parquet(interim / "train.parquet").merge(pd.read_parquet(interim / "split.parquet"), on=d["id_col"])
    va = fit_rows(train[train.fold == "valid"], cfg)
    X, y = va[feats], va[d["outcome_col"]].to_numpy()

    booster = load_booster(models / "xgb_propensity.json")
    baseline = joblib.load(models / "baseline_logreg.joblib")
    p_xgb, p_base = booster_score(booster, X), baseline.predict_proba(X)[:, 1]
    metrics = {"baseline_logreg": binary_metrics(y, p_base), "xgboost": binary_metrics(y, p_xgb)}
    for k, v in metrics.items():
        log.info("%-16s %s", k, {a: round(b, 4) for a, b in v.items()})

    dec = decile_table(y, p_xgb)
    log.info("\n%s", dec.round(4).to_string(index=False))
    top20 = float(dec.loc[dec.bin <= 2, "positives"].sum() / dec["positives"].sum())
    cal_gap = float((dec["predicted"] - dec["observed"]).abs().max())

    sample = X.sample(m["permutation_rows"], random_state=seed)
    y_sample = pd.Series(y, index=X.index).loc[sample.index].to_numpy()
    base_auc, imp = permutation_importance(lambda Z: booster_score(booster, Z), sample, y_sample, feats, m["permutation_repeats"], seed)
    log.info("Top features by permutation importance: %s", imp.head(6).round(4).to_dict())

    # Figure 3: calibration. Predicted vs observed positive rate by score decile.
    fig, ax = new_fig(6.6, 5.2)
    lim = max(dec["predicted"].max(), dec["observed"].max()) * 105
    ax.plot([0, lim], [0, lim], color=INK2, lw=1, label="Perfect calibration")
    ax.plot(100 * dec["predicted"], 100 * dec["observed"], color=BLUE, marker="o", ms=7, mec="#fcfcfb", mew=2, label="XGBoost, by score decile")
    ax.set_xlabel("Mean predicted rate (%)")
    ax.set_ylabel("Observed rate (%)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    finish(fig, figs / "03_calibration.png", "Predicted rates track observed rates", "Validation fold, customers who received a voucher (n = %s)" % f"{len(y):,}", wrap=48)

    # Figure 4: decile lift.
    fig, ax = new_fig(8.0, 4.4)
    ax.bar(dec["bin"], 100 * dec["observed"], width=0.55, color=BLUE)
    ax.axhline(100 * y.mean(), color=INK2, lw=1)
    ax.text(10.45, 100 * y.mean() + 0.2, f"average {100 * y.mean():.1f}%", ha="right", va="bottom", fontsize=9.5, color=INK2)
    for b, v in zip(dec["bin"], dec["observed"]):
        if b in (1, 2, 10):
            ax.text(b, 100 * v + 0.2, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Score decile (1 = highest predicted)")
    ax.set_ylabel("Observed positive rate (%)")
    ax.grid(axis="x", visible=False)
    finish(fig, figs / "04_decile_lift.png", "The top two deciles hold %.0f%% of positive outcomes" % (100 * top20),
           "Validation fold, customers who received a voucher")

    # Figure 5: permutation importance.
    top = imp.head(10)[::-1]
    fig, ax = new_fig(8.0, 4.6)
    ax.barh(top.index, top.values, height=0.5, color=BLUE)
    for i, v in enumerate(top.values):
        ax.text(v + imp.max() * 0.01, i, f"{v:.4f}", va="center", fontsize=9.5, color=INK)
    ax.set_xlabel("Drop in validation AUC when the feature is shuffled")
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    finish(fig, figs / "05_feature_importance.png", "Two anonymized features stand out; the rest add small amounts",
           "Permutation importance, XGBoost, %s validation rows" % f"{m['permutation_rows']:,}",
           "Feature meanings are anonymized in the source.", wrap=56)

    out = {"metrics": metrics, "deciles": dec.round(6).to_dict("records"), "top20pct_capture_of_positives": top20,
           "max_calibration_gap_pp": 100 * cal_gap, "permutation_importance_top10": imp.head(10).round(6).to_dict(),
           "baseline_auc_for_permutation": base_auc,
           "caveat": "Validation fold was used for early stopping; it is slightly optimistic. Test-file performance is in holdout_results.json."}
    (rep / "evaluation.json").write_text(json.dumps(out, indent=2))
    md = ["# Model evaluation (validation fold)", "", "| Model | AUC | PR-AUC | Log loss | Brier |", "|---|---|---|---|---|"]
    md += [f"| {k} | {v['auc']:.4f} | {v['pr_auc']:.4f} | {v['log_loss']:.4f} | {v['brier']:.4f} |" for k, v in metrics.items()]
    md += ["", f"Base rate {100 * y.mean():.2f}%. Top two deciles capture {100 * top20:.1f}% of positives. "
           f"Largest decile calibration gap {100 * cal_gap:.2f} pp.", "", "## Deciles (1 = highest score)", "",
           "| Decile | Customers | Predicted | Observed | Lift | Cum. share of positives |", "|---|---|---|---|---|---|"]
    md += [f"| {int(r.bin)} | {int(r.n):,} | {100 * r.predicted:.2f}% | {100 * r.observed:.2f}% | {r.lift_vs_avg:.2f} | {100 * r.cum_share_of_positives:.1f}% |" for r in dec.itertuples()]
    md += ["", "The validation fold was used for early stopping, so these numbers are slightly optimistic."]
    (rep / "evaluation.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
