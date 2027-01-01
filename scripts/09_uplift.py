"""Step 9: uplift targeting vs propensity targeting, evaluated on held-out randomized data.

Uplift score = P(outcome | voucher) - P(outcome | no voucher), from two XGBoost models (T-learner).
  Variant A: both models trained on the biased training file (same data the propensity model saw).
  Variant B: both models trained on one half of the randomized file.
All rankings are evaluated on the other half of the randomized file.
"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

from holdout.config import get_logger, load_config
from holdout.modeling import booster_score, fit_rows, load_booster, model_features
from holdout.plotting import AQUA, BLUE, INK, INK2, ORANGE, SURFACE, finish, new_fig
from holdout.stats import two_prop_test
from holdout.uplift import qini_coefficient, qini_curve, slice_lift, top_mask

log = get_logger("09_uplift")


def fit_xgb(X, y, params, seed, n_jobs, eval_set=None, **kw):
    m = xgb.XGBClassifier(objective="binary:logistic", tree_method="hist", n_jobs=n_jobs, random_state=seed, verbosity=0, **params, **kw)
    m.fit(X, y, eval_set=eval_set, verbose=False)
    return m


def main() -> None:
    cfg = load_config()
    d, m, u, h, seed = cfg["dataset"], cfg["modeling"], cfg["uplift"], cfg["holdout"], cfg["seed"]
    interim, models, rep, figs = (cfg["abs_paths"][k] for k in ("interim_dir", "models_dir", "reports_dir", "figures_dir"))
    feats = model_features(cfg)
    T, Y = d["treatment_col"], d["outcome_col"]
    best = json.loads((rep / "train_summary.json").read_text())["best_params"]

    # ---- Variant A: control-arm model from the biased training file (treated model already exists) ----
    train = pd.read_parquet(interim / "train.parquet").merge(pd.read_parquet(interim / "split.parquet"), on=d["id_col"])
    unt = train[train[T] == 0]
    tr0, va0 = unt[unt.fold == "train"], unt[unt.fold == "valid"]
    ctrl_model = fit_xgb(tr0[feats], tr0[Y], best, seed, m["n_jobs"], eval_set=[(va0[feats], va0[Y])],
                         eval_metric="logloss", n_estimators=m["max_estimators"], learning_rate=m["final_learning_rate"],
                         early_stopping_rounds=m["early_stopping_rounds"])
    log.info("Variant A control-arm model: %d untreated rows, best iteration %d", len(tr0), ctrl_model.best_iteration)

    # ---- split the randomized file: half to train variant B, half to evaluate everything ----
    test = pd.read_parquet(interim / "test.parquet").merge(
        pd.read_parquet(interim / "test_scored.parquet")[[d["id_col"], "score"]], on=d["id_col"], validate="one_to_one")
    strata = test[T] * 2 + test[Y]
    idx_fit, idx_eval = train_test_split(test.index, test_size=u["eval_fraction"], stratify=strata, random_state=seed)
    fit_half, ev = test.loc[idx_fit], test.loc[idx_eval].reset_index(drop=True)
    log.info("Randomized file: %d rows to fit variant B, %d to evaluate", len(fit_half), len(ev))

    p1 = booster_score(load_booster(models / "xgb_propensity.json"), ev[feats])
    p0 = ctrl_model.predict_proba(ev[feats])[:, 1]
    score_a = p1 - p0

    rct = {k: v for k, v in u["rct_model"].items()}
    ft, fc = fit_half[fit_half[T] == 1], fit_half[fit_half[T] == 0]
    mt = fit_xgb(ft[feats], ft[Y], rct, seed, m["n_jobs"])
    mc = fit_xgb(fc[feats], fc[Y], rct, seed, m["n_jobs"])
    score_b = mt.predict_proba(ev[feats])[:, 1] - mc.predict_proba(ev[feats])[:, 1]

    rng = np.random.default_rng(seed)
    scores = {"Propensity (targeted data)": ev["score"].to_numpy(), "Uplift, trained on targeted data": score_a,
              "Uplift, trained on randomized data": score_b, "Random": rng.random(len(ev))}
    y, t = ev[Y].to_numpy(), ev[T].to_numpy()
    cut = h["cutoff"]

    # ---- metrics ----
    res, masks = {}, {}
    for name, s in scores.items():
        masks[name] = top_mask(s, cut)
        mk = masks[name]
        x1, n1, x0, n0 = int(y[mk & (t == 1)].sum()), int((mk & (t == 1)).sum()), int(y[mk & (t == 0)].sum()), int((mk & (t == 0)).sum())
        r = two_prop_test(x1, n1, x0, n0, cfg["stats"]["alpha"])
        res[name] = {"qini_coefficient": qini_coefficient(y, t, s), "n": int(mk.sum()), "n_treated": n1, "n_control": n0,
                     "voucher_rate": r["rate_treated"], "control_rate": r["rate_control"], "lift": r["diff"],
                     "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_value": r["p_value"],
                     "incremental_per_1000_targeted": 1000 * r["diff"]}
    pa, ua, ub = "Propensity (targeted data)", "Uplift, trained on targeted data", "Uplift, trained on randomized data"
    overlap = {f"{a} vs {b}": float((masks[a] & masks[b]).sum() / masks[a].sum()) for a, b in ((pa, ua), (pa, ub), (ua, ub))}

    # paired bootstrap of the top-20% lift difference vs propensity (resample customers; membership fixed)
    n = len(y)
    diffs = {ua: [], ub: []}
    for _ in range(u["n_bootstrap"]):
        i = rng.integers(0, n, n)
        yb, tb = y[i], t[i]
        lp = slice_lift(yb, tb, masks[pa][i])
        for k in diffs:
            diffs[k].append(slice_lift(yb, tb, masks[k][i]) - lp)
    paired = {k: {"mean_diff_pp": 100 * float(np.mean(v)), "ci_low_pp": 100 * float(np.quantile(v, 0.025)),
                  "ci_high_pp": 100 * float(np.quantile(v, 0.975)), "share_bootstrap_positive": float(np.mean(np.array(v) > 0))} for k, v in diffs.items()}

    for k, r in res.items():
        log.info("%-36s Qini %7.3f | top %d%%: voucher %.2f%% control %.2f%% lift %+.2f pp [%+.2f, %+.2f]", k, r["qini_coefficient"],
                 100 * cut, 100 * r["voucher_rate"], 100 * r["control_rate"], 100 * r["lift"], 100 * r["ci_low"], 100 * r["ci_high"])
    log.info("Overlap of targeted lists: %s", {k: round(v, 2) for k, v in overlap.items()})
    log.info("Paired difference in top-%d%% lift vs propensity: %s", 100 * cut, {k: {a: round(b, 3) for a, b in v.items()} for k, v in paired.items()})

    # ---- figures ----
    fig, ax = new_fig(8.0, 5.0)
    colors = {pa: BLUE, ua: ORANGE, ub: AQUA}
    for name, col in colors.items():
        f, q = qini_curve(y, t, scores[name])
        ax.plot(100 * f, q, color=col, label=name)
    overall = (y[t == 1].mean() - y[t == 0].mean()) * 1000
    ax.plot([0, 100], [0, overall], color=INK2, lw=1.2, label="Random targeting (straight line)")
    ax.axvline(100 * cut, color=INK2, lw=0.8)
    ax.text(100 * cut + 1, ax.get_ylim()[0] + 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "top 20%", fontsize=9, color=INK2)
    ax.set_xlabel("Share of customers targeted, in model order (%)")
    ax.set_ylabel("Incremental positive outcomes per 1,000 customers")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right")
    finish(fig, figs / "08_qini_curves.png", "On this data, uplift ranking did not beat propensity ranking",
           f"Qini curves on {len(ev):,} held-out customers from the randomized file", wrap=60)

    names = [pa, ua, ub]
    fig, ax = new_fig(8.0, 3.8)
    for i, name in enumerate(names[::-1]):
        r = res[name]
        ax.plot([100 * r["ci_low"], 100 * r["ci_high"]], [i, i], color=colors[name], lw=2)
        ax.plot([100 * r["lift"]], [i], "o", color=colors[name], ms=9, mec=SURFACE, mew=2)
        ax.text(100 * r["ci_high"] + 0.08, i, f"{100 * r['lift']:+.2f} pp", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(3), names[::-1])
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel(f"Lift in the top {int(100 * cut)}%: voucher minus control (pp), 95% CI")
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    finish(fig, figs / "09_lift_by_targeting.png", f"Incremental lift in the top {int(100 * cut)}% under three targeting rules",
           f"Randomized evaluation half, n = {len(ev):,}; each list holds {res[pa]['n']:,} customers", wrap=60)

    out = {"cutoff": cut, "eval_rows": int(len(ev)), "fit_rows_variant_b": int(len(fit_half)), "results": res,
           "list_overlap": overlap, "paired_bootstrap_vs_propensity": paired}
    (rep / "uplift_results.json").write_text(json.dumps(out, indent=2, default=float))
    md = ["# Uplift vs propensity targeting", "", f"Evaluated on {len(ev):,} held-out customers of the randomized file; top {int(100 * cut)}% lists.", "",
          "| Targeting rule | Qini coef. | Voucher rate | Control rate | Lift (pp) | 95% CI | Incremental per 1,000 targeted |", "|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        md.append(f"| {k} | {r['qini_coefficient']:.2f} | {100 * r['voucher_rate']:.2f}% | {100 * r['control_rate']:.2f}% | {100 * r['lift']:+.2f} | "
                  f"{100 * r['ci_low']:+.2f} to {100 * r['ci_high']:+.2f} | {r['incremental_per_1000_targeted']:.1f} |")
    md += ["", "## Paired difference in top-20% lift vs propensity (bootstrap)", ""]
    md += [f"- {k}: {v['mean_diff_pp']:+.2f} pp (95% CI {v['ci_low_pp']:+.2f} to {v['ci_high_pp']:+.2f}); positive in {100 * v['share_bootstrap_positive']:.0f}% of resamples" for k, v in paired.items()]
    md += ["", "## Overlap of targeted lists (share of the first list also in the second)", ""] + [f"- {k}: {100 * v:.0f}%" for k, v in overlap.items()]
    (rep / "uplift_results.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
