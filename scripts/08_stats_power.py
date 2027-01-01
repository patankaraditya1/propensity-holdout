"""Step 8: statistical inference, robustness and power for the holdout, plus the key charts."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from holdout.config import get_logger, load_config
from holdout.modeling import model_features
from holdout.plotting import BLUE, INK, INK2, ORANGE, SURFACE, finish, new_fig
from holdout.stats import bootstrap_diff, min_detectable_lift, power_two_prop, required_control_n, two_prop_test

log = get_logger("08_stats_power")


def ipw_slice_effect(test: pd.DataFrame, mask: pd.Series, feats: list[str], d: dict) -> float:
    """Voucher-vs-control difference in the slice after reweighting for any residual imbalance
    (treatment propensity fitted on the whole randomized file)."""
    t, y = test[d["treatment_col"]].to_numpy(), test[d["outcome_col"]].to_numpy()
    X = StandardScaler().fit_transform(test[feats])
    ps = LogisticRegression(max_iter=500).fit(X, t).predict_proba(X)[:, 1]
    w1, w0 = t / ps, (1 - t) / (1 - ps)
    m = mask.to_numpy()
    return float((w1[m] * y[m]).sum() / w1[m].sum() - (w0[m] * y[m]).sum() / w0[m].sum())


def main() -> None:
    cfg = load_config()
    d, h, st, seed = cfg["dataset"], cfg["holdout"], cfg["stats"], cfg["seed"]
    interim, rep, figs = (cfg["abs_paths"][k] for k in ("interim_dir", "reports_dir", "figures_dir"))
    feats = model_features(cfg)
    res = json.loads((rep / "holdout_results.json").read_text())

    scored = pd.read_parquet(interim / "test_scored.parquet")
    test = pd.read_parquet(interim / "test.parquet").merge(scored[[d["id_col"], "score"]], on=d["id_col"], validate="one_to_one")
    ranks = test["score"].rank(method="first", ascending=False)

    # --- inference for each cutoff: asymptotic CI, bootstrap CI, weighted estimate -------------
    table = []
    for c_str, r in res["sensitivity"].items():
        c = float(c_str)
        boot = bootstrap_diff(r["converters_treated"], r["n_treated"], r["converters_control"], r["n_control"], st["n_bootstrap"], seed, st["alpha"])
        mask = ranks <= int(round(c * len(test)))
        table.append({"cutoff": c, **{k: r[k] for k in ("n", "n_treated", "n_control", "reported_rate", "control_rate", "lift", "ci_low", "ci_high", "p_value", "share_incremental")},
                      "boot_low": boot["ci_low"], "boot_high": boot["ci_high"], "ipw_lift": ipw_slice_effect(test, mask, feats, d)})
    tab = pd.DataFrame(table)
    head = tab[np.isclose(tab.cutoff, h["cutoff"])].iloc[0]
    log.info("\n%s", tab[["cutoff", "n", "lift", "ci_low", "ci_high", "boot_low", "boot_high", "ipw_lift", "p_value"]].round(4).to_string(index=False))

    # --- power at the observed rates ------------------------------------------------------------
    p0, p1 = float(head.control_rate), float(head.reported_rate)
    n0, n1 = int(head.n_control), int(head.n_treated)
    ratio = n1 / n0
    N = int(head.n)
    n0_design = int(round(h["design_holdout_fraction"] * N))
    n1_design = N - n0_design
    power = {
        "assumed_control_rate": p0, "assumed_treated_rate": p1,
        "power_at_observed_sizes": power_two_prop(p0, p1, n0, n1, st["alpha"]),
        "min_detectable_lift_at_observed_sizes_pp": 100 * min_detectable_lift(p0, n0, n1, st["power_target"], st["alpha"]),
        "control_n_for_target_power": required_control_n(p0, p1, ratio, st["power_target"], st["alpha"]),
        "design_10pct_holdout": {
            "control_n": n0_design, "treated_n": n1_design,
            "power": power_two_prop(p0, p1, n0_design, n1_design, st["alpha"]),
            "min_detectable_lift_pp": 100 * min_detectable_lift(p0, n0_design, n1_design, st["power_target"], st["alpha"]),
            "control_n_for_target_power": required_control_n(p0, p1, n1_design / n0_design, st["power_target"], st["alpha"]),
        },
        "note": "Power uses the observed rates as the assumed truth; read it as 'if the effect were this size', not as a probability about the observed result.",
    }
    dz = power["design_10pct_holdout"]
    dz["targeted_list_size_for_target_power"] = int(round(dz["control_n_for_target_power"] / h["design_holdout_fraction"]))
    log.info("Power at observed sizes %.2f; MDE %.2f pp; need %s control customers for %.0f%% power", power["power_at_observed_sizes"],
             power["min_detectable_lift_at_observed_sizes_pp"], f"{power['control_n_for_target_power']:,}", 100 * st["power_target"])
    log.info("10%% holdout design (control %s): power %.2f; MDE %.2f pp; list size needed for %.0f%% power: %s", f"{n0_design:,}", dz["power"],
             dz["min_detectable_lift_pp"], 100 * st["power_target"], f"{dz['targeted_list_size_for_target_power']:,}")

    # --- Figure 6: key chart --------------------------------------------------------------------
    fig, ax = new_fig(8.0, 5.0)
    gap, w = 0.03, 0.34
    xs = [0, 1]
    ax.bar(xs[0], 100 * p0, width=w, color=BLUE, label="Would have converted anyway")
    ax.bar(xs[0], 100 * (p1 - p0), bottom=100 * p0 + 0.06, width=w, color=ORANGE, label="Caused by the voucher")
    ax.bar(xs[1], 100 * p0, width=w, color=BLUE)
    ax.errorbar(xs[0], 100 * p1, yerr=[[100 * (head.lift - head.ci_low)], [100 * (head.ci_high - head.lift)]], color=INK2, capsize=5, lw=1.5, fmt="none")
    top = 100 * (p0 + head.ci_high)
    ax.text(xs[0], top + 0.35, f"{100 * p1:.2f}% reported", ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold")
    ax.text(xs[0] + w / 2 + 0.03, 100 * (p0 + (p1 - p0) / 2), f"+{100 * head.lift:.2f} pp\n95% CI {100 * head.ci_low:+.2f} to {100 * head.ci_high:+.2f}",
            ha="left", va="center", fontsize=10, color=INK2)
    ax.text(xs[0], 100 * p0 / 2, f"{100 * p0:.2f}%", ha="center", va="center", fontsize=11, color="white", fontweight="bold")
    ax.text(xs[1], 100 * p0 / 2, f"{100 * p0:.2f}%", ha="center", va="center", fontsize=11, color="white", fontweight="bold")
    ax.set_xticks(xs, [f"Voucher customers\n(n = {n1:,})", f"Control, no voucher\n(n = {n0:,})"])
    ax.set_xlim(-0.6, 1.9)
    ax.set_ylim(0, 100 * (p0 + head.ci_high) * 1.22)
    ax.set_ylabel("Positive-outcome rate (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    finish(fig, figs / "06_reported_vs_incremental.png",
           f"Of the {100 * p1:.2f}% positive-outcome rate reported for the targeted list, only {100 * head.lift:.2f} points were caused by the voucher",
           f"Top {int(100 * h['cutoff'])}% of customers by model score, randomized test file",
           "Model: XGBoost trained on the targeted file; scored once on the randomized file. Source: DESCN public release.", wrap=58)

    # --- Figure 7: power curve ------------------------------------------------------------------
    grid = np.unique(np.round(np.geomspace(300, 60000, 80)).astype(int))
    pw = [power_two_prop(p0, p1, g, int(round(g * ratio)), st["alpha"]) for g in grid]
    fig, ax = new_fig(8.0, 4.6)
    ax.plot(grid, 100 * np.array(pw), color=BLUE)
    ax.axhline(100 * st["power_target"], color=INK2, lw=1)
    ax.text(grid[0], 100 * st["power_target"] + 1.5, f"{int(100 * st['power_target'])}% power", fontsize=9.5, color=INK2)
    for nn, lab, dx, ha in ((n0_design, "10% holdout (9:1 split)", -1.18, "right"), (n0, "Test file's actual control group", 1.1, "left")):
        pwv = power_two_prop(p0, p1, nn, int(round(nn * (n1_design / n0_design if nn == n0_design else ratio))), st["alpha"])
        ax.plot([nn], [100 * pwv], "o", color=ORANGE, ms=9, mec=SURFACE, mew=2, zorder=5)
        ax.text(nn * dx if dx > 0 else nn * 0.85, 100 * pwv - 5 if dx > 0 else 100 * pwv + 2.5, f"{lab}\n{nn:,} control, power {100 * pwv:.0f}%", fontsize=9.5, color=INK, ha=ha, va="top" if dx > 0 else "bottom")
    ax.set_xscale("log")
    ax.set_xticks([500, 1000, 2000, 5000, 10000, 20000, 50000], ["500", "1,000", "2,000", "5,000", "10,000", "20,000", "50,000"])
    ax.set_xlabel("Customers in the control group (log scale)")
    ax.set_ylabel("Power to detect the lift (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    finish(fig, figs / "07_power_curve.png", f"Detecting a {100 * (p1 - p0):.2f}-point lift needs about {int(round(power['control_n_for_target_power'], -2)):,} control customers",
           f"Power of a two-sided test, alpha = {st['alpha']}, assumed rates {100 * p0:.2f}% vs {100 * p1:.2f}%", wrap=56)

    out = {"table": tab.round(6).to_dict("records"), "power": power}
    (rep / "stats_power.json").write_text(json.dumps(out, indent=2, default=float))
    md = ["# Holdout inference and power", "", f"Headline: top {int(100 * h['cutoff'])}% by model score, randomized test file.", "",
          "| Cutoff | Customers | Voucher rate | Control rate | Lift (pp) | 95% CI (Newcombe) | 95% CI (bootstrap) | Weighted lift (pp) | p |", "|---|---|---|---|---|---|---|---|---|"]
    for r in tab.itertuples():
        md.append(f"| top {int(100 * r.cutoff)}% | {r.n:,} | {100 * r.reported_rate:.2f}% | {100 * r.control_rate:.2f}% | {100 * r.lift:+.2f} | "
                  f"{100 * r.ci_low:+.2f} to {100 * r.ci_high:+.2f} | {100 * r.boot_low:+.2f} to {100 * r.boot_high:+.2f} | {100 * r.ipw_lift:+.2f} | {r.p_value:.3g} |")
    md += ["", "## Power", "", f"- Assumed rates: control {100 * p0:.2f}%, voucher {100 * p1:.2f}%.",
           f"- At the actual sizes ({n0:,} control, {n1:,} voucher): power {100 * power['power_at_observed_sizes']:.0f}%; smallest lift detectable with {int(100 * st['power_target'])}% power: {power['min_detectable_lift_at_observed_sizes_pp']:.2f} pp.",
           f"- Control customers needed for {int(100 * st['power_target'])}% power at this ratio: {power['control_n_for_target_power']:,}.",
           f"- If instead only {int(100 * h['design_holdout_fraction'])}% of the list were held out ({dz['control_n']:,} control, {dz['treated_n']:,} voucher): power {100 * dz['power']:.0f}%, "
           f"smallest detectable lift {dz['min_detectable_lift_pp']:.2f} pp; a list of about {dz['targeted_list_size_for_target_power']:,} customers would be needed for {int(100 * st['power_target'])}% power.",
           "", power["note"]]
    (rep / "stats_power.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
