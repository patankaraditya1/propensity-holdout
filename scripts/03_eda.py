"""Step 3: exploratory analysis. Base rates, feature types, and the selection effect."""
import numpy as np
import pandas as pd

from holdout.config import get_logger, load_config
from holdout.modeling import model_features
from holdout.plotting import BLUE, INK, INK2, ORANGE, SURFACE, finish, new_fig
from holdout.validation import smd_table

log = get_logger("03_eda")


def rate_table(df, d):
    g = df.groupby(d["treatment_col"])[d["outcome_col"]].agg(["size", "sum", "mean"])
    g.columns = ["n", "positives", "rate"]
    return g


def kind(s: pd.Series) -> str:
    u = s.nunique()
    if u <= 2:
        return "binary"
    if (s % 1 == 0).all():
        return "integer-valued"
    return "continuous"


def main() -> None:
    cfg = load_config()
    d, interim = cfg["dataset"], cfg["abs_paths"]["interim_dir"]
    feats = model_features(cfg)
    train, test = pd.read_parquet(interim / "train.parquet"), pd.read_parquet(interim / "test.parquet")

    rt, rs = rate_table(train, d), rate_table(test, d)
    gap_tr, gap_te = rt.loc[1, "rate"] - rt.loc[0, "rate"], rs.loc[1, "rate"] - rs.loc[0, "rate"]
    log.info("Training file gap %.2f pp; randomized file gap %.2f pp (%.1fx)", 100 * gap_tr, 100 * gap_te, gap_tr / gap_te)

    smd_tr = smd_table(train, feats, d["treatment_col"]).abs().sort_values(ascending=False)
    smd_te = smd_table(test, feats, d["treatment_col"]).abs().sort_values(ascending=False)
    kinds = train[feats].apply(kind).value_counts()
    skew = train[feats].skew().abs().sort_values(ascending=False)

    # Figure 1: the same comparison, two ways of assigning vouchers.
    fig, ax = new_fig(8.0, 4.8)
    x = np.arange(2)
    w = 0.22
    vals = {"No voucher": [rt.loc[0, "rate"], rs.loc[0, "rate"]], "Voucher": [rt.loc[1, "rate"], rs.loc[1, "rate"]]}
    for i, (lab, col) in enumerate((("No voucher", ORANGE), ("Voucher", BLUE))):
        pos = x + (i - 0.5) * (w + 0.02)
        ax.bar(pos, [100 * v for v in vals[lab]], width=w, color=col, label=lab)
        for p, v in zip(pos, vals[lab]):
            ax.text(p, 100 * v + 0.12, f"{100 * v:.2f}%", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(x, ["Training file\n(team chose who got a voucher)", "Test file\n(randomized)"])
    ax.set_ylabel("Positive-outcome rate (%)")
    ax.set_ylim(0, 7.4)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.02))
    ax.text(0.0, 6.55, f"gap {100 * gap_tr:+.2f} pp", ha="center", fontsize=10.5, color=INK2)
    ax.text(1.0, 4.75, f"gap {100 * gap_te:+.2f} pp", ha="center", fontsize=10.5, color=INK2)
    finish(fig, cfg["abs_paths"]["figures_dir"] / "01_naive_vs_randomized.png",
           f"A {100 * gap_tr:.2f}-point gap when a team chose who got the voucher, {100 * gap_te:.2f} when it was random",
           "Positive-outcome rate by voucher status, public Lazada voucher data (DESCN release)",
           "The two files are different customer samples, so the comparison is illustrative. Source: Zhong et al., DESCN, KDD 2022.")

    # Figure 2: how different are voucher and no-voucher customers, feature by feature?
    fig, ax = new_fig(8.0, 4.6)
    r = np.arange(1, len(feats) + 1)
    ax.plot(r, smd_tr.values, color=ORANGE, label="Training file (targeted)")
    ax.plot(r, smd_te.values, color=BLUE, label="Test file (randomized)")
    ax.axhline(0.1, color=INK2, lw=1, ls="-")
    ax.text(len(feats), 0.11, "0.1 = common 'balanced' threshold", ha="right", va="bottom", fontsize=9, color=INK2)
    ax.set_xlabel("Features, ranked by size of difference")
    ax.set_ylabel("|Standardized mean difference|")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.88))
    finish(fig, cfg["abs_paths"]["figures_dir"] / "02_balance_smd.png",
           "Targeting made voucher and no-voucher customers different; randomization did not",
           "Gap between the two groups on each of 82 features (0 = identical)")

    rep = cfg["abs_paths"]["reports_dir"]
    md = ["# EDA summary", "", "## Outcome rate by voucher status", "",
          "| File | Group | Customers | Positives | Rate |", "|---|---|---|---|---|"]
    for name, t in (("Training (targeted)", rt), ("Test (randomized)", rs)):
        for k, lab in ((0, "No voucher"), (1, "Voucher")):
            md.append(f"| {name} | {lab} | {t.loc[k, 'n']:,} | {t.loc[k, 'positives']:,} | {100 * t.loc[k, 'rate']:.2f}% |")
    md += ["", f"Training-file gap: **{100 * gap_tr:+.2f} pp**. Randomized-file gap: **{100 * gap_te:+.2f} pp**. "
           f"Ratio: **{gap_tr / gap_te:.1f}x**.", "",
           "## Selection effect (|SMD| between voucher and no-voucher customers)", "",
           f"- Training file: median {smd_tr.median():.2f}, max {smd_tr.max():.2f} ({smd_tr.index[0]}); {int((smd_tr > 0.1).sum())}/{len(feats)} features above 0.1",
           f"- Test file: median {smd_te.median():.3f}, max {smd_te.max():.3f} ({smd_te.index[0]}); {int((smd_te > 0.1).sum())}/{len(feats)} features above 0.1", "",
           "## Feature types (82 modeled features)", ""] + [f"- {k}: {v}" for k, v in kinds.items()] + [
           "", f"Most skewed features (|skewness|): " + ", ".join(f"{k} ({v:.1f})" for k, v in skew.head(5).items()),
           "", "Feature meanings are anonymized in the source and are not interpreted here."]
    (rep / "eda.md").write_text("\n".join(md) + "\n")
    log.info("Wrote reports/eda.md and 2 figures")


if __name__ == "__main__":
    main()
