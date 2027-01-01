"""Step 4: split the training file into train/valid. The randomized test file is not touched."""
import pandas as pd

from holdout.config import get_logger, load_config
from holdout.modeling import make_split

log = get_logger("04_split")


def main() -> None:
    cfg = load_config()
    d, interim = cfg["dataset"], cfg["abs_paths"]["interim_dir"]
    train = pd.read_parquet(interim / "train.parquet", columns=[d["id_col"], d["treatment_col"], d["outcome_col"]])
    fold = make_split(train, cfg)
    out = pd.DataFrame({d["id_col"]: train[d["id_col"]], "fold": fold})
    out.to_parquet(interim / "split.parquet", index=False)

    train["fold"] = fold
    summ = train.groupby(["fold", d["treatment_col"]])[d["outcome_col"]].agg(n="size", positives="sum", rate="mean").reset_index()
    log.info("\n%s", summ.to_string(index=False))
    # Stratification check: outcome rate per arm should match across folds.
    piv = summ.pivot(index=d["treatment_col"], columns="fold", values="rate")
    assert (piv["train"] - piv["valid"]).abs().max() < 0.002, "stratification drifted"

    lines = ["# Split summary", "", "| Fold | Voucher | Customers | Positives | Rate |", "|---|---|---|---|---|"]
    lines += [f"| {r.fold} | {int(r.is_treat)} | {r.n:,} | {r.positives:,} | {100 * r.rate:.2f}% |" for r in summ.itertuples()]
    lines += ["", f"Seed {cfg['seed']}; stratified on voucher x outcome; validation fraction {cfg['split']['valid_fraction']}.",
              "The randomized test file is excluded from this split and used only in `07_holdout.py`."]
    (cfg["abs_paths"]["reports_dir"] / "split_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
