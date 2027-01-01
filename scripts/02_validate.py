"""Step 2: validate the raw data and write a report plus parquet copies for fast loading."""
import json
import sys

from holdout.config import get_logger, load_config
from holdout.data import feature_columns, load_raw
from holdout import validation as v

log = get_logger("02_validate")


def main() -> int:
    cfg = load_config()
    seed = cfg["seed"]
    feats = feature_columns(cfg)
    train, test = load_raw(cfg, "train"), load_raw(cfg, "test")
    log.info("Loaded train %s and test %s", train.shape, test.shape)

    checks = []
    for split, df in (("train", train), ("test", test)):
        checks += [
            v.check_schema(df, cfg, split),
            v.check_nulls_and_inf(df, split),
            v.check_binary(df, cfg, split),
            v.check_duplicates(df, cfg, split),
            v.check_group_counts(df, cfg, split),
            v.check_constant_features(df, feats, split),
            v.check_rates(df, cfg, split),
        ]
    checks.append(v.check_id_overlap(train, test, cfg))
    log.info("Running randomization and selection checks (fits small models)")
    checks += v.check_randomization(test, feats, cfg, seed)
    checks += v.check_selection(train, feats, cfg, seed)

    # Persist: parquet copies for fast downstream loading, and the report.
    interim = cfg["abs_paths"]["interim_dir"]
    interim.mkdir(parents=True, exist_ok=True)
    train.to_parquet(interim / "train.parquet", index=False)
    test.to_parquet(interim / "test.parquet", index=False)

    reports = cfg["abs_paths"]["reports_dir"]
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "validation_report.json").write_text(json.dumps([c.as_dict() for c in checks], indent=2))
    lines = ["# Data validation report", "", "| Status | Check | Detail |", "|---|---|---|"]
    lines += [f"| {c.status.upper()} | {c.name} | {c.detail} |" for c in checks]
    (reports / "validation_report.md").write_text("\n".join(lines) + "\n")

    for c in checks:
        log.info("%-5s %s: %s", c.status.upper(), c.name, c.detail)
    failed = [c for c in checks if c.status == v.FAIL]
    if failed:
        log.error("%d check(s) failed", len(failed))
        return 1
    log.info("All checks passed (%d warnings)", sum(c.status == v.WARN for c in checks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
