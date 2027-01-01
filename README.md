# Propensity models vs randomized holdouts

A model's reported conversion overstates its impact, because many targeted customers would have
converted anyway. A randomized holdout shows by how much. This repo reproduces that gap on a public
dataset with a fully scripted pipeline.

**Data.** Lazada voucher data released with the DESCN paper (Zhong et al., KDD 2022): a *targeted*
training file (a team chose who got a voucher) and a *randomized* test file. All data is public.
Feature names are anonymized in the source, so no feature is interpreted here. The dataset's
license is unclear (see "Data and license" below).

## Run it
```bash
brew install libomp                      # macOS only, needed by xgboost
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt && python -m pip install -e .
./scripts/run_all.sh                     # ~3 minutes; deterministic (seed in configs/config.yaml)
```

## Pipeline
| Script | Output |
|---|---|
| `01_download.py` | Download and checksum-verify the data |
| `02_validate.py` | 19 data-quality and design checks -> `reports/validation_report.md` |
| `03_eda.py` | Base rates and selection effect -> `reports/eda.md`, figures 01-02 |
| `04_split.py` | Stratified train/valid split of the targeted file (test file untouched) |
| `05_train.py` | Logistic-regression baseline + XGBoost 2.1.4 (CV search, early stopping) |
| `06_evaluate.py` | Validation metrics, calibration, deciles, importance -> figures 03-05 |
| `07_holdout.py` | Score the randomized file once; top-20% targeted list vs control |
| `08_stats_power.py` | Confidence intervals, bootstrap, weighted check, power -> figures 06-07 |
| `09_uplift.py` | Two-model uplift vs propensity targeting on held-out randomized data -> figures 08-09 |

Design rules: the randomized file is used only in steps 7-8; the 20% cutoff is fixed in the config
before scoring; every setting lives in `configs/config.yaml`.

## Data and license
The source repository's LICENSE file is a copy of the nginx/Tengine source license and does not clearly
cover the data. The data is therefore **not redistributed** here: `01_download.py` fetches it from the
authors' link. Cite: Zhong et al., "Descn: Deep Entire Space Cross Networks for Individual Treatment
Effect Estimation", KDD 2022.
