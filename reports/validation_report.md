# Data validation report

| Status | Check | Detail |
|---|---|---|
| PASS | train: schema | 86 columns in expected order |
| PASS | train: nulls/inf | nulls=0, inf=0 |
| PASS | train: treatment/outcome binary | both are 0/1 |
| PASS | train: duplicate ids | 0 duplicated data_id |
| PASS | train: group counts match README | all four groups match |
| WARN | train: constant features | constant: ['f70'] |
| PASS | train: outcome rate by arm | untreated 0.94%, treated 5.66%, difference +4.72 pp |
| PASS | test: schema | 86 columns in expected order |
| PASS | test: nulls/inf | nulls=0, inf=0 |
| PASS | test: treatment/outcome binary | both are 0/1 |
| PASS | test: duplicate ids | 0 duplicated data_id |
| PASS | test: group counts match README | all four groups match |
| WARN | test: constant features | constant: ['f70'] |
| PASS | test: outcome rate by arm | untreated 3.33%, treated 3.70%, difference +0.37 pp |
| PASS | train/test id overlap | 0 ids appear in both files |
| PASS | test: covariate balance (SMD) | max |SMD| = 0.052 (f44); fail threshold 0.1 |
| WARN | test: residual imbalance vs chance | 11/82 features beyond 3 standard errors (chance expects ~0.2); largest: f44, f43, f57 |
| WARN | test: treatment predictable from features? | CV AUC = 0.521 (0.5 means no); warn above 0.51 |
| PASS | test: effect robust to residual imbalance | raw difference 0.374 pp vs propensity-weighted 0.365 pp (shift 0.009 pp; limit 0.05) |
| PASS | train: selection bias present (expected) | median |SMD| = 0.41, max = 0.91, 67/82 features above 0.1; treatment CV AUC = 0.905 on a 200,000-row sample |
