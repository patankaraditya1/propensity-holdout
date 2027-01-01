# Model evaluation (validation fold)

| Model | AUC | PR-AUC | Log loss | Brier |
|---|---|---|---|---|
| baseline_logreg | 0.7409 | 0.1541 | 0.1971 | 0.0508 |
| xgboost | 0.7513 | 0.1824 | 0.1938 | 0.0500 |

Base rate 5.66%. Top two deciles capture 51.2% of positives. Largest decile calibration gap 0.85 pp.

## Deciles (1 = highest score)

| Decile | Customers | Predicted | Observed | Lift | Cum. share of positives |
|---|---|---|---|---|---|
| 1 | 4,110 | 19.56% | 18.93% | 3.34 | 33.4% |
| 2 | 4,110 | 10.39% | 10.10% | 1.78 | 51.2% |
| 3 | 4,109 | 6.99% | 7.84% | 1.38 | 65.1% |
| 4 | 4,110 | 5.14% | 5.23% | 0.92 | 74.3% |
| 5 | 4,109 | 3.93% | 4.70% | 0.83 | 82.6% |
| 6 | 4,110 | 3.09% | 3.16% | 0.56 | 88.2% |
| 7 | 4,110 | 2.46% | 2.55% | 0.45 | 92.7% |
| 8 | 4,109 | 1.97% | 1.78% | 0.31 | 95.8% |
| 9 | 4,110 | 1.51% | 1.63% | 0.29 | 98.7% |
| 10 | 4,109 | 0.99% | 0.73% | 0.13 | 100.0% |

The validation fold was used for early stopping, so these numbers are slightly optimistic.
