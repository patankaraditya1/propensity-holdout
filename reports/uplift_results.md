# Uplift vs propensity targeting

Evaluated on 90,835 held-out customers of the randomized file; top 20% lists.

| Targeting rule | Qini coef. | Voucher rate | Control rate | Lift (pp) | 95% CI | Incremental per 1,000 targeted |
|---|---|---|---|---|---|---|
| Propensity (targeted data) | 0.98 | 11.44% | 10.39% | +1.05 | +0.14 to +1.96 | 10.5 |
| Uplift, trained on targeted data | 0.16 | 7.47% | 6.87% | +0.60 | -0.15 to +1.35 | 6.0 |
| Uplift, trained on randomized data | 0.89 | 7.25% | 6.27% | +0.98 | +0.25 to +1.71 | 9.8 |
| Random | -0.49 | 3.83% | 3.42% | +0.42 | -0.13 to +0.96 | 4.2 |

## Paired difference in top-20% lift vs propensity (bootstrap)

- Uplift, trained on targeted data: -0.45 pp (95% CI -1.17 to +0.24); positive in 10% of resamples
- Uplift, trained on randomized data: -0.08 pp (95% CI -0.83 to +0.68); positive in 42% of resamples

## Overlap of targeted lists (share of the first list also in the second)

- Propensity (targeted data) vs Uplift, trained on targeted data: 55%
- Propensity (targeted data) vs Uplift, trained on randomized data: 49%
- Uplift, trained on targeted data vs Uplift, trained on randomized data: 41%
