# Holdout inference and power

Headline: top 20% by model score, randomized test file.

| Cutoff | Customers | Voucher rate | Control rate | Lift (pp) | 95% CI (Newcombe) | 95% CI (bootstrap) | Weighted lift (pp) | p |
|---|---|---|---|---|---|---|---|---|
| top 5% | 9,083 | 18.75% | 17.97% | +0.77 | -0.82 to +2.37 | -0.81 to +2.40 | +0.82 | 0.341 |
| top 10% | 18,167 | 15.27% | 14.16% | +1.11 | +0.07 to +2.13 | +0.08 to +2.14 | +1.15 | 0.0358 |
| top 20% | 36,334 | 11.46% | 10.49% | +0.97 | +0.33 to +1.61 | +0.31 to +1.61 | +0.98 | 0.00316 |
| top 30% | 54,501 | 9.07% | 8.26% | +0.82 | +0.34 to +1.29 | +0.34 to +1.32 | +0.81 | 0.000725 |
| top 50% | 90,834 | 6.47% | 5.87% | +0.60 | +0.28 to +0.91 | +0.29 to +0.92 | +0.59 | 0.000191 |

## Power

- Assumed rates: control 10.49%, voucher 11.46%.
- At the actual sizes (17,334 control, 19,000 voucher): power 84%; smallest lift detectable with 80% power: 0.92 pp.
- Control customers needed for 80% power at this ratio: 15,558.
- If instead only 10% of the list were held out (3,633 control, 32,701 voucher): power 44%, smallest detectable lift 1.51 pp; a list of about 87,750 customers would be needed for 80% power.

Power uses the observed rates as the assumed truth; read it as 'if the effect were this size', not as a probability about the observed result.
