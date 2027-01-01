# EDA summary

## Outcome rate by voucher status

| File | Group | Customers | Positives | Rate |
|---|---|---|---|---|
| Training (targeted) | No voucher | 721,189 | 6,810 | 0.94% |
| Training (targeted) | Voucher | 205,480 | 11,638 | 5.66% |
| Test (randomized) | No voucher | 86,987 | 2,893 | 3.33% |
| Test (randomized) | Voucher | 94,682 | 3,503 | 3.70% |

Training-file gap: **+4.72 pp**. Randomized-file gap: **+0.37 pp**. Ratio: **12.6x**.

## Selection effect (|SMD| between voucher and no-voucher customers)

- Training file: median 0.41, max 0.91 (f9); 67/82 features above 0.1
- Test file: median 0.006, max 0.052 (f44); 0/82 features above 0.1

## Feature types (82 modeled features)

- continuous: 38
- binary: 38
- integer-valued: 6

Most skewed features (|skewness|): f64 (48.1), f51 (36.0), f50 (17.9), f49 (17.2), f48 (11.5)

Feature meanings are anonymized in the source and are not interpreted here.
