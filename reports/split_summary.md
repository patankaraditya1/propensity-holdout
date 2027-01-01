# Split summary

| Fold | Voucher | Customers | Positives | Rate |
|---|---|---|---|---|
| train | 0 | 576,951 | 5,448 | 0.94% |
| train | 1 | 164,384 | 9,310 | 5.66% |
| valid | 0 | 144,238 | 1,362 | 0.94% |
| valid | 1 | 41,096 | 2,328 | 5.66% |

Seed 42; stratified on voucher x outcome; validation fraction 0.2.
The randomized test file is excluded from this split and used only in `07_holdout.py`.
