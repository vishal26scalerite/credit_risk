# Optimal Threshold Report

Model reviewed: `lightgbm`
Best F1 threshold in this grid: `0.65`

## Threshold Grid

| model | threshold | precision_default | recall_default | f1_default |
| --- | --- | --- | --- | --- |
| lightgbm | 0.0500 | 0.2986 | 1.0000 | 0.4598 |
| lightgbm | 0.1000 | 0.3001 | 0.9998 | 0.4616 |
| lightgbm | 0.1500 | 0.3070 | 0.9978 | 0.4696 |
| lightgbm | 0.2000 | 0.3162 | 0.9931 | 0.4797 |
| lightgbm | 0.2500 | 0.3319 | 0.9817 | 0.4961 |
| lightgbm | 0.3000 | 0.3540 | 0.9632 | 0.5177 |
| lightgbm | 0.3500 | 0.3800 | 0.9345 | 0.5403 |
| lightgbm | 0.4000 | 0.4132 | 0.9005 | 0.5665 |
| lightgbm | 0.4500 | 0.4527 | 0.8577 | 0.5927 |
| lightgbm | 0.5000 | 0.4981 | 0.8105 | 0.6170 |
| lightgbm | 0.5500 | 0.5485 | 0.7580 | 0.6365 |
| lightgbm | 0.6000 | 0.6149 | 0.7033 | 0.6561 |
| lightgbm | 0.6500 | 0.6928 | 0.6373 | 0.6639 |
| lightgbm | 0.7000 | 0.7872 | 0.5705 | 0.6615 |
| lightgbm | 0.7500 | 0.8884 | 0.5038 | 0.6430 |
| lightgbm | 0.8000 | 0.9743 | 0.4532 | 0.6186 |
| lightgbm | 0.8500 | 0.9996 | 0.4335 | 0.6047 |
| lightgbm | 0.9000 | 1.0000 | 0.4333 | 0.6046 |

## Business Recommendation

- Approve: PD below 0.15.
- Manual Review: PD from 0.15 to below 0.25.
- Reject: PD at or above 0.25.
