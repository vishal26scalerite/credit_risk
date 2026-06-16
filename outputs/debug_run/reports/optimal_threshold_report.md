# Optimal Threshold Report

Model reviewed: `logistic_regression`
Best F1 threshold in this grid: `0.40`

## Threshold Grid

| model | threshold | precision_default | recall_default | f1_default |
| --- | --- | --- | --- | --- |
| logistic_regression | 0.0500 | 0.2867 | 0.9773 | 0.4433 |
| logistic_regression | 0.1000 | 0.3111 | 0.9545 | 0.4693 |
| logistic_regression | 0.1500 | 0.3333 | 0.9091 | 0.4878 |
| logistic_regression | 0.2000 | 0.3689 | 0.8636 | 0.5170 |
| logistic_regression | 0.2500 | 0.4000 | 0.8182 | 0.5373 |
| logistic_regression | 0.3000 | 0.4268 | 0.7955 | 0.5556 |
| logistic_regression | 0.3500 | 0.4342 | 0.7500 | 0.5500 |
| logistic_regression | 0.4000 | 0.4521 | 0.7500 | 0.5641 |
| logistic_regression | 0.4500 | 0.4545 | 0.6818 | 0.5455 |
| logistic_regression | 0.5000 | 0.4590 | 0.6364 | 0.5333 |
| logistic_regression | 0.5500 | 0.5000 | 0.6136 | 0.5510 |
| logistic_regression | 0.6000 | 0.5435 | 0.5682 | 0.5556 |
| logistic_regression | 0.6500 | 0.5897 | 0.5227 | 0.5542 |
| logistic_regression | 0.7000 | 0.6061 | 0.4545 | 0.5195 |
| logistic_regression | 0.7500 | 0.6207 | 0.4091 | 0.4932 |
| logistic_regression | 0.8000 | 0.7500 | 0.4091 | 0.5294 |
| logistic_regression | 0.8500 | 0.7500 | 0.3409 | 0.4688 |
| logistic_regression | 0.9000 | 0.9286 | 0.2955 | 0.4483 |

## Business Recommendation

- Approve: PD below 0.15.
- Manual Review: PD from 0.15 to below 0.25.
- Reject: PD at or above 0.25.
