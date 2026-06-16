# Executive Summary

## Problem
Predict charged-off loan risk and support approve/manual-review/reject decisions.

## Methodology
The pipeline audits data quality, engineers risk features, trains multiple models, evaluates thresholds, calibrates probabilities, and produces registry artifacts.

## Model Comparison

| model | accuracy | balanced_accuracy | precision_default | recall_default | f1_default | roc_auc | pr_auc_default | brier_score | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.7550 | 0.7124 | 0.4590 | 0.6364 | 0.5333 | 0.8284 | 0.6565 | 0.1506 | 0.4501 |
| random_forest | 0.6200 | 0.5932 | 0.3000 | 0.5455 | 0.3871 | 0.6367 | 0.3431 | 0.2277 | 0.6470 |
| decision_tree | 0.6150 | 0.5411 | 0.2609 | 0.4091 | 0.3186 | 0.6222 | 0.2884 | 0.2460 | 0.6825 |

Recommended model: `logistic_regression`.

## Business Impact

| scenario | approved_count | approval_rate | default_rate_among_approved |
| --- | --- | --- | --- |
| Approve everyone | 200 | 1.0000 | 0.2200 |
| Reject >15% PD | 80 | 0.4000 | 0.0500 |
| Reject >25% PD | 110 | 0.5500 | 0.0727 |
| Three-way: approve band | 80 | 0.4000 | 0.0500 |
| Three-way: manual review band | 30 | 0.1500 | 0.1333 |
| Three-way: reject band | 90 | 0.4500 | 0.4000 |

## Risk Segmentation

| probability_lower | probability_upper | risk_grade | recommendation |
| --- | --- | --- | --- |
| 0.00 | 0.05 | A | Approve |
| 0.05 | 0.10 | B | Approve |
| 0.10 | 0.15 | C | Approve |
| 0.15 | 0.20 | D | Manual Review |
| 0.20 | 0.25 | E | Manual Review |
| 0.25 | 1.00 | F | Reject |

## Future Improvements

- Add expected-loss optimization with LGD/EAD assumptions.
- Validate fairness and stability by applicant and geography segments.
- Calibrate and monitor model drift before production use.
