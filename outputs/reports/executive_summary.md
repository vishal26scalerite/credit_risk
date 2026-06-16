# Executive Summary

## Problem
Predict charged-off loan risk and support approve/manual-review/reject decisions.

## Methodology
The pipeline audits data quality, engineers risk features, trains multiple models, evaluates thresholds, calibrates probabilities, and produces registry artifacts.

## Model Comparison

| model | accuracy | balanced_accuracy | precision_default | recall_default | f1_default | roc_auc | pr_auc_default | brier_score | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | 0.8027 | 0.8056 | 0.4981 | 0.8105 | 0.6170 | 0.9087 | 0.7849 | 0.1224 | 0.3555 |
| logistic_regression | 0.8019 | 0.8066 | 0.4970 | 0.8144 | 0.6173 | 0.9081 | 0.7831 | 0.1230 | 0.3534 |
| catboost | 0.7963 | 0.8027 | 0.4883 | 0.8134 | 0.6103 | 0.9074 | 0.7825 | 0.1235 | 0.3592 |
| random_forest | 0.7952 | 0.8037 | 0.4868 | 0.8178 | 0.6103 | 0.9050 | 0.7725 | 0.1325 | 0.4162 |
| xgboost | 0.8888 | 0.7166 | 1.0000 | 0.4333 | 0.6046 | 0.9019 | 0.7716 | 0.0838 | 0.2739 |
| decision_tree | 0.7584 | 0.7886 | 0.4392 | 0.8384 | 0.5765 | 0.8918 | 0.7034 | 0.1304 | 0.3690 |

Recommended model: `lightgbm`.

## Business Impact

| scenario | approved_count | approval_rate | default_rate_among_approved |
| --- | --- | --- | --- |
| Approve everyone | 79206 | 1.0000 | 0.1961 |
| Reject >15% PD | 28721 | 0.3626 | 0.0012 |
| Reject >25% PD | 33255 | 0.4199 | 0.0085 |
| Three-way: approve band | 28721 | 0.3626 | 0.0012 |
| Three-way: manual review band | 4534 | 0.0572 | 0.0551 |
| Three-way: reject band | 45951 | 0.5801 | 0.3319 |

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
