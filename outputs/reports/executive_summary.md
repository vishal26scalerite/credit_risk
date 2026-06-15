# Executive Summary

## Problem
Predict charged-off loan risk and support approve/manual-review/reject decisions.

## Methodology
The pipeline audits data quality, engineers risk features, trains multiple models, evaluates thresholds, calibrates probabilities, and produces registry artifacts.

## Model Comparison

| index | model | accuracy | balanced_accuracy | roc_auc | pr_auc_default | precision_default | recall_default | f1_default | log_loss | brier_score | mcc | cohen_kappa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | logistic_regression | 0.8019 | 0.8066 | 0.9081 | 0.7831 | 0.4970 | 0.8144 | 0.6173 | 0.3534 | 0.1230 | 0.5214 | 0.4940 |
| 2 | random_forest | 0.7952 | 0.8037 | 0.9050 | 0.7725 | 0.4868 | 0.8178 | 0.6103 | 0.4162 | 0.1325 | 0.5132 | 0.4833 |
| 1 | decision_tree | 0.7584 | 0.7886 | 0.8918 | 0.7034 | 0.4392 | 0.8384 | 0.5765 | 0.3690 | 0.1304 | 0.4736 | 0.4296 |

Recommended model: `logistic_regression`.

## Business Impact

| index | scenario | approved_count | approval_rate | default_rate_among_approved |
| --- | --- | --- | --- | --- |
| 0 | Approve everyone | 79206 | 1.0000 | 0.1961 |
| 1 | Reject >15% PD | 29229 | 0.3690 | 0.0020 |
| 2 | Reject >25% PD | 34261 | 0.4326 | 0.0109 |
| 3 | Three-way: approve band | 29229 | 0.3690 | 0.0020 |
| 4 | Three-way: manual review band | 5032 | 0.0635 | 0.0626 |
| 5 | Three-way: reject band | 44945 | 0.5674 | 0.3374 |

## Risk Segmentation

| index | probability_lower | probability_upper | risk_grade | recommendation |
| --- | --- | --- | --- | --- |
| 0 | 0.00 | 0.05 | A | Approve |
| 1 | 0.05 | 0.10 | B | Approve |
| 2 | 0.10 | 0.15 | C | Approve |
| 3 | 0.15 | 0.20 | D | Manual Review |
| 4 | 0.20 | 0.25 | E | Manual Review |
| 5 | 0.25 | 1.00 | F | Reject |

## Future Improvements

- Add expected-loss optimization with LGD/EAD assumptions.
- Validate fairness and stability by applicant and geography segments.
- Calibrate and monitor model drift before production use.
