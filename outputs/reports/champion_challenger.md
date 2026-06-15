# Champion-Challenger Framework

Champion model: `logistic_regression`

Selection considers default-class PR AUC, ROC AUC, calibration/Brier score, explainability, complexity, and deployment cost.

| index | model | role | pr_auc_default | roc_auc | brier_score | explainability | deployment_complexity | rationale |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | logistic_regression | Champion | 0.7831 | 0.9081 | 0.1230 | High | Low | Strong baseline; easiest to explain and deploy. |
| 1 | random_forest | Challenger | 0.7725 | 0.9050 | 0.1325 | Medium | Medium | Robust ensemble with moderate explainability. |
| 2 | decision_tree | Challenger | 0.7034 | 0.8918 | 0.1304 | Medium | Low | Readable nonlinear baseline but can be unstable. |

## Cross-Validation Summary

| index | model | accuracy_mean | accuracy_std | balanced_accuracy_mean | balanced_accuracy_std | roc_auc_mean | roc_auc_std | pr_auc_default_mean | pr_auc_default_std | precision_default_mean | precision_default_std | recall_default_mean | recall_default_std | f1_default_mean | f1_default_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | decision_tree | 0.7222 | 0.0357 | 0.7598 | 0.0132 | 0.8618 | 0.0102 | 0.6398 | 0.0173 | 0.3997 | 0.0361 | 0.8213 | 0.0719 | 0.5349 | 0.0176 |
| 1 | logistic_regression | 0.7900 | 0.0071 | 0.7831 | 0.0098 | 0.8915 | 0.0083 | 0.7546 | 0.0209 | 0.4744 | 0.0106 | 0.7718 | 0.0245 | 0.5874 | 0.0105 |
| 2 | random_forest | 0.7730 | 0.0099 | 0.7686 | 0.0089 | 0.8618 | 0.0086 | 0.6452 | 0.0180 | 0.4495 | 0.0143 | 0.7615 | 0.0107 | 0.5653 | 0.0132 |

## Skipped Optional Models

| index | model |
| --- | --- |
| 0 | xgboost (package not installed) |
| 1 | lightgbm (package not installed) |
| 2 | catboost (package not installed) |
