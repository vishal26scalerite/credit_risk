# Champion-Challenger Framework

Champion model: `lightgbm`

Selection considers default-class PR AUC, ROC AUC, calibration/Brier score, explainability, complexity, and deployment cost.

| model | role | pr_auc_default | roc_auc | brier_score | explainability | deployment_complexity | rationale |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | Champion | 0.7849 | 0.9087 | 0.1224 | Medium | Medium | Fast gradient boosting challenger. |
| logistic_regression | Challenger | 0.7831 | 0.9081 | 0.1230 | High | Low | Strong baseline; easiest to explain and deploy. |
| catboost | Challenger | 0.7825 | 0.9074 | 0.1235 | Medium | Medium | Strong categorical handling; useful challenger for mixed feature sets. |
| random_forest | Challenger | 0.7725 | 0.9050 | 0.1325 | Medium | Medium | Robust ensemble with moderate explainability. |
| xgboost | Challenger | 0.7716 | 0.9019 | 0.0838 | Medium | Medium-High | Often strong performance; requires careful monitoring. |
| decision_tree | Challenger | 0.7034 | 0.8918 | 0.1304 | Medium | Low | Readable nonlinear baseline but can be unstable. |

## Cross-Validation Summary

| model | roc_auc_mean | roc_auc_std | pr_auc_default_mean | pr_auc_default_std |
| --- | --- | --- | --- | --- |
| logistic_regression | 0.8915 | 0.0083 | 0.7546 | 0.0209 |
| decision_tree | 0.8618 | 0.0102 | 0.6398 | 0.0173 |
| random_forest | 0.8618 | 0.0086 | 0.6452 | 0.0180 |
| xgboost | 0.8914 | 0.0063 | 0.7502 | 0.0170 |
| lightgbm | 0.8916 | 0.0073 | 0.7507 | 0.0179 |
| catboost | 0.8944 | 0.0073 | 0.7554 | 0.0163 |
