# Champion-Challenger Framework

Champion model: `logistic_regression`

Selection considers default-class PR AUC, ROC AUC, calibration/Brier score, explainability, complexity, and deployment cost.

| model | role | pr_auc_default | roc_auc | brier_score | explainability | deployment_complexity | rationale |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | Champion | 0.6565 | 0.8284 | 0.1506 | High | Low | Strong baseline; easiest to explain and deploy. |

## Skipped Optional Models

| model |
| --- |
| xgboost (skipped by user) |
| lightgbm (skipped by user) |
| catboost (skipped by user) |
