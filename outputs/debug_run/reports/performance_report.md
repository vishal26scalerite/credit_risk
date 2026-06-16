# Performance Report

## Model Comparison

| model | accuracy | balanced_accuracy | precision_default | recall_default | f1_default | roc_auc | pr_auc_default | brier_score | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.7550 | 0.7124 | 0.4590 | 0.6364 | 0.5333 | 0.8284 | 0.6565 | 0.1506 | 0.4501 |

Recommended model by default-class PR AUC: `logistic_regression`.

## Business Interpretation

- Accuracy is secondary because charged-off loans are the minority class.
- PR AUC, recall for Charged Off, precision for Charged Off, Brier score, and threshold economics should drive model selection.
- A model with high recall but low precision can be useful for manual review, while a stricter threshold is better for automatic rejection.

## Strengths and Weaknesses

### logistic_regression

- Strength: ROC AUC 0.8284, PR AUC 0.6565, balanced accuracy 0.7124.
- Weakness: default recall 0.6364 and precision 0.4590 should be reviewed against business loss tolerance.

## Skipped Models

| model |
| --- |
| xgboost (skipped by user) |
| lightgbm (skipped by user) |
| catboost (skipped by user) |
