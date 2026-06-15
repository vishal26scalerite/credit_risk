# Performance Report

## Model Comparison

| index | model | accuracy | balanced_accuracy | roc_auc | pr_auc_default | precision_default | recall_default | f1_default | log_loss | brier_score | mcc | cohen_kappa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | logistic_regression | 0.8019 | 0.8066 | 0.9081 | 0.7831 | 0.4970 | 0.8144 | 0.6173 | 0.3534 | 0.1230 | 0.5214 | 0.4940 |
| 2 | random_forest | 0.7952 | 0.8037 | 0.9050 | 0.7725 | 0.4868 | 0.8178 | 0.6103 | 0.4162 | 0.1325 | 0.5132 | 0.4833 |
| 1 | decision_tree | 0.7584 | 0.7886 | 0.8918 | 0.7034 | 0.4392 | 0.8384 | 0.5765 | 0.3690 | 0.1304 | 0.4736 | 0.4296 |

Recommended model by default-class PR AUC: `logistic_regression`.

## Business Interpretation

- Accuracy is secondary because charged-off loans are the minority class.
- PR AUC, recall for Charged Off, precision for Charged Off, Brier score, and threshold economics should drive model selection.
- A model with high recall but low precision can be useful for manual review, while a stricter threshold is better for automatic rejection.

## Strengths and Weaknesses

### logistic_regression

- Strength: ROC AUC 0.9081, PR AUC 0.7831, balanced accuracy 0.8066.
- Weakness: default recall 0.8144 and precision 0.4970 should be reviewed against business loss tolerance.

### random_forest

- Strength: ROC AUC 0.9050, PR AUC 0.7725, balanced accuracy 0.8037.
- Weakness: default recall 0.8178 and precision 0.4868 should be reviewed against business loss tolerance.

### decision_tree

- Strength: ROC AUC 0.8918, PR AUC 0.7034, balanced accuracy 0.7886.
- Weakness: default recall 0.8384 and precision 0.4392 should be reviewed against business loss tolerance.

## Skipped Models

| index | model |
| --- | --- |
| 0 | xgboost (package not installed) |
| 1 | lightgbm (package not installed) |
| 2 | catboost (package not installed) |
