# Performance Report

## Model Comparison

| model | accuracy | balanced_accuracy | precision_default | recall_default | f1_default | roc_auc | pr_auc_default | brier_score | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | 0.8027 | 0.8056 | 0.4981 | 0.8105 | 0.6170 | 0.9087 | 0.7849 | 0.1224 | 0.3555 |
| logistic_regression | 0.8019 | 0.8066 | 0.4970 | 0.8144 | 0.6173 | 0.9081 | 0.7831 | 0.1230 | 0.3534 |
| catboost | 0.7963 | 0.8027 | 0.4883 | 0.8134 | 0.6103 | 0.9074 | 0.7825 | 0.1235 | 0.3592 |
| random_forest | 0.7952 | 0.8037 | 0.4868 | 0.8178 | 0.6103 | 0.9050 | 0.7725 | 0.1325 | 0.4162 |
| xgboost | 0.8888 | 0.7166 | 1.0000 | 0.4333 | 0.6046 | 0.9019 | 0.7716 | 0.0838 | 0.2739 |
| decision_tree | 0.7584 | 0.7886 | 0.4392 | 0.8384 | 0.5765 | 0.8918 | 0.7034 | 0.1304 | 0.3690 |

Recommended model by default-class PR AUC: `lightgbm`.

## Business Interpretation

- Accuracy is secondary because charged-off loans are the minority class.
- PR AUC, recall for Charged Off, precision for Charged Off, Brier score, and threshold economics should drive model selection.
- A model with high recall but low precision can be useful for manual review, while a stricter threshold is better for automatic rejection.

## Strengths and Weaknesses

### lightgbm

- Strength: ROC AUC 0.9087, PR AUC 0.7849, balanced accuracy 0.8056.
- Weakness: default recall 0.8105 and precision 0.4981 should be reviewed against business loss tolerance.

### logistic_regression

- Strength: ROC AUC 0.9081, PR AUC 0.7831, balanced accuracy 0.8066.
- Weakness: default recall 0.8144 and precision 0.4970 should be reviewed against business loss tolerance.

### catboost

- Strength: ROC AUC 0.9074, PR AUC 0.7825, balanced accuracy 0.8027.
- Weakness: default recall 0.8134 and precision 0.4883 should be reviewed against business loss tolerance.

### random_forest

- Strength: ROC AUC 0.9050, PR AUC 0.7725, balanced accuracy 0.8037.
- Weakness: default recall 0.8178 and precision 0.4868 should be reviewed against business loss tolerance.

### xgboost

- Strength: ROC AUC 0.9019, PR AUC 0.7716, balanced accuracy 0.7166.
- Weakness: default recall 0.4333 and precision 1.0000 should be reviewed against business loss tolerance.

### decision_tree

- Strength: ROC AUC 0.8918, PR AUC 0.7034, balanced accuracy 0.7886.
- Weakness: default recall 0.8384 and precision 0.4392 should be reviewed against business loss tolerance.
