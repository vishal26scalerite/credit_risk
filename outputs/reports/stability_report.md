# Stability Report

Training uses older loans and testing uses newer loans. Large drops versus random split indicate temporal drift risk.

| split | roc_auc | pr_auc_default | balanced_accuracy | recall_default | brier_score |
| --- | --- | --- | --- | --- | --- |
| random | 0.9087 | 0.7849 | 0.8056 | 0.8105 | 0.1224 |
| time | 0.9079 | 0.7803 | 0.8064 | 0.8506 | 0.1322 |
