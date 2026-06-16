# Stability Report

Training uses older loans and testing uses newer loans. Large drops versus random split indicate temporal drift risk.

| split | roc_auc | pr_auc_default | balanced_accuracy | recall_default | brier_score |
| --- | --- | --- | --- | --- | --- |
| random | 0.8284 | 0.6565 | 0.7124 | 0.6364 | 0.1506 |
| time | 0.9153 | 0.8374 | 0.8423 | 0.8462 | 0.1197 |
