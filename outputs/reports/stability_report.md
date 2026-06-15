# Stability Report

Training uses older loans and testing uses newer loans. Large drops versus random split indicate temporal drift risk.

| index | split | roc_auc | pr_auc_default | balanced_accuracy | recall_default | brier_score |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | random | 0.9081 | 0.7831 | 0.8066 | 0.8144 | 0.1230 |
| 1 | time | 0.9087 | 0.7832 | 0.8022 | 0.8831 | 0.1425 |
