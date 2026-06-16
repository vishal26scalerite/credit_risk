# LoanTap Credit Risk ML Report

Generated: 2026-06-17 02:48:24
Input file: `logistic_regression.csv`

## Executive observations

- The raw dataset has 396,030 rows and 27 columns.
- Target mix is imbalanced: 77,673 Charged Off (19.61%) vs 318,357 Fully Paid (80.39%). Accuracy alone is therefore not a reliable model-quality measure.
- The main missing fields are listed below. The pipeline imputes numeric fields with training medians and categorical fields with training modes.
- `loan_amnt` and `installment` are usually highly correlated. Logistic regression can become unstable when both are kept; tree models are less sensitive.
- `emp_title`, `title`, and raw `address` are dropped as raw fields because they are noisy/high-cardinality. The script keeps structured address signals as `address_state` and `zip3`.
- Credit history is calculated at loan issue date, not from today's date. This keeps the feature reproducible and avoids time drift.
- Grade, sub-grade, interest rate, and installment may be policy or post-underwriting features. Use `--drop-policy-features` if the model must score applications before those values are assigned.

## Raw data profile

### Missing values

| missing_count | missing_percent |
| --- | --- |
| 37795 | 9.543 |
| 22927 | 5.789 |
| 18301 | 4.621 |
| 1756 | 0.443 |
| 535 | 0.135 |
| 276 | 0.070 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |

### High numeric correlations

| feature_1 | feature_2 | correlation |
| --- | --- | --- |
| loan_amnt | installment | 0.9539 |

### High-cardinality object columns

| unique_values |
| --- |
| 393700 |
| 173106 |
| 48817 |
| 684 |
| 115 |
| 35 |
| 14 |
| 12 |
| 7 |
| 6 |
| 3 |
| 3 |
| 2 |
| 2 |
| 2 |

## Cleaning and transformation

- Rows after duplicate removal and target filtering: 396,030.
- Numeric features used: 29.
- Categorical features used: 9.
- Train/test split is stratified by the target.
- Logistic regression preprocessing: median imputation, train-only quantile clipping, scaling, and one-hot encoding.
- Tree preprocessing: median/mode imputation and one-hot encoding, without scaling.

### Engineered feature missingness

| missing_count | missing_percent |
| --- | --- |
| 37795 | 9.543 |
| 18301 | 4.621 |
| 535 | 0.135 |
| 276 | 0.070 |
| 277 | 0.070 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |
| 0 | 0.000 |

## Model results

| model | accuracy | balanced_accuracy | precision_default | recall_default | f1_default | roc_auc | pr_auc_default | brier_score | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | 0.8027 | 0.8056 | 0.4981 | 0.8105 | 0.6170 | 0.9087 | 0.7849 | 0.1224 | 0.3555 |
| logistic_regression | 0.8019 | 0.8066 | 0.4970 | 0.8144 | 0.6173 | 0.9081 | 0.7831 | 0.1230 | 0.3534 |
| catboost | 0.7963 | 0.8027 | 0.4883 | 0.8134 | 0.6103 | 0.9074 | 0.7825 | 0.1235 | 0.3592 |
| random_forest | 0.7952 | 0.8037 | 0.4868 | 0.8178 | 0.6103 | 0.9050 | 0.7725 | 0.1325 | 0.4162 |
| xgboost | 0.8888 | 0.7166 | 1.0000 | 0.4333 | 0.6046 | 0.9019 | 0.7716 | 0.0838 | 0.2739 |
| decision_tree | 0.7584 | 0.7886 | 0.4392 | 0.8384 | 0.5765 | 0.8918 | 0.7034 | 0.1304 | 0.3690 |

Best model by default-class PR AUC: `lightgbm`. For credit risk, compare precision and recall for Charged Off loans before choosing a production threshold.

## Confusion matrices at threshold 0.50

### logistic_regression

| Pred Fully Paid | Pred Charged Off |
| --- | --- |
| 50864 | 12807 |
| 2883 | 12652 |

### decision_tree

| Pred Fully Paid | Pred Charged Off |
| --- | --- |
| 47041 | 16630 |
| 2510 | 13025 |

### random_forest

| Pred Fully Paid | Pred Charged Off |
| --- | --- |
| 50280 | 13391 |
| 2831 | 12704 |

### xgboost

| Pred Fully Paid | Pred Charged Off |
| --- | --- |
| 63671 | 0 |
| 8804 | 6731 |

### lightgbm

| Pred Fully Paid | Pred Charged Off |
| --- | --- |
| 50984 | 12687 |
| 2944 | 12591 |

### catboost

| Pred Fully Paid | Pred Charged Off |
| --- | --- |
| 50432 | 13239 |
| 2899 | 12636 |

## Threshold review for best model

| model | threshold | precision_default | recall_default | f1_default |
| --- | --- | --- | --- | --- |
| lightgbm | 0.0500 | 0.2986 | 1.0000 | 0.4598 |
| lightgbm | 0.1000 | 0.3001 | 0.9998 | 0.4616 |
| lightgbm | 0.1500 | 0.3070 | 0.9978 | 0.4696 |
| lightgbm | 0.2000 | 0.3162 | 0.9931 | 0.4797 |
| lightgbm | 0.2500 | 0.3319 | 0.9817 | 0.4961 |
| lightgbm | 0.3000 | 0.3540 | 0.9632 | 0.5177 |
| lightgbm | 0.3500 | 0.3800 | 0.9345 | 0.5403 |
| lightgbm | 0.4000 | 0.4132 | 0.9005 | 0.5665 |
| lightgbm | 0.4500 | 0.4527 | 0.8577 | 0.5927 |
| lightgbm | 0.5000 | 0.4981 | 0.8105 | 0.6170 |
| lightgbm | 0.5500 | 0.5485 | 0.7580 | 0.6365 |
| lightgbm | 0.6000 | 0.6149 | 0.7033 | 0.6561 |
| lightgbm | 0.6500 | 0.6928 | 0.6373 | 0.6639 |
| lightgbm | 0.7000 | 0.7872 | 0.5705 | 0.6615 |
| lightgbm | 0.7500 | 0.8884 | 0.5038 | 0.6430 |
| lightgbm | 0.8000 | 0.9743 | 0.4532 | 0.6186 |
| lightgbm | 0.8500 | 0.9996 | 0.4335 | 0.6047 |
| lightgbm | 0.9000 | 1.0000 | 0.4333 | 0.6046 |

## Top model drivers

### logistic_regression

| feature | importance |
| --- | --- |
| cat__zip3_116 | 8.13841 |
| cat__zip3_937 | 8.07038 |
| cat__zip3_008 | 8.06201 |
| cat__zip3_295 | 8.05023 |
| cat__zip3_051 | 8.04331 |
| cat__zip3_866 | 7.99043 |
| cat__grade_A | 1.94556 |
| cat__sub_grade_A1 | 1.12811 |
| cat__grade_G | 1.02336 |
| cat__grade_F | 1.01528 |
| cat__grade_B | 0.98221 |
| cat__grade_E | 0.83299 |
| cat__sub_grade_infrequent_sklearn | 0.79825 |
| num__int_rate | 0.55967 |
| cat__sub_grade_F3 | 0.53446 |

### decision_tree

| feature | importance |
| --- | --- |
| cat__zip3_866 | 0.21713 |
| cat__zip3_937 | 0.18555 |
| cat__zip3_116 | 0.16166 |
| cat__zip3_295 | 0.11694 |
| cat__zip3_051 | 0.10963 |
| num__int_rate | 0.09811 |
| cat__zip3_008 | 0.08498 |
| num__term_months | 0.01303 |
| cat__grade_A | 0.01298 |
| cat__address_state_MT | 0.00000 |
| num__total_acc | 0.00000 |
| num__mort_acc | 0.00000 |
| num__pub_rec_bankruptcies | 0.00000 |
| num__credit_history_months | 0.00000 |
| num__credit_history_years | 0.00000 |

### random_forest

| feature | importance |
| --- | --- |
| cat__zip3_008 | 0.12224 |
| cat__zip3_295 | 0.12136 |
| cat__zip3_051 | 0.11698 |
| cat__zip3_866 | 0.11205 |
| cat__zip3_116 | 0.10997 |
| cat__zip3_937 | 0.10233 |
| num__int_rate | 0.06752 |
| cat__grade_A | 0.02731 |
| num__term_months | 0.02374 |
| cat__grade_B | 0.01963 |
| num__loan_to_income | 0.01895 |
| num__dti | 0.01395 |
| num__installment_to_monthly_income | 0.01343 |
| cat__grade_E | 0.01027 |
| num__credit_stress_index | 0.00956 |

### xgboost

| feature | importance |
| --- | --- |
| cat__zip3_937 | 0.19002 |
| cat__zip3_116 | 0.18978 |
| cat__zip3_866 | 0.17044 |
| cat__zip3_051 | 0.08509 |
| cat__zip3_295 | 0.07811 |
| cat__zip3_008 | 0.07631 |
| num__term_months | 0.05285 |
| num__int_rate | 0.04880 |
| num__loan_to_income | 0.03018 |
| num__dti | 0.02743 |
| cat__grade_A | 0.02678 |
| cat__home_ownership_MORTGAGE | 0.01712 |
| cat__home_ownership_RENT | 0.00709 |
| num__pub_rec_bankruptcies | 0.00000 |
| num__credit_history_years | 0.00000 |

### lightgbm

| feature | importance |
| --- | --- |
| num__int_rate | 239 |
| num__dti | 183 |
| num__annual_inc | 126 |
| num__credit_stress_index | 124 |
| num__loan_to_income | 108 |
| cat__zip3_295 | 89 |
| cat__zip3_051 | 89 |
| cat__zip3_008 | 89 |
| num__open_acc | 84 |
| cat__zip3_116 | 80 |
| cat__zip3_937 | 80 |
| cat__zip3_866 | 80 |
| num__mort_acc | 80 |
| num__emp_length_missing | 75 |
| num__term_months | 69 |

### catboost

| feature | importance |
| --- | --- |
| cat__zip3_295 | 16.80076 |
| cat__zip3_051 | 16.50072 |
| cat__zip3_116 | 16.24491 |
| cat__zip3_008 | 16.04683 |
| cat__zip3_866 | 15.85986 |
| cat__zip3_937 | 15.40329 |
| num__int_rate | 1.13625 |
| num__term_months | 0.28410 |
| num__dti | 0.24664 |
| num__loan_to_income | 0.13640 |
| cat__grade_C | 0.12663 |
| cat__grade_A | 0.12159 |
| num__emp_length_missing | 0.11561 |
| cat__grade_B | 0.10110 |
| num__annual_inc | 0.09960 |

## Recommended improvements

- Select the operating threshold using business cost: false approvals of bad loans usually cost more than false declines.
- Validate with a time-based split by `issue_d` before production; random splits can overstate generalization.
- Calibrate probabilities with `CalibratedClassifierCV` if the score will be interpreted as probability of default.
- Compare a policy-feature-free model with the default model to understand whether grade/rate information is leaking underwriting decisions.
- Consider text/NLP features from `title` or normalized job groups from `emp_title` only after establishing a strong baseline.
- Add fairness and stability checks across geography, term, home ownership, and income bands before deployment.
