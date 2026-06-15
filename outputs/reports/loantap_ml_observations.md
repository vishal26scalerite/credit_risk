# LoanTap Credit Risk ML Report

Generated: 2026-06-12 17:59:45
Input file: `C:\Users\ASUS\Downloads\logistic_regression.csv`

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

| index | missing_count | missing_percent |
| --- | --- | --- |
| mort_acc | 37795 | 9.543 |
| emp_title | 22927 | 5.789 |
| emp_length | 18301 | 4.621 |
| title | 1756 | 0.443 |
| pub_rec_bankruptcies | 535 | 0.135 |
| revol_util | 276 | 0.070 |
| installment | 0 | 0.000 |
| int_rate | 0 | 0.000 |
| term | 0 | 0.000 |
| grade | 0 | 0.000 |
| loan_amnt | 0 | 0.000 |
| verification_status | 0 | 0.000 |
| annual_inc | 0 | 0.000 |
| home_ownership | 0 | 0.000 |
| sub_grade | 0 | 0.000 |

### High numeric correlations

| index | feature_1 | feature_2 | correlation |
| --- | --- | --- | --- |
| 2 | loan_amnt | installment | 0.9539 |

### High-cardinality object columns

| index | unique_values |
| --- | --- |
| address | 393700 |
| emp_title | 173106 |
| title | 48817 |
| earliest_cr_line | 684 |
| issue_d | 115 |
| sub_grade | 35 |
| purpose | 14 |
| emp_length | 12 |
| grade | 7 |
| home_ownership | 6 |
| verification_status | 3 |
| application_type | 3 |
| term | 2 |
| loan_status | 2 |
| initial_list_status | 2 |

## Cleaning and transformation

- Rows after duplicate removal and target filtering: 396,030.
- Numeric features used: 29.
- Categorical features used: 9.
- Train/test split is stratified by the target.
- Logistic regression preprocessing: median imputation, train-only quantile clipping, scaling, and one-hot encoding.
- Tree preprocessing: median/mode imputation and one-hot encoding, without scaling.

### Engineered feature missingness

| index | missing_count | missing_percent |
| --- | --- | --- |
| mort_acc | 37795 | 9.543 |
| emp_length_years | 18301 | 4.621 |
| pub_rec_bankruptcies | 535 | 0.135 |
| revol_util | 276 | 0.070 |
| credit_stress_index | 277 | 0.070 |
| term_months | 0 | 0.000 |
| loan_amnt | 0 | 0.000 |
| open_acc | 0 | 0.000 |
| dti | 0 | 0.000 |
| annual_inc | 0 | 0.000 |
| installment | 0 | 0.000 |
| int_rate | 0 | 0.000 |
| revol_bal | 0 | 0.000 |
| total_acc | 0 | 0.000 |
| pub_rec | 0 | 0.000 |

## Model results

| index | model | accuracy | balanced_accuracy | roc_auc | pr_auc_default | precision_default | recall_default | f1_default | log_loss | brier_score | mcc | cohen_kappa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | logistic_regression | 0.8019 | 0.8066 | 0.9081 | 0.7831 | 0.4970 | 0.8144 | 0.6173 | 0.3534 | 0.1230 | 0.5214 | 0.4940 |
| 2 | random_forest | 0.7952 | 0.8037 | 0.9050 | 0.7725 | 0.4868 | 0.8178 | 0.6103 | 0.4162 | 0.1325 | 0.5132 | 0.4833 |
| 1 | decision_tree | 0.7584 | 0.7886 | 0.8918 | 0.7034 | 0.4392 | 0.8384 | 0.5765 | 0.3690 | 0.1304 | 0.4736 | 0.4296 |

Best model by default-class PR AUC: `logistic_regression`. For credit risk, compare precision and recall for Charged Off loans before choosing a production threshold.

## Confusion matrices at threshold 0.50

### logistic_regression

| index | Pred Fully Paid | Pred Charged Off |
| --- | --- | --- |
| Actual Fully Paid | 50864 | 12807 |
| Actual Charged Off | 2883 | 12652 |

### decision_tree

| index | Pred Fully Paid | Pred Charged Off |
| --- | --- | --- |
| Actual Fully Paid | 47041 | 16630 |
| Actual Charged Off | 2510 | 13025 |

### random_forest

| index | Pred Fully Paid | Pred Charged Off |
| --- | --- | --- |
| Actual Fully Paid | 50280 | 13391 |
| Actual Charged Off | 2831 | 12704 |

## Threshold review for best model

| index | threshold | tn | fp | fn | tp | precision_default | recall_default | f1_default | approval_rate | rejection_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0500 | 27189 | 36482 | 0 | 15535 | 0.2987 | 1.0000 | 0.4599 | 0.3433 | 0.6567 |
| 1 | 0.1000 | 27873 | 35798 | 12 | 15523 | 0.3025 | 0.9992 | 0.4644 | 0.3521 | 0.6479 |
| 2 | 0.1500 | 29172 | 34499 | 57 | 15478 | 0.3097 | 0.9963 | 0.4725 | 0.3690 | 0.6310 |
| 3 | 0.2000 | 31170 | 32501 | 173 | 15362 | 0.3210 | 0.9889 | 0.4846 | 0.3957 | 0.6043 |
| 4 | 0.2500 | 33889 | 29782 | 372 | 15163 | 0.3374 | 0.9761 | 0.5014 | 0.4326 | 0.5674 |
| 5 | 0.3000 | 37138 | 26533 | 673 | 14862 | 0.3590 | 0.9567 | 0.5221 | 0.4774 | 0.5226 |
| 6 | 0.3500 | 40608 | 23063 | 1105 | 14430 | 0.3849 | 0.9289 | 0.5442 | 0.5266 | 0.4734 |
| 7 | 0.4000 | 44123 | 19548 | 1605 | 13930 | 0.4161 | 0.8967 | 0.5684 | 0.5773 | 0.4227 |
| 8 | 0.4500 | 47567 | 16104 | 2215 | 13320 | 0.4527 | 0.8574 | 0.5925 | 0.6285 | 0.3715 |
| 9 | 0.5000 | 50864 | 12807 | 2883 | 12652 | 0.4970 | 0.8144 | 0.6173 | 0.6786 | 0.3214 |
| 10 | 0.5500 | 53923 | 9748 | 3736 | 11799 | 0.5476 | 0.7595 | 0.6364 | 0.7280 | 0.2720 |
| 11 | 0.6000 | 56637 | 7034 | 4642 | 10893 | 0.6076 | 0.7012 | 0.6511 | 0.7737 | 0.2263 |
| 12 | 0.6500 | 58885 | 4786 | 5513 | 10022 | 0.6768 | 0.6451 | 0.6606 | 0.8130 | 0.1870 |
| 13 | 0.7000 | 60748 | 2923 | 6426 | 9109 | 0.7571 | 0.5864 | 0.6609 | 0.8481 | 0.1519 |
| 14 | 0.7500 | 62142 | 1529 | 7295 | 8240 | 0.8435 | 0.5304 | 0.6513 | 0.8767 | 0.1233 |
| 15 | 0.8000 | 63072 | 599 | 8074 | 7461 | 0.9257 | 0.4803 | 0.6324 | 0.8982 | 0.1018 |
| 16 | 0.8500 | 63542 | 129 | 8608 | 6927 | 0.9817 | 0.4459 | 0.6133 | 0.9109 | 0.0891 |
| 17 | 0.9000 | 63667 | 4 | 8790 | 6745 | 0.9994 | 0.4342 | 0.6054 | 0.9148 | 0.0852 |

## Top model drivers

### logistic_regression

| index | model | feature | coefficient | importance |
| --- | --- | --- | --- | --- |
| 144 | logistic_regression | cat__zip3_116 | 8.13841 | 8.13841 |
| 151 | logistic_regression | cat__zip3_937 | 8.07038 | 8.07038 |
| 142 | logistic_regression | cat__zip3_008 | -8.06201 | 8.06201 |
| 146 | logistic_regression | cat__zip3_295 | -8.05023 | 8.05023 |
| 143 | logistic_regression | cat__zip3_051 | -8.04331 | 8.04331 |
| 150 | logistic_regression | cat__zip3_866 | 7.99043 | 7.99043 |
| 29 | logistic_regression | cat__grade_A | -1.94556 | 1.94556 |
| 36 | logistic_regression | cat__sub_grade_A1 | -1.12811 | 1.12811 |
| 35 | logistic_regression | cat__grade_G | 1.02336 | 1.02336 |
| 34 | logistic_regression | cat__grade_F | 1.01528 | 1.01528 |
| 30 | logistic_regression | cat__grade_B | -0.98221 | 0.98221 |
| 33 | logistic_regression | cat__grade_E | 0.83299 | 0.83299 |
| 64 | logistic_regression | cat__sub_grade_infrequent_sklearn | 0.79825 | 0.79825 |
| 2 | logistic_regression | num__int_rate | -0.55967 | 0.55967 |
| 63 | logistic_regression | cat__sub_grade_F3 | 0.53446 | 0.53446 |

### decision_tree

| index | model | feature | importance |
| --- | --- | --- | --- |
| 150 | decision_tree | cat__zip3_866 | 0.21713 |
| 151 | decision_tree | cat__zip3_937 | 0.18555 |
| 144 | decision_tree | cat__zip3_116 | 0.16166 |
| 146 | decision_tree | cat__zip3_295 | 0.11694 |
| 143 | decision_tree | cat__zip3_051 | 0.10963 |
| 2 | decision_tree | num__int_rate | 0.09811 |
| 142 | decision_tree | cat__zip3_008 | 0.08498 |
| 1 | decision_tree | num__term_months | 0.01303 |
| 29 | decision_tree | cat__grade_A | 0.01298 |
| 117 | decision_tree | cat__address_state_MT | 0.00000 |
| 10 | decision_tree | num__total_acc | 0.00000 |
| 11 | decision_tree | num__mort_acc | 0.00000 |
| 12 | decision_tree | num__pub_rec_bankruptcies | 0.00000 |
| 13 | decision_tree | num__credit_history_months | 0.00000 |
| 14 | decision_tree | num__credit_history_years | 0.00000 |

### random_forest

| index | model | feature | importance |
| --- | --- | --- | --- |
| 142 | random_forest | cat__zip3_008 | 0.12224 |
| 146 | random_forest | cat__zip3_295 | 0.12136 |
| 143 | random_forest | cat__zip3_051 | 0.11698 |
| 150 | random_forest | cat__zip3_866 | 0.11205 |
| 144 | random_forest | cat__zip3_116 | 0.10997 |
| 151 | random_forest | cat__zip3_937 | 0.10233 |
| 2 | random_forest | num__int_rate | 0.06752 |
| 29 | random_forest | cat__grade_A | 0.02731 |
| 1 | random_forest | num__term_months | 0.02374 |
| 30 | random_forest | cat__grade_B | 0.01963 |
| 16 | random_forest | num__loan_to_income | 0.01895 |
| 5 | random_forest | num__dti | 0.01395 |
| 17 | random_forest | num__installment_to_monthly_income | 0.01343 |
| 33 | random_forest | cat__grade_E | 0.01027 |
| 19 | random_forest | num__credit_stress_index | 0.00956 |

## Recommended improvements

- Select the operating threshold using business cost: false approvals of bad loans usually cost more than false declines.
- Validate with a time-based split by `issue_d` before production; random splits can overstate generalization.
- Calibrate probabilities with `CalibratedClassifierCV` if the score will be interpreted as probability of default.
- Compare a policy-feature-free model with the default model to understand whether grade/rate information is leaking underwriting decisions.
- Consider text/NLP features from `title` or normalized job groups from `emp_title` only after establishing a strong baseline.
- Add fairness and stability checks across geography, term, home ownership, and income bands before deployment.
