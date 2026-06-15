# LoanTap Credit Risk ML Report

Generated: 2026-06-12 17:04:48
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
- Numeric features used: 25.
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
| int_rate | 0 | 0.000 |
| loan_amnt | 0 | 0.000 |
| term_months | 0 | 0.000 |
| open_acc | 0 | 0.000 |
| installment | 0 | 0.000 |
| dti | 0 | 0.000 |
| annual_inc | 0 | 0.000 |
| total_acc | 0 | 0.000 |
| revol_bal | 0 | 0.000 |
| pub_rec | 0 | 0.000 |
| credit_history_months_at_issue | 0 | 0.000 |

## Model results

| index | model | accuracy | balanced_accuracy | roc_auc | pr_auc_default | precision_default | recall_default | f1_default |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | logistic_regression | 0.8017 | 0.8064 | 0.9081 | 0.7831 | 0.4966 | 0.8140 | 0.6169 |
| 2 | random_forest | 0.7956 | 0.8040 | 0.9052 | 0.7740 | 0.4874 | 0.8178 | 0.6108 |
| 1 | decision_tree | 0.7584 | 0.7886 | 0.8918 | 0.7034 | 0.4392 | 0.8384 | 0.5765 |

Best model by default-class PR AUC: `logistic_regression`. For credit risk, compare precision and recall for Charged Off loans before choosing a production threshold.

## Confusion matrices at threshold 0.50

### logistic_regression

| index | Pred Fully Paid | Pred Charged Off |
| --- | --- | --- |
| Actual Fully Paid | 50853 | 12818 |
| Actual Charged Off | 2889 | 12646 |

### decision_tree

| index | Pred Fully Paid | Pred Charged Off |
| --- | --- | --- |
| Actual Fully Paid | 47041 | 16630 |
| Actual Charged Off | 2510 | 13025 |

### random_forest

| index | Pred Fully Paid | Pred Charged Off |
| --- | --- | --- |
| Actual Fully Paid | 50309 | 13362 |
| Actual Charged Off | 2830 | 12705 |

## Threshold review for best model

| index | threshold | precision_default | recall_default | f1_default | approval_rate_predicted_non_default | review_rate_predicted_default |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.1000 | 0.3024 | 0.9994 | 0.4643 | 0.3518 | 0.6482 |
| 1 | 0.2000 | 0.3210 | 0.9891 | 0.4847 | 0.3956 | 0.6044 |
| 2 | 0.3000 | 0.3588 | 0.9567 | 0.5219 | 0.4770 | 0.5230 |
| 3 | 0.4000 | 0.4164 | 0.8963 | 0.5686 | 0.5778 | 0.4222 |
| 4 | 0.5000 | 0.4966 | 0.8140 | 0.6169 | 0.6785 | 0.3215 |
| 5 | 0.6000 | 0.6087 | 0.7022 | 0.6521 | 0.7737 | 0.2263 |
| 6 | 0.7000 | 0.7574 | 0.5859 | 0.6607 | 0.8483 | 0.1517 |
| 7 | 0.8000 | 0.9263 | 0.4790 | 0.6314 | 0.8986 | 0.1014 |
| 8 | 0.9000 | 0.9993 | 0.4342 | 0.6053 | 0.9148 | 0.0852 |

## Top model drivers

### logistic_regression

| index | model | feature | coefficient | importance |
| --- | --- | --- | --- | --- |
| 140 | logistic_regression | cat__zip3_116 | 8.45906 | 8.45906 |
| 138 | logistic_regression | cat__zip3_008 | -8.41640 | 8.41640 |
| 142 | logistic_regression | cat__zip3_295 | -8.40249 | 8.40249 |
| 139 | logistic_regression | cat__zip3_051 | -8.39200 | 8.39200 |
| 147 | logistic_regression | cat__zip3_937 | 8.37958 | 8.37958 |
| 146 | logistic_regression | cat__zip3_866 | 8.28236 | 8.28236 |
| 25 | logistic_regression | cat__grade_A | -1.91822 | 1.91822 |
| 31 | logistic_regression | cat__grade_G | 1.10273 | 1.10273 |
| 32 | logistic_regression | cat__sub_grade_A1 | -1.09398 | 1.09398 |
| 26 | logistic_regression | cat__grade_B | -0.97540 | 0.97540 |
| 30 | logistic_regression | cat__grade_F | 0.94384 | 0.94384 |
| 29 | logistic_regression | cat__grade_E | 0.79837 | 0.79837 |
| 60 | logistic_regression | cat__sub_grade_infrequent_sklearn | 0.70846 | 0.70846 |
| 59 | logistic_regression | cat__sub_grade_F3 | 0.58553 | 0.58553 |
| 2 | logistic_regression | num__int_rate | -0.53586 | 0.53586 |

### decision_tree

| index | model | feature | importance |
| --- | --- | --- | --- |
| 146 | decision_tree | cat__zip3_866 | 0.21713 |
| 147 | decision_tree | cat__zip3_937 | 0.18555 |
| 140 | decision_tree | cat__zip3_116 | 0.16166 |
| 142 | decision_tree | cat__zip3_295 | 0.11694 |
| 139 | decision_tree | cat__zip3_051 | 0.10963 |
| 2 | decision_tree | num__int_rate | 0.09811 |
| 138 | decision_tree | cat__zip3_008 | 0.08498 |
| 1 | decision_tree | num__term_months | 0.01303 |
| 25 | decision_tree | cat__grade_A | 0.01298 |
| 132 | decision_tree | cat__address_state_VA | 0.00000 |
| 10 | decision_tree | num__total_acc | 0.00000 |
| 11 | decision_tree | num__mort_acc | 0.00000 |
| 4 | decision_tree | num__annual_inc | 0.00000 |
| 5 | decision_tree | num__dti | 0.00000 |
| 6 | decision_tree | num__open_acc | 0.00000 |

### random_forest

| index | model | feature | importance |
| --- | --- | --- | --- |
| 142 | random_forest | cat__zip3_295 | 0.12661 |
| 138 | random_forest | cat__zip3_008 | 0.12072 |
| 139 | random_forest | cat__zip3_051 | 0.11828 |
| 146 | random_forest | cat__zip3_866 | 0.11468 |
| 147 | random_forest | cat__zip3_937 | 0.10895 |
| 140 | random_forest | cat__zip3_116 | 0.10728 |
| 2 | random_forest | num__int_rate | 0.05582 |
| 25 | random_forest | cat__grade_A | 0.03129 |
| 1 | random_forest | num__term_months | 0.03115 |
| 15 | random_forest | num__loan_to_income | 0.02088 |
| 5 | random_forest | num__dti | 0.01652 |
| 26 | random_forest | cat__grade_B | 0.01488 |
| 16 | random_forest | num__installment_to_monthly_income | 0.01425 |
| 29 | random_forest | cat__grade_E | 0.01181 |
| 4 | random_forest | num__annual_inc | 0.00775 |

## Recommended improvements

- Select the operating threshold using business cost: false approvals of bad loans usually cost more than false declines.
- Validate with a time-based split by `issue_d` before production; random splits can overstate generalization.
- Calibrate probabilities with `CalibratedClassifierCV` if the score will be interpreted as probability of default.
- Compare a policy-feature-free model with the default model to understand whether grade/rate information is leaking underwriting decisions.
- Consider text/NLP features from `title` or normalized job groups from `emp_title` only after establishing a strong baseline.
- Add fairness and stability checks across geography, term, home ownership, and income bands before deployment.
