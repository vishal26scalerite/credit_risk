# LoanTap Credit Risk ML Report

Generated: 2026-06-17 02:21:00
Input file: `logistic_regression.csv`

## Executive observations

- The raw dataset has 1,000 rows and 27 columns.
- Target mix is imbalanced: 221 Charged Off (22.10%) vs 779 Fully Paid (77.90%). Accuracy alone is therefore not a reliable model-quality measure.
- The main missing fields are listed below. The pipeline imputes numeric fields with training medians and categorical fields with training modes.
- `loan_amnt` and `installment` are usually highly correlated. Logistic regression can become unstable when both are kept; tree models are less sensitive.
- `emp_title`, `title`, and raw `address` are dropped as raw fields because they are noisy/high-cardinality. The script keeps structured address signals as `address_state` and `zip3`.
- Credit history is calculated at loan issue date, not from today's date. This keeps the feature reproducible and avoids time drift.
- Grade, sub-grade, interest rate, and installment may be policy or post-underwriting features. Use `--drop-policy-features` if the model must score applications before those values are assigned.

## Raw data profile

### Missing values

| missing_count | missing_percent |
| --- | --- |
| 81 | 8.100 |
| 68 | 6.800 |
| 52 | 5.200 |
| 8 | 0.800 |
| 1 | 0.100 |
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

### High numeric correlations

| feature_1 | feature_2 | correlation |
| --- | --- | --- |
| loan_amnt | installment | 0.9508 |

### High-cardinality object columns

| unique_values |
| --- |
| 1000 |
| 843 |
| 306 |
| 294 |
| 86 |
| 35 |
| 13 |
| 12 |
| 7 |
| 4 |
| 3 |
| 3 |
| 2 |
| 2 |
| 2 |

## Cleaning and transformation

- Rows after duplicate removal and target filtering: 1,000.
- Numeric features used: 29.
- Categorical features used: 9.
- Train/test split is stratified by the target.
- Logistic regression preprocessing: median imputation, train-only quantile clipping, scaling, and one-hot encoding.
- Tree preprocessing: median/mode imputation and one-hot encoding, without scaling.

### Engineered feature missingness

| missing_count | missing_percent |
| --- | --- |
| 81 | 8.100 |
| 52 | 5.200 |
| 1 | 0.100 |
| 1 | 0.100 |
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
| 0 | 0.000 |

## Model results

| model | accuracy | balanced_accuracy | precision_default | recall_default | f1_default | roc_auc | pr_auc_default | brier_score | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.7550 | 0.7124 | 0.4590 | 0.6364 | 0.5333 | 0.8284 | 0.6565 | 0.1506 | 0.4501 |
| random_forest | 0.6200 | 0.5932 | 0.3000 | 0.5455 | 0.3871 | 0.6367 | 0.3431 | 0.2277 | 0.6470 |
| decision_tree | 0.6150 | 0.5411 | 0.2609 | 0.4091 | 0.3186 | 0.6222 | 0.2884 | 0.2460 | 0.6825 |

Best model by default-class PR AUC: `logistic_regression`. For credit risk, compare precision and recall for Charged Off loans before choosing a production threshold.

## Confusion matrices at threshold 0.50

### logistic_regression

| Pred Fully Paid | Pred Charged Off |
| --- | --- |
| 123 | 33 |
| 16 | 28 |

### decision_tree

| Pred Fully Paid | Pred Charged Off |
| --- | --- |
| 105 | 51 |
| 26 | 18 |

### random_forest

| Pred Fully Paid | Pred Charged Off |
| --- | --- |
| 100 | 56 |
| 20 | 24 |

## Threshold review for best model

| model | threshold | precision_default | recall_default | f1_default |
| --- | --- | --- | --- | --- |
| logistic_regression | 0.0500 | 0.2867 | 0.9773 | 0.4433 |
| logistic_regression | 0.1000 | 0.3111 | 0.9545 | 0.4693 |
| logistic_regression | 0.1500 | 0.3333 | 0.9091 | 0.4878 |
| logistic_regression | 0.2000 | 0.3689 | 0.8636 | 0.5170 |
| logistic_regression | 0.2500 | 0.4000 | 0.8182 | 0.5373 |
| logistic_regression | 0.3000 | 0.4268 | 0.7955 | 0.5556 |
| logistic_regression | 0.3500 | 0.4342 | 0.7500 | 0.5500 |
| logistic_regression | 0.4000 | 0.4521 | 0.7500 | 0.5641 |
| logistic_regression | 0.4500 | 0.4545 | 0.6818 | 0.5455 |
| logistic_regression | 0.5000 | 0.4590 | 0.6364 | 0.5333 |
| logistic_regression | 0.5500 | 0.5000 | 0.6136 | 0.5510 |
| logistic_regression | 0.6000 | 0.5435 | 0.5682 | 0.5556 |
| logistic_regression | 0.6500 | 0.5897 | 0.5227 | 0.5542 |
| logistic_regression | 0.7000 | 0.6061 | 0.4545 | 0.5195 |
| logistic_regression | 0.7500 | 0.6207 | 0.4091 | 0.4932 |
| logistic_regression | 0.8000 | 0.7500 | 0.4091 | 0.5294 |
| logistic_regression | 0.8500 | 0.7500 | 0.3409 | 0.4688 |
| logistic_regression | 0.9000 | 0.9286 | 0.2955 | 0.4483 |

## Top model drivers

### logistic_regression

| feature | importance |
| --- | --- |
| cat__zip3_937 | 3.59367 |
| cat__zip3_866 | 3.17499 |
| cat__zip3_051 | 3.07021 |
| cat__zip3_116 | 3.02921 |
| cat__zip3_008 | 2.87941 |
| cat__zip3_295 | 2.82893 |
| cat__address_state_WY | 1.36576 |
| cat__address_state_ND | 1.30281 |
| cat__address_state_TX | 1.27977 |
| cat__purpose_other | 1.25578 |
| cat__address_state_HI | 1.21853 |
| cat__address_state_AA | 1.19881 |
| cat__address_state_ID | 1.11155 |
| cat__address_state_SC | 1.08536 |
| cat__address_state_PA | 1.04241 |

### decision_tree

| feature | importance |
| --- | --- |
| num__int_rate | 0.69389 |
| num__term_months | 0.10527 |
| num__dti | 0.10352 |
| num__loan_to_income | 0.09733 |
| num__loan_amnt | 0.00000 |
| num__annual_inc | 0.00000 |
| num__installment | 0.00000 |
| num__open_acc | 0.00000 |
| num__pub_rec | 0.00000 |
| num__revol_util | 0.00000 |
| num__revol_bal | 0.00000 |
| num__mort_acc | 0.00000 |
| num__pub_rec_bankruptcies | 0.00000 |
| num__credit_history_months | 0.00000 |
| num__total_acc | 0.00000 |

### random_forest

| feature | importance |
| --- | --- |
| num__int_rate | 0.18774 |
| num__dti | 0.09978 |
| num__loan_to_income | 0.09556 |
| num__term_months | 0.06741 |
| cat__grade_B | 0.05604 |
| cat__zip3_008 | 0.03937 |
| num__credit_stress_index | 0.03450 |
| num__loan_amnt | 0.03396 |
| cat__grade_A | 0.03304 |
| num__installment | 0.03028 |
| num__installment_to_monthly_income | 0.02814 |
| num__annual_inc | 0.02803 |
| cat__zip3_295 | 0.02424 |
| num__revol_bal | 0.02232 |
| num__revol_util | 0.02209 |

## Recommended improvements

- Select the operating threshold using business cost: false approvals of bad loans usually cost more than false declines.
- Validate with a time-based split by `issue_d` before production; random splits can overstate generalization.
- Calibrate probabilities with `CalibratedClassifierCV` if the score will be interpreted as probability of default.
- Compare a policy-feature-free model with the default model to understand whether grade/rate information is leaking underwriting decisions.
- Consider text/NLP features from `title` or normalized job groups from `emp_title` only after establishing a strong baseline.
- Add fairness and stability checks across geography, term, home ownership, and income bands before deployment.
