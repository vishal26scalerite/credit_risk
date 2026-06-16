# Feature Importance Report

Primary explanation view for champion model: `logistic_regression`.

## Top 20 Champion Features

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
| cat__purpose_car | 1.02414 |
| cat__address_state_AL | 1.02080 |
| cat__address_state_AK | 1.01731 |
| cat__address_state_OR | 0.99432 |
| cat__address_state_RI | 0.92327 |

## Business Interpretation

- Higher loan burden, payment burden, utilization, and weaker grade/sub-grade signals usually indicate higher default risk.
- Credit history depth, account history, and lower stress indicators generally support lower risk.
- Treat geography and ZIP-derived fields as portfolio analytics signals and review them carefully for governance/fairness before production use.

## All Model Importance Tables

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
