# Feature Importance Report

Primary explanation view for champion model: `lightgbm`.

## Top 20 Champion Features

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
| num__installment | 63 |
| num__revol_bal_income_ratio | 60 |
| num__installment_to_monthly_income | 51 |
| cat__home_ownership_RENT | 48 |
| cat__purpose_small_business | 48 |

## Business Interpretation

- Higher loan burden, payment burden, utilization, and weaker grade/sub-grade signals usually indicate higher default risk.
- Credit history depth, account history, and lower stress indicators generally support lower risk.
- Treat geography and ZIP-derived fields as portfolio analytics signals and review them carefully for governance/fairness before production use.

## All Model Importance Tables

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
