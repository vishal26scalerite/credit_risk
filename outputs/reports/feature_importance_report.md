# Feature Importance Report

Primary explanation view for champion model: `logistic_regression`.

## Top 20 Champion Features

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
| 41 | logistic_regression | cat__sub_grade_B1 | -0.53364 | 0.53364 |
| 37 | logistic_regression | cat__sub_grade_A2 | -0.51023 | 0.51023 |
| 81 | logistic_regression | cat__purpose_small_business | 0.50254 | 0.50254 |
| 62 | logistic_regression | cat__sub_grade_F2 | 0.48856 | 0.48856 |
| 42 | logistic_regression | cat__sub_grade_B2 | -0.40941 | 0.40941 |

## Business Interpretation

- Higher loan burden, payment burden, utilization, and weaker grade/sub-grade signals usually indicate higher default risk.
- Credit history depth, account history, and lower stress indicators generally support lower risk.
- Treat geography and ZIP-derived fields as portfolio analytics signals and review them carefully for governance/fairness before production use.

## All Model Importance Tables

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
