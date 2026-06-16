# Feature Selection Report

## Mutual Information

Higher values indicate stronger univariate dependency with charged-off risk.

| feature | mutual_information |
| --- | --- |
| zip3 | 0.236498 |
| sub_grade | 0.057297 |
| int_rate | 0.044640 |
| grade | 0.040354 |
| address_state | 0.037122 |
| loan_amnt | 0.035504 |
| revol_bal_income_ratio | 0.022022 |
| purpose | 0.018191 |
| has_pub_rec_bankruptcies | 0.017494 |
| revol_util | 0.014623 |
| dti | 0.013858 |
| installment | 0.013571 |
| revol_util_missing | 0.013454 |
| annual_inc | 0.010657 |
| loan_to_income | 0.009510 |
| credit_stress_index | 0.008463 |
| emp_length_years | 0.007146 |
| pub_rec_bankruptcies_missing | 0.006024 |
| credit_history_years | 0.004648 |
| pub_rec_bankruptcies | 0.004453 |
| total_acc | 0.004182 |
| verification_status | 0.002117 |
| credit_history_months | 0.001862 |
| application_type | 0.001760 |
| home_ownership | 0.001728 |
| installment_to_monthly_income | 0.001668 |
| mort_acc_missing | 0.001099 |
| revol_bal | 0.001059 |
| emp_length_missing | 0.000549 |
| initial_list_status | 0.000294 |

## VIF Analysis

VIF is computed on numeric engineered features after median imputation. Values above 5-10 deserve review for linear models.

| feature | vif |
| --- | --- |
| revol_util | inf |
| dti | inf |
| credit_stress_index | inf |
| installment_to_monthly_income | inf |
| credit_history_years | inf |
| revol_util_missing | inf |
| credit_history_months | inf |
| loan_amnt | 83.514 |
| installment | 73.253 |
| loan_to_income | 67.298 |
| has_pub_rec_bankruptcies | 27.541 |
| pub_rec_bankruptcies | 22.334 |
| has_pub_rec | 9.660 |
| term_months | 7.272 |
| pub_rec | 4.946 |
| revol_bal_income_ratio | 3.264 |
| revol_bal | 3.226 |
| annual_inc | 2.892 |
| int_rate | 2.392 |
| total_acc | 2.278 |
| has_mort_acc | 2.251 |
| mort_acc | 2.130 |
| open_acc | 2.107 |
| mort_acc_missing | 1.276 |
| emp_length_missing | 1.103 |
| emp_length_years | 1.100 |

## Leakage Review

| feature | decision | reason | business_justification |
| --- | --- | --- | --- |
| emp_title | removed | High-cardinality free text with noisy employer spellings. | Hard to govern and unstable across future applicants. |
| title | removed | Free-text borrower-provided loan title overlaps with purpose. | Baseline model should use stable, explainable fields first. |
| address | transformed | Raw address is personally identifying and high-cardinality. | Only state and zip3 are retained for portfolio/geography signals. |
| issue_d | removed from model, retained for stability testing | Loan issue date can encode temporal portfolio drift. | Use for time validation, not as a direct approval feature. |
| earliest_cr_line | transformed | Raw date converted into credit_history_months/years at issue date. | Age of credit history is interpretable and reproducible. |
| loan_status | target only | Outcome label. | Never included as an input feature. |
| grade | kept | Useful for post-origination risk analytics. | Can be appropriate for portfolio monitoring, not necessarily application underwriting. |
| sub_grade | kept | Useful for post-origination risk analytics. | Can be appropriate for portfolio monitoring, not necessarily application underwriting. |
| int_rate | kept | Useful for post-origination risk analytics. | Can be appropriate for portfolio monitoring, not necessarily application underwriting. |
| installment | kept | Useful for post-origination risk analytics. | Can be appropriate for portfolio monitoring, not necessarily application underwriting. |
