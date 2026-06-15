# Feature Selection Report

## Mutual Information

Higher values indicate stronger univariate dependency with charged-off risk.

| index | feature | mutual_information |
| --- | --- | --- |
| 0 | zip3 | 0.213636 |
| 1 | int_rate | 0.035312 |
| 2 | sub_grade | 0.034815 |
| 3 | grade | 0.032294 |
| 4 | term_months | 0.016300 |
| 5 | installment | 0.014866 |
| 6 | installment_to_monthly_income | 0.013119 |
| 7 | loan_to_income | 0.012655 |
| 8 | credit_stress_index | 0.009878 |
| 9 | has_mort_acc | 0.009096 |
| 10 | dti | 0.008651 |
| 11 | loan_amnt | 0.006165 |
| 12 | annual_inc | 0.006039 |
| 13 | revol_bal_income_ratio | 0.005351 |
| 14 | mort_acc | 0.004749 |
| 15 | verification_status | 0.003305 |
| 16 | emp_length_missing | 0.003089 |
| 17 | pub_rec_bankruptcies_missing | 0.002991 |
| 18 | revol_util | 0.002879 |
| 19 | total_acc | 0.002776 |
| 20 | home_ownership | 0.002566 |
| 21 | purpose | 0.002055 |
| 22 | has_pub_rec | 0.001814 |
| 23 | revol_util_missing | 0.001680 |
| 24 | pub_rec_bankruptcies | 0.001093 |
| 25 | mort_acc_missing | 0.000714 |
| 26 | address_state | 0.000480 |
| 27 | pub_rec | 0.000193 |
| 28 | application_type | 0.000085 |
| 29 | initial_list_status | 0.000045 |

## VIF Analysis

VIF is computed on numeric engineered features after median imputation. Values above 5-10 deserve review for linear models.

| index | feature | vif |
| --- | --- | --- |
| 25 | bankruptcy_missing | inf |
| 24 | pub_rec_bankruptcies_missing | inf |
| 14 | credit_history_years | inf |
| 13 | credit_history_months | inf |
| 19 | credit_stress_index | 13294.100 |
| 9 | revol_util | 9967.571 |
| 5 | dti | 1123.955 |
| 17 | installment_to_monthly_income | 356.759 |
| 0 | loan_amnt | 79.148 |
| 16 | loan_to_income | 72.795 |
| 3 | installment | 70.978 |
| 22 | has_pub_rec_bankruptcies | 18.022 |
| 12 | pub_rec_bankruptcies | 13.764 |
| 21 | has_pub_rec | 9.329 |
| 1 | term_months | 8.743 |
| 7 | pub_rec | 5.090 |
| 18 | revol_bal_income_ratio | 3.629 |
| 8 | revol_bal | 3.528 |
| 2 | int_rate | 2.614 |
| 10 | total_acc | 2.392 |
| 20 | has_mort_acc | 2.206 |
| 6 | open_acc | 2.186 |
| 11 | mort_acc | 2.115 |
| 27 | revol_util_missing | 1.815 |
| 4 | annual_inc | 1.466 |
| 23 | mort_acc_missing | 1.285 |
| 15 | emp_length_years | 1.087 |
| 26 | emp_length_missing | 1.086 |

## Leakage Review

| index | feature | decision | reason | business_justification |
| --- | --- | --- | --- | --- |
| 0 | emp_title | removed | High-cardinality free text with noisy employer spellings. | Hard to govern and unstable across future applicants. |
| 1 | title | removed | Free-text borrower-provided loan title overlaps with purpose. | Baseline model should use stable, explainable fields first. |
| 2 | address | transformed | Raw address is personally identifying and high-cardinality. | Only state and zip3 are retained for portfolio/geography signals. |
| 3 | issue_d | removed from model, retained for stability testing | Loan issue date can encode temporal portfolio drift. | Use for time validation, not as a direct approval feature. |
| 4 | earliest_cr_line | transformed | Raw date converted into credit_history_months/years at issue date. | Age of credit history is interpretable and reproducible. |
| 5 | loan_status | target only | Outcome label. | Never included as an input feature. |
| 6 | grade | kept | Useful for post-origination risk analytics. | Can be appropriate for portfolio monitoring, not necessarily application underwriting. |
| 7 | sub_grade | kept | Useful for post-origination risk analytics. | Can be appropriate for portfolio monitoring, not necessarily application underwriting. |
| 8 | int_rate | kept | Useful for post-origination risk analytics. | Can be appropriate for portfolio monitoring, not necessarily application underwriting. |
| 9 | installment | kept | Useful for post-origination risk analytics. | Can be appropriate for portfolio monitoring, not necessarily application underwriting. |
