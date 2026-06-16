# Feature Selection Report

## Mutual Information

Higher values indicate stronger univariate dependency with charged-off risk.

| feature | mutual_information |
| --- | --- |
| zip3 | 0.222494 |
| sub_grade | 0.038121 |
| int_rate | 0.036239 |
| grade | 0.034933 |
| dti | 0.013008 |
| installment | 0.010990 |
| credit_stress_index | 0.010214 |
| installment_to_monthly_income | 0.010020 |
| term_months | 0.008357 |
| loan_amnt | 0.007267 |
| revol_bal_income_ratio | 0.006490 |
| loan_to_income | 0.004569 |
| revol_bal | 0.003658 |
| purpose | 0.003594 |
| has_mort_acc | 0.003487 |
| verification_status | 0.003296 |
| home_ownership | 0.003044 |
| revol_util | 0.002532 |
| address_state | 0.002262 |
| annual_inc | 0.002173 |
| pub_rec_bankruptcies_missing | 0.002120 |
| total_acc | 0.001716 |
| has_pub_rec | 0.001583 |
| credit_history_months | 0.001532 |
| pub_rec_missing | 0.000955 |
| initial_list_status | 0.000294 |
| revol_util_missing | 0.000192 |
| application_type | 0.000162 |
| emp_length_years | 0.000121 |
| open_acc | 0.000000 |

## VIF Analysis

VIF is computed on numeric engineered features after median imputation. Values above 5-10 deserve review for linear models.

| feature | vif |
| --- | --- |
| bankruptcy_missing | inf |
| pub_rec_bankruptcies_missing | inf |
| credit_history_years | inf |
| credit_history_months | inf |
| credit_stress_index | 23853.250 |
| revol_util | 17811.289 |
| dti | 2016.129 |
| installment_to_monthly_income | 597.373 |
| loan_amnt | 81.019 |
| loan_to_income | 75.617 |
| installment | 72.895 |
| has_pub_rec_bankruptcies | 18.974 |
| pub_rec_bankruptcies | 14.879 |
| term_months | 8.991 |
| has_pub_rec | 8.053 |
| pub_rec | 4.006 |
| revol_bal_income_ratio | 3.610 |
| revol_bal | 3.426 |
| int_rate | 2.687 |
| total_acc | 2.401 |
| annual_inc | 2.251 |
| has_mort_acc | 2.231 |
| open_acc | 2.175 |
| mort_acc | 2.143 |
| revol_util_missing | 1.455 |
| mort_acc_missing | 1.287 |
| emp_length_missing | 1.102 |
| emp_length_years | 1.097 |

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
