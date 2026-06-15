# Data Dictionary

This dictionary documents raw and engineered variables used by the credit risk pipeline.

## Model Features

| index | feature | type | source | engineered | missing_percentage | business_interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | loan_amnt | numeric | raw | False | 0.000 | Requested loan principal. |
| 1 | term_months | numeric | term | True | 0.000 | Loan repayment term in months. |
| 2 | int_rate | numeric | raw | False | 0.000 | Loan interest rate. |
| 3 | installment | numeric | raw | False | 0.000 | Monthly loan installment. |
| 4 | annual_inc | numeric | raw | False | 0.000 | Borrower annual income. |
| 5 | dti | numeric | raw | False | 0.000 | Debt-to-income ratio. |
| 6 | open_acc | numeric | raw | False | 0.000 | Number of open credit accounts. |
| 7 | pub_rec | numeric | raw | False | 0.000 | Number of public records. |
| 8 | revol_bal | numeric | raw | False | 0.000 | Revolving credit balance. |
| 9 | revol_util | numeric | raw | False | 0.070 | Revolving utilization percentage. |
| 10 | total_acc | numeric | raw | False | 0.000 | Total number of credit accounts. |
| 11 | mort_acc | numeric | raw | False | 9.543 | Number of mortgage accounts. |
| 12 | pub_rec_bankruptcies | numeric | raw | False | 0.135 | Number of public record bankruptcies. |
| 13 | credit_history_months | numeric | earliest_cr_line + issue_d | True | 0.000 | Credit history age at loan issue, in months. |
| 14 | credit_history_years | numeric | earliest_cr_line + issue_d | True | 0.000 | Credit history age at loan issue, in years. |
| 15 | emp_length_years | numeric | emp_length | True | 4.621 | Parsed employment length in years. |
| 16 | loan_to_income | numeric | loan_amnt + annual_inc | True | 0.000 | Loan amount divided by annual income. |
| 17 | installment_to_monthly_income | numeric | installment + annual_inc | True | 0.000 | Monthly payment burden relative to monthly income. |
| 18 | revol_bal_income_ratio | numeric | revol_bal + annual_inc | True | 0.000 | Revolving balance relative to annual income. |
| 19 | credit_stress_index | numeric | dti + revol_util + installment_to_monthly_income | True | 0.070 | Composite stress proxy combining debt, utilization, and payment burden. |
| 20 | has_mort_acc | numeric | mort_acc | True | 0.000 | Indicator for at least one mortgage account. |
| 21 | has_pub_rec | numeric | pub_rec | True | 0.000 | Indicator for at least one public record. |
| 22 | has_pub_rec_bankruptcies | numeric | pub_rec_bankruptcies | True | 0.000 | Indicator for at least one bankruptcy record. |
| 23 | mort_acc_missing | numeric | mort_acc | True | 0.000 | Missingness indicator for mortgage account count. |
| 24 | pub_rec_missing | numeric | pub_rec | True | 0.000 | Missingness indicator for public record count. |
| 25 | pub_rec_bankruptcies_missing | numeric | pub_rec_bankruptcies | True | 0.000 | Missingness indicator for bankruptcy count. |
| 26 | bankruptcy_missing | numeric | pub_rec_bankruptcies | True | 0.000 | Business-friendly alias for bankruptcy missingness. |
| 27 | emp_length_missing | numeric | emp_length | True | 0.000 | Missingness indicator for employment length. |
| 28 | revol_util_missing | numeric | revol_util | True | 0.000 | Missingness indicator for revolving utilization. |
| 29 | grade | categorical | raw | False | 0.000 | Loan grade assigned by underwriting/pricing. |
| 30 | sub_grade | categorical | raw | False | 0.000 | Detailed loan sub-grade. |
| 31 | home_ownership | categorical | raw | False | 0.000 | Borrower home ownership category. |
| 32 | verification_status | categorical | raw | False | 0.000 | Income verification status. |
| 33 | purpose | categorical | raw | False | 0.000 | Borrower-stated loan purpose. |
| 34 | initial_list_status | categorical | raw | False | 0.000 | Initial listing status. |
| 35 | application_type | categorical | raw | False | 0.000 | Individual, joint, or direct-pay application type. |
| 36 | address_state | categorical | address | True | 0.000 | State extracted from borrower address. |
| 37 | zip3 | categorical | address | True | 0.000 | First three digits of ZIP code extracted from address. |

## Removed or Transformed Fields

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
