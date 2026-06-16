# Data Dictionary

This dictionary documents raw and engineered variables used by the credit risk pipeline.

## Model Features

| feature | type | source | engineered | missing_percentage | business_interpretation |
| --- | --- | --- | --- | --- | --- |
| loan_amnt | numeric | raw | False | 0.000 | Requested loan principal. |
| term_months | numeric | term | True | 0.000 | Loan repayment term in months. |
| int_rate | numeric | raw | False | 0.000 | Loan interest rate. |
| installment | numeric | raw | False | 0.000 | Monthly loan installment. |
| annual_inc | numeric | raw | False | 0.000 | Borrower annual income. |
| dti | numeric | raw | False | 0.000 | Debt-to-income ratio. |
| open_acc | numeric | raw | False | 0.000 | Number of open credit accounts. |
| pub_rec | numeric | raw | False | 0.000 | Number of public records. |
| revol_bal | numeric | raw | False | 0.000 | Revolving credit balance. |
| revol_util | numeric | raw | False | 0.070 | Revolving utilization percentage. |
| total_acc | numeric | raw | False | 0.000 | Total number of credit accounts. |
| mort_acc | numeric | raw | False | 9.543 | Number of mortgage accounts. |
| pub_rec_bankruptcies | numeric | raw | False | 0.135 | Number of public record bankruptcies. |
| credit_history_months | numeric | earliest_cr_line + issue_d | True | 0.000 | Credit history age at loan issue, in months. |
| credit_history_years | numeric | earliest_cr_line + issue_d | True | 0.000 | Credit history age at loan issue, in years. |
| emp_length_years | numeric | emp_length | True | 4.621 | Parsed employment length in years. |
| loan_to_income | numeric | loan_amnt + annual_inc | True | 0.000 | Loan amount divided by annual income. |
| installment_to_monthly_income | numeric | installment + annual_inc | True | 0.000 | Monthly payment burden relative to monthly income. |
| revol_bal_income_ratio | numeric | revol_bal + annual_inc | True | 0.000 | Revolving balance relative to annual income. |
| credit_stress_index | numeric | dti + revol_util + installment_to_monthly_income | True | 0.070 | Composite stress proxy combining debt, utilization, and payment burden. |
| has_mort_acc | numeric | mort_acc | True | 0.000 | Indicator for at least one mortgage account. |
| has_pub_rec | numeric | pub_rec | True | 0.000 | Indicator for at least one public record. |
| has_pub_rec_bankruptcies | numeric | pub_rec_bankruptcies | True | 0.000 | Indicator for at least one bankruptcy record. |
| mort_acc_missing | numeric | mort_acc | True | 0.000 | Missingness indicator for mortgage account count. |
| pub_rec_missing | numeric | pub_rec | True | 0.000 | Missingness indicator for public record count. |
| pub_rec_bankruptcies_missing | numeric | pub_rec_bankruptcies | True | 0.000 | Missingness indicator for bankruptcy count. |
| bankruptcy_missing | numeric | pub_rec_bankruptcies | True | 0.000 | Business-friendly alias for bankruptcy missingness. |
| emp_length_missing | numeric | emp_length | True | 0.000 | Missingness indicator for employment length. |
| revol_util_missing | numeric | revol_util | True | 0.000 | Missingness indicator for revolving utilization. |
| grade | categorical | raw | False | 0.000 | Loan grade assigned by underwriting/pricing. |
| sub_grade | categorical | raw | False | 0.000 | Detailed loan sub-grade. |
| home_ownership | categorical | raw | False | 0.000 | Borrower home ownership category. |
| verification_status | categorical | raw | False | 0.000 | Income verification status. |
| purpose | categorical | raw | False | 0.000 | Borrower-stated loan purpose. |
| initial_list_status | categorical | raw | False | 0.000 | Initial listing status. |
| application_type | categorical | raw | False | 0.000 | Individual, joint, or direct-pay application type. |
| address_state | categorical | address | True | 0.000 | State extracted from borrower address. |
| zip3 | categorical | address | True | 0.000 | First three digits of ZIP code extracted from address. |

## Removed or Transformed Fields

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
