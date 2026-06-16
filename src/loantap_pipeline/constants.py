"""Shared constants for the LoanTap credit-risk pipeline."""

TARGET_COL = "loan_status"
DEFAULT_POSITIVE_LABEL = "Charged Off"
DEFAULT_NEGATIVE_LABEL = "Fully Paid"

REQUIRED_COLUMNS = {
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_title",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "loan_status",
    "purpose",
    "title",
    "dti",
    "earliest_cr_line",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "initial_list_status",
    "application_type",
    "mort_acc",
    "pub_rec_bankruptcies",
    "address",
}
