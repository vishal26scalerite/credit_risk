"""Data ingest, validation, profiling, and feature engineering."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence, Tuple

from loantap_pipeline.constants import (
    DEFAULT_NEGATIVE_LABEL,
    DEFAULT_POSITIVE_LABEL,
    REQUIRED_COLUMNS,
    TARGET_COL,
)
from loantap_pipeline.dependencies import np, pd


def read_dataset(path: Any, sample_rows: Optional[int]) -> Any:
    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}. Pass --input with the CSV path."
        )
    df = pd.read_csv(path)
    if sample_rows is not None and sample_rows < len(df):
        df = df.sample(n=sample_rows, random_state=42).reset_index(drop=True)
    return df


def validate_columns(df: Any) -> None:
    missing = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))


def top_missing_table(df: Any, n: Optional[int] = 15) -> Any:
    missing = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_percent": df.isna().mean().mul(100).round(3),
        }
    )
    missing = missing.sort_values("missing_percent", ascending=False)
    return missing if n is None else missing.head(n)


def high_correlation_table(df: Any, threshold: float = 0.80) -> Any:
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return pd.DataFrame(columns=["feature_1", "feature_2", "correlation"])

    corr = numeric_df.corr()
    mask = np.triu(np.ones(corr.shape), k=1).astype(bool)
    pairs = corr.where(mask).stack().reset_index()
    pairs.columns = ["feature_1", "feature_2", "correlation"]
    pairs = pairs[pairs["correlation"].abs() >= threshold]
    return pairs.sort_values("correlation", key=lambda s: s.abs(), ascending=False)


def profile_raw_data(df: Any) -> Dict[str, Any]:
    target_counts = df[TARGET_COL].value_counts(dropna=False)
    target_pct = df[TARGET_COL].value_counts(normalize=True, dropna=False).mul(100)
    cardinality = (
        df.select_dtypes(include="object")
        .nunique(dropna=False)
        .sort_values(ascending=False)
    )

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_counts": target_counts,
        "target_percent": target_pct.round(2),
        "missing": top_missing_table(df, n=None),
        "object_cardinality": cardinality,
        "high_correlations": high_correlation_table(df),
    }


def parse_emp_length(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if "<" in text:
        return 0.5
    if "10+" in text:
        return 10.0
    match = re.search(r"\d+", text)
    if match:
        return float(match.group(0))
    return np.nan


def parse_months_between(start: Any, end: Any) -> Any:
    months = (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month)
    return months.where(months >= 0)


def extract_state(address: Any) -> Any:
    return address.astype(str).str.extract(r"\b([A-Z]{2})\s+\d{5}\s*$")[0]


def extract_zip3(address: Any) -> Any:
    zip_code = address.astype(str).str.extract(r"(\d{5})\s*$")[0]
    return zip_code.str[:3]


def build_feature_frame(
    raw_df: Any,
    drop_policy_features: bool,
) -> Tuple[Any, Any, Dict[str, Any]]:
    df = raw_df.copy()
    initial_rows = len(df)
    df = df.drop_duplicates().copy()

    # Only finalized outcomes can train the supervised target. In-progress or
    # ambiguous loan statuses are excluded before the default flag is created.
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip()
    df = df[df[TARGET_COL].isin([DEFAULT_NEGATIVE_LABEL, DEFAULT_POSITIVE_LABEL])]
    df["default_flag"] = (df[TARGET_COL] == DEFAULT_POSITIVE_LABEL).astype(int)

    issue_dt = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    earliest_dt = pd.to_datetime(
        df["earliest_cr_line"], format="%b-%Y", errors="coerce"
    )

    df["term_months"] = (
        df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    )
    df["emp_length_years"] = df["emp_length"].apply(parse_emp_length)
    df["credit_history_months"] = parse_months_between(earliest_dt, issue_dt)
    df["credit_history_years"] = df["credit_history_months"] / 12.0
    df["address_state"] = extract_state(df["address"])
    df["zip3"] = extract_zip3(df["address"])

    annual_inc = df["annual_inc"].replace(0, np.nan)
    monthly_inc = annual_inc / 12.0
    df["loan_to_income"] = df["loan_amnt"] / annual_inc
    df["installment_to_monthly_income"] = df["installment"] / monthly_inc
    df["revol_bal_income_ratio"] = df["revol_bal"] / annual_inc
    # This composite is intentionally simple and auditable: it combines debt
    # load, revolving utilization, and payment burden into one stress signal.
    df["credit_stress_index"] = (
        df["dti"] / 100.0
        + df["revol_util"] / 100.0
        + df["installment_to_monthly_income"]
    )

    for col in ["mort_acc", "pub_rec", "pub_rec_bankruptcies"]:
        df[f"has_{col}"] = (df[col].fillna(0) > 0).astype(int)
        df[f"{col}_missing"] = df[col].isna().astype(int)
    df["bankruptcy_missing"] = df["pub_rec_bankruptcies_missing"]
    df["emp_length_missing"] = df["emp_length"].isna().astype(int)
    df["revol_util_missing"] = df["revol_util"].isna().astype(int)

    df["home_ownership"] = (
        df["home_ownership"]
        .where(df["home_ownership"].isin(["RENT", "OWN", "MORTGAGE"]), "OTHER")
        .astype("object")
    )

    numeric_features = [
        "loan_amnt",
        "term_months",
        "int_rate",
        "installment",
        "annual_inc",
        "dti",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
        "mort_acc",
        "pub_rec_bankruptcies",
        "credit_history_months",
        "credit_history_years",
        "emp_length_years",
        "loan_to_income",
        "installment_to_monthly_income",
        "revol_bal_income_ratio",
        "credit_stress_index",
        "has_mort_acc",
        "has_pub_rec",
        "has_pub_rec_bankruptcies",
        "mort_acc_missing",
        "pub_rec_missing",
        "pub_rec_bankruptcies_missing",
        "bankruptcy_missing",
        "emp_length_missing",
        "revol_util_missing",
    ]
    categorical_features = [
        "grade",
        "sub_grade",
        "home_ownership",
        "verification_status",
        "purpose",
        "initial_list_status",
        "application_type",
        "address_state",
        "zip3",
    ]

    if drop_policy_features:
        # These fields may be produced by pricing or underwriting policy, so
        # remove them when scoring must happen before those decisions exist.
        policy_numeric = {"int_rate", "installment"}
        policy_categorical = {"grade", "sub_grade"}
        numeric_features = [c for c in numeric_features if c not in policy_numeric]
        categorical_features = [
            c for c in categorical_features if c not in policy_categorical
        ]

    X = df[numeric_features + categorical_features].copy()
    y = df["default_flag"].copy()

    metadata = {
        "initial_rows": int(initial_rows),
        "rows_after_duplicate_drop": int(len(raw_df.drop_duplicates())),
        "rows_after_target_filter": int(len(df)),
        "dropped_rows": int(initial_rows - len(df)),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "dropped_raw_columns": [
            "emp_title",
            "title",
            "address",
            "issue_d",
            "earliest_cr_line",
            "term",
            TARGET_COL,
        ],
        "drop_policy_features": bool(drop_policy_features),
        "analysis_frame": df,
        "issue_date": issue_dt,
    }
    return X, y, metadata


def simple_feature_matrix_for_selection(X: Any) -> Any:
    prepared = pd.DataFrame(index=X.index)
    for col in X.columns:
        series = X[col]
        if pd.api.types.is_numeric_dtype(series):
            prepared[col] = series.fillna(series.median())
        else:
            filled = series.fillna("__missing__").astype(str)
            prepared[col] = pd.factorize(filled)[0]
    return prepared.replace([np.inf, -np.inf], np.nan).fillna(0)


def mutual_information_table(
    deps: Dict[str, Any],
    X: Any,
    y: Any,
    args: Any,
) -> Any:
    sample_rows = 10000 if args.quick else 50000
    if len(X) > sample_rows:
        idx = y.sample(n=sample_rows, random_state=args.random_state).index
        X_work = X.loc[idx]
        y_work = y.loc[idx]
    else:
        X_work = X
        y_work = y

    X_prepared = simple_feature_matrix_for_selection(X_work)
    discrete = [not pd.api.types.is_numeric_dtype(X_work[col]) for col in X_work.columns]
    scores = deps["mutual_info_classif"](
        X_prepared,
        y_work,
        discrete_features=discrete,
        random_state=args.random_state,
    )
    return (
        pd.DataFrame({"feature": X.columns, "mutual_information": scores})
        .sort_values("mutual_information", ascending=False)
        .reset_index(drop=True)
    )


def vif_table(X: Any, max_rows: int = 50000) -> Any:
    numeric = X.select_dtypes(include="number").copy()
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    if len(numeric) > max_rows:
        numeric = numeric.sample(n=max_rows, random_state=42)
    numeric = numeric.fillna(numeric.median())

    rows = []
    columns = list(numeric.columns)
    arr = numeric.to_numpy(dtype=float)
    arr = (arr - arr.mean(axis=0)) / np.where(arr.std(axis=0) == 0, 1, arr.std(axis=0))

    for idx, feature in enumerate(columns):
        y_col = arr[:, idx]
        x_cols = np.delete(arr, idx, axis=1)
        x_cols = np.column_stack([np.ones(len(x_cols)), x_cols])
        try:
            beta, *_ = np.linalg.lstsq(x_cols, y_col, rcond=None)
            pred = x_cols @ beta
            ss_res = float(np.sum((y_col - pred) ** 2))
            ss_tot = float(np.sum((y_col - y_col.mean()) ** 2))
            r2 = 1 - ss_res / ss_tot if ss_tot else 0
            vif = np.inf if r2 >= 0.999999 else 1 / max(1 - r2, 1e-12)
        except Exception:
            vif = np.nan
        rows.append({"feature": feature, "vif": vif})

    return pd.DataFrame(rows).sort_values("vif", ascending=False)


def leakage_review(metadata: Dict[str, Any]) -> Any:
    rows = [
        {
            "feature": "emp_title",
            "decision": "removed",
            "reason": "High-cardinality free text with noisy employer spellings.",
            "business_justification": "Hard to govern and unstable across future applicants.",
        },
        {
            "feature": "title",
            "decision": "removed",
            "reason": "Free-text borrower-provided loan title overlaps with purpose.",
            "business_justification": "Baseline model should use stable, explainable fields first.",
        },
        {
            "feature": "address",
            "decision": "transformed",
            "reason": "Raw address is personally identifying and high-cardinality.",
            "business_justification": "Only state and zip3 are retained for portfolio/geography signals.",
        },
        {
            "feature": "issue_d",
            "decision": "removed from model, retained for stability testing",
            "reason": "Loan issue date can encode temporal portfolio drift.",
            "business_justification": "Use for time validation, not as a direct approval feature.",
        },
        {
            "feature": "earliest_cr_line",
            "decision": "transformed",
            "reason": "Raw date converted into credit_history_months/years at issue date.",
            "business_justification": "Age of credit history is interpretable and reproducible.",
        },
        {
            "feature": "loan_status",
            "decision": "target only",
            "reason": "Outcome label.",
            "business_justification": "Never included as an input feature.",
        },
    ]
    if metadata.get("drop_policy_features"):
        for feature in ["grade", "sub_grade", "int_rate", "installment"]:
            rows.append(
                {
                    "feature": feature,
                    "decision": "removed by --drop-policy-features",
                    "reason": "May be assigned during/after underwriting.",
                    "business_justification": "Use this setting for pre-pricing application scoring.",
                }
            )
    else:
        for feature in ["grade", "sub_grade", "int_rate", "installment"]:
            rows.append(
                {
                    "feature": feature,
                    "decision": "kept",
                    "reason": "Useful for post-origination risk analytics.",
                    "business_justification": "Can be appropriate for portfolio monitoring, not necessarily application underwriting.",
                }
            )
    return pd.DataFrame(rows)


def feature_source_and_description(feature: str) -> Tuple[str, bool, str]:
    descriptions = {
        "loan_amnt": ("raw", False, "Requested loan principal."),
        "term_months": ("term", True, "Loan repayment term in months."),
        "int_rate": ("raw", False, "Loan interest rate."),
        "installment": ("raw", False, "Monthly loan installment."),
        "annual_inc": ("raw", False, "Borrower annual income."),
        "dti": ("raw", False, "Debt-to-income ratio."),
        "open_acc": ("raw", False, "Number of open credit accounts."),
        "pub_rec": ("raw", False, "Number of public records."),
        "revol_bal": ("raw", False, "Revolving credit balance."),
        "revol_util": ("raw", False, "Revolving utilization percentage."),
        "total_acc": ("raw", False, "Total number of credit accounts."),
        "mort_acc": ("raw", False, "Number of mortgage accounts."),
        "pub_rec_bankruptcies": ("raw", False, "Number of public record bankruptcies."),
        "credit_history_months": ("earliest_cr_line + issue_d", True, "Credit history age at loan issue, in months."),
        "credit_history_years": ("earliest_cr_line + issue_d", True, "Credit history age at loan issue, in years."),
        "emp_length_years": ("emp_length", True, "Parsed employment length in years."),
        "loan_to_income": ("loan_amnt + annual_inc", True, "Loan amount divided by annual income."),
        "installment_to_monthly_income": ("installment + annual_inc", True, "Monthly payment burden relative to monthly income."),
        "revol_bal_income_ratio": ("revol_bal + annual_inc", True, "Revolving balance relative to annual income."),
        "credit_stress_index": ("dti + revol_util + installment_to_monthly_income", True, "Composite stress proxy combining debt, utilization, and payment burden."),
        "has_mort_acc": ("mort_acc", True, "Indicator for at least one mortgage account."),
        "has_pub_rec": ("pub_rec", True, "Indicator for at least one public record."),
        "has_pub_rec_bankruptcies": ("pub_rec_bankruptcies", True, "Indicator for at least one bankruptcy record."),
        "mort_acc_missing": ("mort_acc", True, "Missingness indicator for mortgage account count."),
        "pub_rec_missing": ("pub_rec", True, "Missingness indicator for public record count."),
        "pub_rec_bankruptcies_missing": ("pub_rec_bankruptcies", True, "Missingness indicator for bankruptcy count."),
        "bankruptcy_missing": ("pub_rec_bankruptcies", True, "Business-friendly alias for bankruptcy missingness."),
        "emp_length_missing": ("emp_length", True, "Missingness indicator for employment length."),
        "revol_util_missing": ("revol_util", True, "Missingness indicator for revolving utilization."),
        "grade": ("raw", False, "Loan grade assigned by underwriting/pricing."),
        "sub_grade": ("raw", False, "Detailed loan sub-grade."),
        "home_ownership": ("raw", False, "Borrower home ownership category."),
        "verification_status": ("raw", False, "Income verification status."),
        "purpose": ("raw", False, "Borrower-stated loan purpose."),
        "initial_list_status": ("raw", False, "Initial listing status."),
        "application_type": ("raw", False, "Individual, joint, or direct-pay application type."),
        "address_state": ("address", True, "State extracted from borrower address."),
        "zip3": ("address", True, "First three digits of ZIP code extracted from address."),
    }
    return descriptions.get(feature, ("unknown", True, "Model feature."))
