#!/usr/bin/env python3
"""Recruiter-safe Streamlit demo for the credit-risk model studio."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
OUTPUT_DIR = ROOT_DIR / "outputs"
POLICY_FEATURES = {"grade", "sub_grade", "int_rate", "installment"}

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def read_table(relative_path: str) -> pd.DataFrame:
    path = OUTPUT_DIR / relative_path
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    for column in frame.columns:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.notna().sum() == frame[column].notna().sum():
            frame[column] = converted
    return frame


@st.cache_data
def read_report(relative_path: str, max_chars: int = 6000) -> str:
    path = OUTPUT_DIR / relative_path
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")[:max_chars]


@st.cache_data
def load_dataset_profile() -> dict[str, Any]:
    return read_json(OUTPUT_DIR / "reports" / "dataset_profile.json")


@st.cache_resource
def load_scoring_service():
    from loantap_pipeline.serving import CreditRiskService

    return CreditRiskService(output_dir=OUTPUT_DIR)


def percent(value: Any) -> str:
    if value in (None, ""):
        return "n/a"
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return str(value)


def number(value: Any, precision: int = 3) -> str:
    if value in (None, ""):
        return "n/a"
    try:
        return f"{float(value):.{precision}f}"
    except (TypeError, ValueError):
        return str(value)


def clean_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    cleaned = frame.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.astype(object).where(pd.notna(cleaned), None)
    return cleaned.to_dict(orient="records")


def option_index(options: list[str], default: Any) -> int:
    text = str(default)
    return options.index(text) if text in options else 0


def selectbox(
    label: str,
    options: list[str],
    default: Any,
    key: str,
    container: Any = st,
):
    clean_options = list(dict.fromkeys(str(option) for option in options if str(option)))
    if not clean_options:
        clean_options = [str(default)]
    return container.selectbox(
        label,
        clean_options,
        index=option_index(clean_options, default),
        key=key,
    )


st.set_page_config(
    page_title="Credit Risk Model Studio",
    layout="wide",
)

performance_df = read_table("metrics/model_performance.csv")
registry_df = read_table("metrics/model_registry.csv")
cv_df = read_table("metrics/cross_validation_summary.csv")
threshold_df = read_table("thresholds/threshold_analysis.csv")
business_df = read_table("metrics/business_kpi_summary.csv")
calibration_df = read_table("metrics/calibration_curve.csv")
feature_df = read_table("feature_importance/feature_registry.csv")
leakage_df = read_table("reports/leakage_review.csv")
profile = load_dataset_profile()

st.title("Credit Risk Model Studio")
st.caption(
    "Recruiter-facing demo: model comparison, validation, leakage review, "
    "threshold analysis, registry, and lightweight scoring."
)

with st.sidebar:
    st.header("Demo Mode")
    st.write("Public version: training and hyperparameter jobs are disabled.")
    st.write("Use this version for recruiter-facing links.")
    if not registry_df.empty:
        champion = registry_df.iloc[0]
        st.metric("Champion", champion.get("model_name", "n/a"))
        st.metric("Best threshold", number(champion.get("best_threshold"), 2))
        st.metric("ROC AUC", number(champion.get("roc_auc")))
        st.metric("PR AUC", number(champion.get("pr_auc")))

tabs = st.tabs(
    [
        "Overview",
        "Validation",
        "Thresholds",
        "Governance",
        "Scoring Demo",
        "Resume",
    ]
)

with tabs[0]:
    st.subheader("Business use case")
    st.write(
        "A lender wants to reduce credit losses without turning the modeling "
        "process into a black box. This demo shows how a model studio can help "
        "a risk or ML team compare models, inspect leakage, choose a threshold, "
        "and explain the tradeoff between approvals and default capture."
    )

    col1, col2, col3, col4 = st.columns(4)
    row_count = profile.get("row_count") or profile.get("rows")
    default_rate = (
        profile.get("target_distribution_percent", {}).get("Charged Off")
        if profile
        else None
    )
    col1.metric("Rows analyzed", f"{int(row_count):,}" if row_count else "n/a")
    col2.metric("Target", "Charged Off")
    col3.metric("Default rate", f"{float(default_rate):.2f}%" if default_rate else "n/a")
    col4.metric("Models compared", f"{len(performance_df):,}" if not performance_df.empty else "n/a")

    if not performance_df.empty:
        chart_df = performance_df.set_index("model")[
            ["roc_auc", "pr_auc_default", "recall_default"]
        ]
        st.markdown("**Model comparison snapshot**")
        st.bar_chart(chart_df)

    st.markdown(
        """
**What this demonstrates**

- End-to-end ML lifecycle thinking, not just a notebook metric.
- Credit-risk-specific validation: PR AUC, recall on defaults, calibration, and threshold tradeoffs.
- Governance awareness through leakage review and champion/challenger tracking.
- A deployable demo layer recruiters can interact with safely.
"""
    )

with tabs[1]:
    st.subheader("Model validation")
    if performance_df.empty:
        st.info("Model performance artifacts are not available.")
    else:
        metric_columns = [
            "accuracy",
            "balanced_accuracy",
            "precision_default",
            "recall_default",
            "f1_default",
            "roc_auc",
            "pr_auc_default",
            "brier_score",
            "log_loss",
        ]
        visible_columns = ["model"] + [
            column for column in metric_columns if column in performance_df.columns
        ]
        st.dataframe(
            performance_df[visible_columns].sort_values(
                "pr_auc_default", ascending=False
            ),
            use_container_width=True,
            hide_index=True,
        )

        selected_metric = st.selectbox(
            "Metric to compare",
            [column for column in metric_columns if column in performance_df.columns],
            index=6 if "pr_auc_default" in performance_df.columns else 0,
        )
        st.bar_chart(performance_df.set_index("model")[selected_metric])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Cross-validation stability**")
        if cv_df.empty:
            st.info("No cross-validation artifact found.")
        else:
            st.dataframe(cv_df, use_container_width=True, hide_index=True)
    with col2:
        st.markdown("**Calibration curve**")
        if calibration_df.empty:
            st.info("No calibration artifact found.")
        else:
            st.line_chart(
                calibration_df.set_index("mean_predicted_probability")[
                    "observed_default_rate"
                ]
            )

with tabs[2]:
    st.subheader("Threshold and business tradeoffs")
    if threshold_df.empty:
        st.info("Threshold artifacts are not available.")
    else:
        models = threshold_df["model"].astype(str).unique().tolist()
        selected_model = st.selectbox("Model", models)
        model_thresholds = threshold_df[
            threshold_df["model"].astype(str) == selected_model
        ].copy()
        threshold_values = sorted(model_thresholds["threshold"].astype(float).unique())
        selected_threshold = st.slider(
            "Decision threshold",
            min_value=float(min(threshold_values)),
            max_value=float(max(threshold_values)),
            value=0.65 if 0.65 in threshold_values else float(threshold_values[-1]),
            step=0.05,
        )
        nearest_idx = (
            model_thresholds["threshold"]
            .astype(float)
            .sub(selected_threshold)
            .abs()
            .idxmin()
        )
        row = model_thresholds.loc[nearest_idx]
        col1, col2, col3 = st.columns(3)
        col1.metric("Precision on defaults", percent(row["precision_default"]))
        col2.metric("Recall on defaults", percent(row["recall_default"]))
        col3.metric("F1 score", number(row["f1_default"]))

        st.line_chart(
            model_thresholds.set_index("threshold")[
                ["precision_default", "recall_default", "f1_default"]
            ]
        )

    st.markdown("**Business simulation**")
    if business_df.empty:
        st.info("Business KPI artifact is not available.")
    else:
        st.dataframe(business_df, use_container_width=True, hide_index=True)

with tabs[3]:
    st.subheader("Governance and leakage review")
    policy_features_present = sorted(set(feature_df.get("feature", [])) & POLICY_FEATURES)
    if policy_features_present:
        st.warning(
            "This saved artifact includes post-pricing or policy fields: "
            + ", ".join(policy_features_present)
            + ". The repo supports retraining with `--drop-policy-features` for a "
            "pre-approval-safe version."
        )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Leakage decisions**")
        if leakage_df.empty:
            st.info("Leakage review artifact is not available.")
        else:
            st.dataframe(leakage_df, use_container_width=True, hide_index=True)
    with col2:
        st.markdown("**Model registry**")
        if registry_df.empty:
            st.info("Model registry artifact is not available.")
        else:
            st.dataframe(registry_df, use_container_width=True, hide_index=True)

    st.markdown("**Feature registry**")
    if feature_df.empty:
        st.info("Feature registry artifact is not available.")
    else:
        columns = [
            column
            for column in [
                "feature",
                "type",
                "source",
                "engineered",
                "selected",
                "business_interpretation",
            ]
            if column in feature_df.columns
        ]
        st.dataframe(feature_df[columns], use_container_width=True, hide_index=True)

with tabs[4]:
    st.subheader("Lightweight scoring demo")
    st.write(
        "This public demo scores a small manually entered application with the "
        "saved champion model. Live training is intentionally disabled for public hosting."
    )

    try:
        service = load_scoring_service()
        scoring_available = True
    except Exception as exc:
        scoring_available = False
        st.warning(f"Scoring is unavailable in this deployment: {exc}")

    if scoring_available:
        defaults = service.defaults
        options = service.category_options
        threshold = st.slider("Decision threshold", 0.0, 1.0, service.threshold, 0.01)
        lgd = st.slider("Loss given default", 0.10, 1.00, 0.60, 0.05)

        with st.form("public_score_form"):
            col1, col2, col3, col4 = st.columns(4)
            loan_amnt = col1.number_input(
                "Loan amount",
                min_value=500.0,
                max_value=100000.0,
                value=float(defaults.get("loan_amnt", 10000.0)),
                step=500.0,
            )
            term_months = col2.selectbox("Term", [36, 60], index=0)
            annual_inc = col3.number_input(
                "Annual income",
                min_value=0.0,
                value=float(defaults.get("annual_inc", 117000.0)),
                step=1000.0,
            )
            dti = col4.number_input(
                "DTI (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(defaults.get("dti", 26.24)),
                step=0.1,
            )

            col1, col2, col3, col4 = st.columns(4)
            credit_history_years = col1.number_input(
                "Credit history years",
                min_value=0.0,
                max_value=80.0,
                value=float(defaults.get("credit_history_years", 24.58)),
                step=0.25,
            )
            revol_util = col2.number_input(
                "Revolving utilization (%)",
                min_value=0.0,
                max_value=200.0,
                value=float(defaults.get("revol_util", 41.8)),
                step=0.1,
            )
            open_acc = col3.number_input("Open accounts", min_value=0, value=16)
            total_acc = col4.number_input("Total accounts", min_value=0, value=25)

            col1, col2, col3, col4 = st.columns(4)
            purpose = selectbox(
                "Purpose",
                options.get("purpose", ["debt_consolidation", "credit_card", "other"]),
                defaults.get("purpose", "debt_consolidation"),
                "public_purpose",
                col1,
            )
            home_ownership = selectbox(
                "Home ownership",
                options.get("home_ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"]),
                defaults.get("home_ownership", "RENT"),
                "public_home",
                col2,
            )
            verification_status = selectbox(
                "Verification",
                options.get(
                    "verification_status",
                    ["Not Verified", "Source Verified", "Verified"],
                ),
                defaults.get("verification_status", "Not Verified"),
                "public_verification",
                col3,
            )
            address_state = selectbox(
                "State",
                options.get("address_state", ["CA", "NY", "TX"]),
                defaults.get("address_state", "OK"),
                "public_state",
                col4,
            )

            submitted = st.form_submit_button("Score demo application", type="primary")

        if submitted:
            application = {
                "loan_amnt": loan_amnt,
                "term_months": term_months,
                "annual_inc": annual_inc,
                "dti": dti,
                "open_acc": open_acc,
                "total_acc": total_acc,
                "revol_util": revol_util,
                "revol_bal": defaults.get("revol_bal", 36369.0),
                "pub_rec": defaults.get("pub_rec", 0),
                "mort_acc": defaults.get("mort_acc", 0),
                "pub_rec_bankruptcies": defaults.get("pub_rec_bankruptcies", 0),
                "credit_history_years": credit_history_years,
                "emp_length_years": defaults.get("emp_length_years", 10.0),
                "purpose": purpose,
                "home_ownership": home_ownership,
                "verification_status": verification_status,
                "address_state": address_state,
                "initial_list_status": defaults.get("initial_list_status", "w"),
                "application_type": defaults.get("application_type", "INDIVIDUAL"),
                "zip3": defaults.get("zip3", "226"),
            }
            result = service.predict(application, input_type="application", threshold=threshold)
            prediction = result["predictions"][0]
            pd_value = float(prediction["default_probability"])
            expected_loss = pd_value * loan_amnt * lgd
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Default probability", f"{pd_value:.1%}")
            col2.metric("Decision", prediction["decision"])
            col3.metric("Risk band", prediction["risk_band"].title())
            col4.metric("Expected loss", f"${expected_loss:,.0f}")

with tabs[5]:
    st.subheader("Resume-ready project framing")
    st.markdown(
        """
**Project headline**

Credit Risk Model Studio: an end-to-end ML workbench for loan default prediction, model validation, governance, threshold analysis, and deployment-ready scoring.

**Resume bullets**

- Built a credit risk model development workbench to train, validate, compare, govern, and serve loan default prediction models.
- Compared logistic regression, decision tree, random forest, XGBoost, LightGBM, and CatBoost using ROC AUC, PR AUC, calibration, and threshold analysis.
- Created a recruiter-safe Streamlit demo with model comparison, leakage review, business simulation, champion/challenger registry, and scoring.
- Translated probability scores into business decisions with threshold tuning, manual-review bands, expected-loss estimates, and portfolio risk summaries.
- Added leakage review and optional policy-feature removal for pre-pricing-safe modeling.
"""
    )

    executive_summary = read_report("reports/executive_summary.md")
    if executive_summary:
        st.markdown("**Executive summary artifact**")
        st.markdown(executive_summary)
