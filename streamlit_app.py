#!/usr/bin/env python3
"""Streamlit Credit Risk Model Studio backed by the Flask API."""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st


DEFAULT_API_URL = os.getenv("CREDIT_RISK_API_URL", "http://127.0.0.1:5000")
REQUEST_TIMEOUT = 20
MODEL_OPTIONS = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
]
POLICY_FEATURES = {"grade", "sub_grade", "int_rate", "installment"}


@st.cache_data(ttl=30)
def fetch_json(api_url: str, path: str) -> dict[str, Any]:
    response = requests.get(
        f"{api_url.rstrip('/')}/{path.lstrip('/')}", timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=30)
def fetch_artifacts(api_url: str, output_dir: str) -> dict[str, Any]:
    response = requests.get(
        f"{api_url.rstrip('/')}/studio/artifacts",
        params={"output_dir": output_dir},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def fetch_json_uncached(api_url: str, path: str) -> dict[str, Any]:
    response = requests.get(
        f"{api_url.rstrip('/')}/{path.lstrip('/')}", timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    return response.json()


def post_json(api_url: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(
        f"{api_url.rstrip('/')}/{path.lstrip('/')}",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    if not response.ok:
        detail = response.text
        try:
            detail = response.json().get("error", detail)
        except ValueError:
            pass
        raise requests.HTTPError(
            f"{response.status_code} {response.reason}: {detail}",
            response=response,
        )
    return response.json()


def table(artifacts: dict[str, Any], name: str) -> pd.DataFrame:
    frame = pd.DataFrame(artifacts.get("tables", {}).get(name, []))
    if frame.empty:
        return frame
    for column in frame.columns:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.notna().sum() == frame[column].notna().sum():
            frame[column] = converted
    return frame


def clean_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    cleaned = frame.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.astype(object).where(pd.notna(cleaned), None)
    return cleaned.to_dict(orient="records")


def selectbox(
    label: str,
    options: list[str],
    default: Any,
    key: str,
    container: Any = st,
) -> str:
    clean_options = list(dict.fromkeys(str(option) for option in options if str(option)))
    if not clean_options:
        clean_options = [str(default)]
    default_text = str(default)
    index = clean_options.index(default_text) if default_text in clean_options else 0
    return container.selectbox(label, clean_options, index=index, key=key)


def metric_value(value: Any, suffix: str = "", precision: int = 3) -> str:
    if value in (None, ""):
        return "n/a"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{numeric:.{precision}f}{suffix}"


def percent_value(value: Any) -> str:
    if value in (None, ""):
        return "n/a"
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return str(value)


def expected_loss(probability: float, exposure: float, lgd: float) -> float:
    return float(probability) * float(exposure) * float(lgd)


st.set_page_config(page_title="Credit Risk Model Studio", layout="wide")

st.title("Credit Risk Model Studio")

with st.sidebar:
    st.header("Studio Control")
    api_url = st.text_input("Flask API URL", DEFAULT_API_URL)
    artifact_output_dir = st.text_input(
        "Artifact output dir",
        st.session_state.get("artifact_output_dir", "outputs"),
        help="Use `outputs` for the latest default run or a completed studio run folder.",
    )
    st.session_state["artifact_output_dir"] = artifact_output_dir
    refresh = st.button("Refresh artifacts")
    if refresh:
        fetch_json.clear()
        fetch_artifacts.clear()

try:
    metadata = fetch_json(api_url, "/metadata")
    artifacts = fetch_artifacts(api_url, artifact_output_dir)
except requests.RequestException as exc:
    st.error(f"Cannot reach Flask API at {api_url}. Start `python flask_app.py` first.")
    st.caption(str(exc))
    st.stop()

model = artifacts.get("model") or metadata["model"]
defaults = metadata.get("application_defaults", {})
options = metadata.get("categorical_options", {})
performance_df = table(artifacts, "model_performance")
registry_df = table(artifacts, "model_registry")
cv_df = table(artifacts, "cross_validation_summary")
threshold_df = table(artifacts, "threshold_analysis")
leakage_df = table(artifacts, "leakage_review")
feature_df = table(artifacts, "feature_registry")

available_models = (
    performance_df["model"].astype(str).tolist()
    if "model" in performance_df.columns
    else MODEL_OPTIONS
)

with st.sidebar:
    st.metric("Champion", model["name"])
    st.metric("Default Threshold", metric_value(model.get("threshold"), precision=2))
    if model.get("metrics", {}).get("roc_auc") is not None:
        st.metric("ROC AUC", metric_value(model["metrics"]["roc_auc"]))
    if model.get("metrics", {}).get("pr_auc_default") is not None:
        st.metric("PR AUC", metric_value(model["metrics"]["pr_auc_default"]))

tabs = st.tabs(
    [
        "Business",
        "Data & Leakage",
        "Train",
        "Validate",
        "Thresholds",
        "Registry",
        "Score",
    ]
)

with tabs[0]:
    st.subheader("Use case")
    st.write(
        "This studio frames credit risk modeling as an end-to-end ML workflow: "
        "audit the dataset, train challenger models, validate performance, select "
        "a champion, tune decision thresholds, and connect the score to expected "
        "loss and portfolio monitoring."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Decision", "Default risk")
    col2.metric("Audience", "ML / risk team")
    col3.metric("Models", str(len(available_models)))
    col4.metric("Artifact path", artifacts.get("output_dir", "outputs"))

    if performance_df.empty:
        st.info("No model performance artifact found yet.")
    else:
        best_row = performance_df.sort_values("pr_auc_default", ascending=False).iloc[0]
        col1, col2, col3 = st.columns(3)
        col1.metric("Best model", best_row["model"])
        col2.metric("Best PR AUC", metric_value(best_row["pr_auc_default"]))
        col3.metric("Best ROC AUC", metric_value(best_row["roc_auc"]))

        chart_df = performance_df.set_index("model")[
            ["roc_auc", "pr_auc_default", "recall_default"]
        ]
        st.bar_chart(chart_df)

    st.subheader("Portfolio narrative")
    st.markdown(
        """
- **ML problem:** binary classification for loan default risk.
- **Business decision:** approve, manually review, or reject based on probability of default.
- **Model governance:** compare champion/challenger models, inspect leakage, track registry artifacts, and document threshold choices.
- **Resume angle:** a full model-development workbench, not just a prediction form.
"""
    )

with tabs[1]:
    st.subheader("Data quality and leakage review")
    profile = artifacts.get("json", {}).get("dataset_profile", {})
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{int(profile.get('rows', 0)):,}" if profile else "n/a")
    col2.metric("Columns", f"{int(profile.get('columns', 0)):,}" if profile else "n/a")
    col3.metric(
        "Duplicate rows",
        f"{int(profile.get('duplicate_rows', 0)):,}" if profile else "n/a",
    )

    policy_features_present = sorted(set(feature_df.get("feature", [])) & POLICY_FEATURES)
    if policy_features_present:
        st.warning(
            "Policy/post-pricing features are present in the current artifact: "
            + ", ".join(policy_features_present)
            + ". Use `--drop-policy-features` for a pre-approval-safe run."
        )

    left, right = st.columns(2)
    with left:
        st.markdown("**Leakage decisions**")
        if leakage_df.empty:
            st.info("No leakage review artifact found.")
        else:
            st.dataframe(leakage_df, use_container_width=True, hide_index=True)
    with right:
        st.markdown("**Top missing-value fields**")
        missing_df = table(artifacts, "missing_values")
        if missing_df.empty:
            st.info("No missing-value artifact found.")
        else:
            st.dataframe(missing_df.head(15), use_container_width=True, hide_index=True)

    st.markdown("**Feature registry**")
    if feature_df.empty:
        st.info("No feature registry artifact found.")
    else:
        display_cols = [
            col
            for col in [
                "feature",
                "type",
                "source",
                "engineered",
                "selected",
                "business_interpretation",
            ]
            if col in feature_df.columns
        ]
        st.dataframe(feature_df[display_cols], use_container_width=True, hide_index=True)

with tabs[2]:
    st.subheader("Training launcher")
    st.write(
        "Launch reproducible pipeline runs from the UI. Quick runs are best for demos; "
        "tuned runs are better for final artifacts."
    )

    with st.form("training_form"):
        col1, col2, col3 = st.columns(3)
        run_mode = col1.selectbox(
            "Run profile",
            ["quick", "tuned_quick", "full", "tuned_full"],
            index=0,
            help="Quick runs use lighter settings. Tuned runs enable randomized search.",
        )
        cv_folds = col2.number_input("CV folds", min_value=2, max_value=10, value=5)
        tuning_iter = col3.number_input(
            "Tuning iterations", min_value=1, max_value=50, value=4
        )

        selected_models = st.multiselect(
            "Models",
            MODEL_OPTIONS,
            default=[
                "logistic_regression",
                "random_forest",
                "lightgbm",
            ],
        )

        col1, col2, col3, col4 = st.columns(4)
        drop_policy = col1.toggle("Pre-approval safe", value=True)
        skip_optional = col2.toggle("Skip optional GBMs", value=False)
        skip_cv = col3.toggle("Skip cross-validation", value=False)
        skip_shap = col4.toggle("Skip SHAP", value=True)

        sample_rows = st.number_input(
            "Optional row sample",
            min_value=0,
            max_value=500000,
            value=0,
            step=1000,
            help="Use 0 for the full dataset.",
        )

        submitted = st.form_submit_button("Start training run", type="primary")

    if submitted:
        payload = {
            "run_mode": run_mode,
            "models": selected_models,
            "drop_policy_features": drop_policy,
            "skip_optional_models": skip_optional,
            "skip_cross_validation": skip_cv,
            "skip_shap": skip_shap,
            "cv_folds": int(cv_folds),
            "tuning_iter": int(tuning_iter),
        }
        if sample_rows:
            payload["sample_rows"] = int(sample_rows)
        try:
            job = post_json(api_url, "/train", payload)
        except requests.RequestException as exc:
            st.error(f"Could not start training: {exc}")
        else:
            st.session_state["training_job_id"] = job["job_id"]
            st.success(f"Training job queued: {job['job_id']}")

    job_id = st.session_state.get("training_job_id")
    if job_id:
        st.markdown("**Latest training job**")
        try:
            job = fetch_json_uncached(api_url, f"/training-jobs/{job_id}")
        except requests.RequestException as exc:
            st.error(f"Could not fetch training job: {exc}")
        else:
            col1, col2, col3 = st.columns(3)
            col1.metric("Job ID", job["job_id"])
            col2.metric("Status", job["status"])
            col3.metric("Return code", job.get("returncode", "n/a"))
            st.code(" ".join(job.get("command", [])), language="powershell")
            if job.get("stdout"):
                st.text_area("stdout", job["stdout"], height=180)
            if job.get("stderr"):
                st.text_area("stderr", job["stderr"], height=180)
            if job["status"] in {"queued", "running"}:
                st.info("Training is still running. Refresh artifacts after it completes.")
                time.sleep(1)
                st.rerun()
            if job["status"] == "succeeded":
                if st.button("Inspect this run's artifacts"):
                    st.session_state["artifact_output_dir"] = job["output_dir"]
                    fetch_json.clear()
                    fetch_artifacts.clear()
                    st.rerun()

    st.subheader("Best hyperparameters")
    best_params = artifacts.get("json", {}).get("best_hyperparameters", {})
    if best_params:
        st.json(best_params, expanded=False)
    else:
        st.info("No hyperparameter search results found. Run a tuned profile to populate this.")

with tabs[3]:
    st.subheader("Model validation")
    if performance_df.empty:
        st.info("No validation artifacts found.")
    else:
        metric_cols = [
            col
            for col in [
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
            if col in performance_df.columns
        ]
        st.dataframe(
            performance_df[["model"] + metric_cols].sort_values(
                "pr_auc_default", ascending=False
            ),
            use_container_width=True,
            hide_index=True,
        )

        selected_metric = st.selectbox(
            "Compare metric",
            metric_cols,
            index=metric_cols.index("pr_auc_default")
            if "pr_auc_default" in metric_cols
            else 0,
        )
        st.bar_chart(performance_df.set_index("model")[selected_metric])

    st.markdown("**Cross-validation stability**")
    if cv_df.empty:
        st.info("No cross-validation summary found.")
    else:
        st.dataframe(cv_df, use_container_width=True, hide_index=True)
        chart_cols = [
            col for col in ["roc_auc_mean", "pr_auc_default_mean"] if col in cv_df.columns
        ]
        if chart_cols:
            st.bar_chart(cv_df.set_index("model")[chart_cols])

    st.markdown("**Calibration curve**")
    calibration_df = table(artifacts, "calibration_curve")
    if calibration_df.empty:
        st.info("No calibration artifact found.")
    else:
        st.line_chart(
            calibration_df.set_index("mean_predicted_probability")[
                "observed_default_rate"
            ]
        )

with tabs[4]:
    st.subheader("Threshold and business impact")
    if threshold_df.empty:
        st.info("No threshold analysis found.")
    else:
        selected_model = st.selectbox("Model", available_models, index=0)
        model_thresholds = threshold_df[threshold_df["model"].astype(str) == selected_model]
        if model_thresholds.empty:
            model_thresholds = threshold_df

        thresholds = sorted(model_thresholds["threshold"].astype(float).unique())
        selected_threshold = st.slider(
            "Decision threshold",
            min_value=float(min(thresholds)),
            max_value=float(max(thresholds)),
            value=float(model.get("threshold", thresholds[len(thresholds) // 2])),
            step=0.05,
        )
        nearest_idx = (
            model_thresholds["threshold"].astype(float).sub(selected_threshold).abs().idxmin()
        )
        threshold_row = model_thresholds.loc[nearest_idx]

        col1, col2, col3 = st.columns(3)
        col1.metric("Precision on defaults", percent_value(threshold_row["precision_default"]))
        col2.metric("Recall on defaults", percent_value(threshold_row["recall_default"]))
        col3.metric("F1 on defaults", metric_value(threshold_row["f1_default"]))

        curve = model_thresholds.set_index("threshold")[
            ["precision_default", "recall_default", "f1_default"]
        ]
        st.line_chart(curve)

    st.markdown("**Business simulation**")
    business_df = table(artifacts, "business_kpi_summary")
    if business_df.empty:
        business_df = table(artifacts, "business_simulation")
    if business_df.empty:
        st.info("No business simulation artifact found.")
    else:
        st.dataframe(business_df, use_container_width=True, hide_index=True)

with tabs[5]:
    st.subheader("Model registry")
    if registry_df.empty:
        st.info("No model registry found.")
    else:
        st.dataframe(registry_df, use_container_width=True, hide_index=True)

    champion_df = table(artifacts, "champion_challenger")
    if not champion_df.empty:
        st.markdown("**Champion / challenger rationale**")
        st.dataframe(champion_df, use_container_width=True, hide_index=True)

    reports = artifacts.get("reports", {})
    report_name = st.selectbox(
        "Report",
        [
            "executive_summary",
            "performance_report",
            "feature_selection_report",
            "champion_challenger_report",
            "optimal_threshold_report",
        ],
    )
    if reports.get(report_name):
        st.markdown(reports[report_name])
    else:
        st.info("Selected report is not available.")

with tabs[6]:
    st.subheader("Serve and score")
    score_model = st.selectbox(
        "Scoring model",
        available_models,
        index=available_models.index(model["name"])
        if model["name"] in available_models
        else 0,
    )
    score_mode = st.radio("Scoring mode", ["Single application", "Batch CSV"], horizontal=True)

    if score_mode == "Single application":
        col1, col2, col3 = st.columns(3)
        threshold = col1.slider(
            "Decision threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(model["threshold"]),
            step=0.01,
        )
        lgd = col2.slider("Loss given default", 0.10, 1.00, 0.60, 0.05)
        loan_amnt = col3.number_input(
            "Loan amount",
            min_value=500.0,
            max_value=100000.0,
            value=float(defaults.get("loan_amnt", 10000.0)),
            step=500.0,
        )

        with st.form("single_score_form"):
            col1, col2, col3, col4 = st.columns(4)
            term_months = col1.selectbox("Term", [36, 60], index=0)
            annual_inc = col2.number_input(
                "Annual income",
                min_value=0.0,
                value=float(defaults.get("annual_inc", 117000.0)),
                step=1000.0,
            )
            dti = col3.number_input(
                "DTI (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(defaults.get("dti", 26.24)),
                step=0.1,
            )
            credit_history_years = col4.number_input(
                "Credit history years",
                min_value=0.0,
                max_value=80.0,
                value=float(defaults.get("credit_history_years", 24.58)),
                step=0.25,
            )

            col1, col2, col3, col4 = st.columns(4)
            open_acc = col1.number_input("Open accounts", min_value=0, value=16)
            total_acc = col2.number_input("Total accounts", min_value=0, value=25)
            revol_bal = col3.number_input(
                "Revolving balance", min_value=0.0, value=36369.0, step=500.0
            )
            revol_util = col4.number_input(
                "Revolving utilization (%)",
                min_value=0.0,
                max_value=200.0,
                value=41.8,
                step=0.1,
            )

            col1, col2, col3, col4 = st.columns(4)
            pub_rec = col1.number_input("Public records", min_value=0, value=0)
            mort_acc = col2.number_input("Mortgage accounts", min_value=0, value=0)
            pub_rec_bankruptcies = col3.number_input(
                "Bankruptcies", min_value=0, value=0
            )
            emp_length_years = col4.number_input(
                "Employment length", min_value=0.0, value=10.0, step=0.5
            )

            col1, col2, col3, col4 = st.columns(4)
            purpose = selectbox(
                "Purpose",
                options.get("purpose", ["debt_consolidation", "credit_card", "other"]),
                defaults.get("purpose", "debt_consolidation"),
                "score_purpose",
                col1,
            )
            home_ownership = selectbox(
                "Home ownership",
                options.get("home_ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"]),
                defaults.get("home_ownership", "RENT"),
                "score_home",
                col2,
            )
            verification_status = selectbox(
                "Verification",
                options.get(
                    "verification_status",
                    ["Not Verified", "Source Verified", "Verified"],
                ),
                defaults.get("verification_status", "Not Verified"),
                "score_verification",
                col3,
            )
            address_state = selectbox(
                "State",
                options.get("address_state", ["CA", "NY", "TX"]),
                defaults.get("address_state", "OK"),
                "score_state",
                col4,
            )

            score = st.form_submit_button("Score", type="primary")

        if score:
            application = {
                "loan_amnt": loan_amnt,
                "term_months": term_months,
                "annual_inc": annual_inc,
                "dti": dti,
                "open_acc": open_acc,
                "pub_rec": pub_rec,
                "revol_bal": revol_bal,
                "revol_util": revol_util,
                "total_acc": total_acc,
                "mort_acc": mort_acc,
                "pub_rec_bankruptcies": pub_rec_bankruptcies,
                "credit_history_years": credit_history_years,
                "emp_length_years": emp_length_years,
                "purpose": purpose,
                "home_ownership": home_ownership,
                "verification_status": verification_status,
                "address_state": address_state,
                "initial_list_status": defaults.get("initial_list_status", "w"),
                "application_type": defaults.get("application_type", "INDIVIDUAL"),
                "zip3": defaults.get("zip3", "226"),
            }
            try:
                result = post_json(
                    api_url,
                    "/predict",
                    {
                        "application": application,
                        "threshold": threshold,
                        "model_name": score_model,
                        "output_dir": artifact_output_dir,
                    },
                )
            except requests.RequestException as exc:
                st.error(f"Prediction failed: {exc}")
            else:
                prediction = result["predictions"][0]
                probability = float(prediction["default_probability"])
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Default probability", f"{probability:.1%}")
                col2.metric("Decision", prediction["decision"])
                col3.metric("Risk band", prediction["risk_band"].title())
                col4.metric("Expected loss", f"${expected_loss(probability, loan_amnt, lgd):,.0f}")
    else:
        uploaded_file = st.file_uploader("CSV file", type=["csv"])
        input_type = st.radio("Input schema", ["application", "features"], horizontal=True)
        batch_threshold = st.slider("Batch threshold", 0.0, 1.0, float(model["threshold"]), 0.01)
        if uploaded_file is not None:
            batch_frame = pd.read_csv(
                uploaded_file, dtype={"zip3": "string", "zip_code": "string"}
            )
            st.dataframe(batch_frame.head(20), use_container_width=True)
            if st.button("Score batch", type="primary"):
                key = "applications" if input_type == "application" else "records"
                try:
                    result = post_json(
                        api_url,
                        "/predict",
                        {
                            key: clean_records(batch_frame),
                            "input_type": input_type,
                            "threshold": batch_threshold,
                            "model_name": score_model,
                            "output_dir": artifact_output_dir,
                        },
                    )
                except requests.RequestException as exc:
                    st.error(f"Batch scoring failed: {exc}")
                else:
                    prediction_frame = pd.DataFrame(result["predictions"])
                    output_frame = pd.concat(
                        [batch_frame.reset_index(drop=True), prediction_frame],
                        axis=1,
                    )
                    st.dataframe(output_frame, use_container_width=True)
