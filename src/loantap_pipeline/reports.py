"""Reporting, artifact generation, and model persistence."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Dict

import platform
import sys

from loantap_pipeline.data import (
    feature_source_and_description,
    leakage_review,
)
from loantap_pipeline.dependencies import np, package_versions, pd
from loantap_pipeline.modeling import evaluate_model
from loantap_pipeline.utils import (
    file_sha256,
    markdown_table,
    public_path,
    recommendation_for_pd,
    risk_grade_for_probability,
    safe_percent,
    stringify_param,
    to_jsonable,
)


def write_data_audit_artifacts(
    dirs: Dict[str, Path],
    raw_df: Any,
    raw_profile: Dict[str, Any],
) -> None:
    profile = {
        "row_count": raw_profile["rows"],
        "column_count": raw_profile["columns"],
        "memory_usage": raw_profile["memory_usage_bytes"],
        "duplicate_count": raw_profile["duplicate_rows"],
        "target_distribution": raw_profile["target_counts"].to_dict(),
        "target_distribution_percent": raw_profile["target_percent"].to_dict(),
    }
    (dirs["reports"] / "dataset_profile.json").write_text(
        json.dumps(to_jsonable(profile), indent=2), encoding="utf-8"
    )

    missing = raw_profile["missing"].reset_index().rename(columns={"index": "feature"})
    missing.to_csv(dirs["reports"] / "missing_values.csv", index=False)

    cardinality = (
        raw_profile["object_cardinality"]
        .rename("unique_values")
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    cardinality.to_csv(dirs["reports"] / "cardinality_report.csv", index=False)

    numeric_df = raw_df.select_dtypes(include="number")
    if numeric_df.shape[1] > 0:
        numeric_df.corr().to_csv(dirs["reports"] / "correlation_matrix.csv")
    else:
        pd.DataFrame().to_csv(dirs["reports"] / "correlation_matrix.csv")
    raw_profile["high_correlations"].to_csv(
        dirs["reports"] / "high_correlation_pairs.csv", index=False
    )


def write_feature_importance_report(
    dirs: Dict[str, Path],
    importance_tables: Dict[str, Any],
    best_model_name: str,
) -> None:
    best_table = importance_tables.get(best_model_name, pd.DataFrame())
    lines = [
        "# Feature Importance Report",
        "",
        f"Primary explanation view for champion model: `{best_model_name}`.",
        "",
        "## Top 20 Champion Features",
        "",
        markdown_table(best_table.head(20), max_rows=20, float_digits=5),
        "",
        "## Business Interpretation",
        "",
        "- Higher loan burden, payment burden, utilization, and weaker grade/sub-grade signals usually indicate higher default risk.",
        "- Credit history depth, account history, and lower stress indicators generally support lower risk.",
        "- Treat geography and ZIP-derived fields as portfolio analytics signals and review them carefully for governance/fairness before production use.",
        "",
        "## All Model Importance Tables",
        "",
    ]
    for model_name, table in importance_tables.items():
        lines.extend(
            [
                f"### {model_name}",
                "",
                markdown_table(table.head(15), max_rows=15, float_digits=5),
                "",
            ]
        )
    (dirs["reports"] / "feature_importance_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_feature_selection_artifacts(
    dirs: Dict[str, Path],
    deps: Dict[str, Any],
    X: Any,
    y: Any,
    metadata: Dict[str, Any],
    args: Any,
) -> Dict[str, Any]:
    from loantap_pipeline.data import mutual_information_table, vif_table

    mi = mutual_information_table(deps, X, y, args)
    vif = vif_table(X, max_rows=10000 if args.quick else 50000)
    leakage = leakage_review(metadata)

    mi.to_csv(dirs["feature_importance"] / "mutual_information.csv", index=False)
    vif.to_csv(dirs["feature_importance"] / "vif_analysis.csv", index=False)
    leakage.to_csv(dirs["reports"] / "leakage_review.csv", index=False)

    lines = [
        "# Feature Selection Report",
        "",
        "## Mutual Information",
        "",
        "Higher values indicate stronger univariate dependency with charged-off risk.",
        "",
        markdown_table(mi, max_rows=30, float_digits=6),
        "",
        "## VIF Analysis",
        "",
        "VIF is computed on numeric engineered features after median imputation. Values above 5-10 deserve review for linear models.",
        "",
        markdown_table(vif, max_rows=30, float_digits=3),
        "",
        "## Leakage Review",
        "",
        markdown_table(leakage, max_rows=30, float_digits=3),
        "",
    ]
    (dirs["reports"] / "feature_selection_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return {"mutual_information": mi, "vif": vif, "leakage": leakage}


def write_feature_registry_and_dictionary(
    dirs: Dict[str, Path],
    X: Any,
    metadata: Dict[str, Any],
    feature_selection: Dict[str, Any],
) -> Any:
    mi_map = (
        feature_selection["mutual_information"]
        .set_index("feature")["mutual_information"]
        .to_dict()
    )
    vif_map = feature_selection["vif"].set_index("feature")["vif"].to_dict()
    rows = []
    for feature in X.columns:
        source, engineered, description = feature_source_and_description(feature)
        feature_type = (
            "numeric"
            if feature in metadata["numeric_features"]
            else "categorical"
            if feature in metadata["categorical_features"]
            else "unknown"
        )
        rows.append(
            {
                "feature": feature,
                "type": feature_type,
                "source": source,
                "engineered": engineered,
                "missing": int(X[feature].isna().sum()),
                "missing_percentage": float(X[feature].isna().mean() * 100),
                "mutual_information": mi_map.get(feature, np.nan),
                "vif": vif_map.get(feature, np.nan),
                "selected": True,
                "business_interpretation": description,
            }
        )
    registry = pd.DataFrame(rows)
    registry.to_csv(dirs["metrics"] / "feature_registry.csv", index=False)
    registry.to_csv(dirs["feature_importance"] / "feature_registry.csv", index=False)

    lines = [
        "# Data Dictionary",
        "",
        "This dictionary documents raw and engineered variables used by the credit risk pipeline.",
        "",
        "## Model Features",
        "",
        markdown_table(
            registry[
                [
                    "feature",
                    "type",
                    "source",
                    "engineered",
                    "missing_percentage",
                    "business_interpretation",
                ]
            ],
            max_rows=len(registry),
            float_digits=3,
        ),
        "",
        "## Removed or Transformed Fields",
        "",
        markdown_table(leakage_review(metadata), max_rows=40, float_digits=3),
        "",
    ]
    (dirs["reports"] / "data_dictionary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return registry


def write_report(
    output_path: Path,
    input_path: Path,
    raw_profile: Dict[str, Any],
    feature_profile: Dict[str, Any],
    metadata: Dict[str, Any],
    metrics_df: Any,
    results: Dict[str, Dict[str, Any]],
    importance_tables: Dict[str, Any],
    best_model_name: str,
) -> None:
    default_count = int(raw_profile["target_counts"].get("Charged Off", 0))
    fully_paid_count = int(raw_profile["target_counts"].get("Fully Paid", 0))
    total_target = default_count + fully_paid_count

    lines = [
        "# LoanTap Credit Risk ML Report",
        "",
        f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Input file: `{public_path(input_path)}`",
        "",
        "## Executive observations",
        "",
        (
            f"- The raw dataset has {raw_profile['rows']:,} rows and "
            f"{raw_profile['columns']:,} columns."
        ),
        (
            f"- Target mix is imbalanced: {default_count:,} Charged Off "
            f"({safe_percent(default_count, total_target):.2f}%) vs "
            f"{fully_paid_count:,} Fully Paid "
            f"({safe_percent(fully_paid_count, total_target):.2f}%). "
            "Accuracy alone is therefore not a reliable model-quality measure."
        ),
        (
            "- The main missing fields are listed below. The pipeline imputes "
            "numeric fields with training medians and categorical fields with "
            "training modes."
        ),
        (
            "- `loan_amnt` and `installment` are usually highly correlated. "
            "Logistic regression can become unstable when both are kept; tree "
            "models are less sensitive."
        ),
        (
            "- `emp_title`, `title`, and raw `address` are dropped as raw fields "
            "because they are noisy/high-cardinality. The script keeps structured "
            "address signals as `address_state` and `zip3`."
        ),
        (
            "- Credit history is calculated at loan issue date, not from today's "
            "date. This keeps the feature reproducible and avoids time drift."
        ),
        (
            "- Grade, sub-grade, interest rate, and installment may be policy or "
            "post-underwriting features. Use `--drop-policy-features` if the "
            "model must score applications before those values are assigned."
        ),
        "",
        "## Raw data profile",
        "",
        "### Missing values",
        "",
        markdown_table(raw_profile["missing"], max_rows=15, float_digits=3),
        "",
        "### High numeric correlations",
        "",
        markdown_table(raw_profile["high_correlations"], max_rows=20, float_digits=4),
        "",
        "### High-cardinality object columns",
        "",
        markdown_table(raw_profile["object_cardinality"].to_frame("unique_values"), 15),
        "",
        "## Cleaning and transformation",
        "",
        f"- Rows after duplicate removal and target filtering: {metadata['rows_after_target_filter']:,}.",
        f"- Numeric features used: {len(metadata['numeric_features'])}.",
        f"- Categorical features used: {len(metadata['categorical_features'])}.",
        "- Train/test split is stratified by the target.",
        "- Logistic regression preprocessing: median imputation, train-only quantile clipping, scaling, and one-hot encoding.",
        "- Tree preprocessing: median/mode imputation and one-hot encoding, without scaling.",
        "",
        "### Engineered feature missingness",
        "",
        markdown_table(feature_profile["missing"], max_rows=15, float_digits=3),
        "",
        "## Model results",
        "",
        markdown_table(metrics_df, max_rows=20, float_digits=4),
        "",
        (
            f"Best model by default-class PR AUC: `{best_model_name}`. "
            "For credit risk, compare precision and recall for Charged Off loans "
            "before choosing a production threshold."
        ),
        "",
        "## Confusion matrices at threshold 0.50",
        "",
    ]

    for name, result in results.items():
        cm = result["confusion_matrix"]
        cm_table = pd.DataFrame(
            cm,
            index=["Actual Fully Paid", "Actual Charged Off"],
            columns=["Pred Fully Paid", "Pred Charged Off"],
        )
        lines.extend(
            [
                f"### {name}",
                "",
                markdown_table(cm_table),
                "",
            ]
        )

    lines.extend(
        [
            "## Threshold review for best model",
            "",
            markdown_table(results[best_model_name]["thresholds"], max_rows=20, float_digits=4),
            "",
            "## Top model drivers",
            "",
        ]
    )

    for name, table in importance_tables.items():
        lines.extend(
            [
                f"### {name}",
                "",
                markdown_table(table, max_rows=15, float_digits=5),
                "",
            ]
        )

    lines.extend(
        [
            "## Recommended improvements",
            "",
            "- Select the operating threshold using business cost: false approvals of bad loans usually cost more than false declines.",
            "- Validate with a time-based split by `issue_d` before production; random splits can overstate generalization.",
            "- Calibrate probabilities with `CalibratedClassifierCV` if the score will be interpreted as probability of default.",
            "- Compare a policy-feature-free model with the default model to understand whether grade/rate information is leaking underwriting decisions.",
            "- Consider text/NLP features from `title` or normalized job groups from `emp_title` only after establishing a strong baseline.",
            "- Add fairness and stability checks across geography, term, home ownership, and income bands before deployment.",
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_performance_report(
    dirs: Dict[str, Path],
    metrics_df: Any,
    results: Dict[str, Dict[str, Any]],
    best_model_name: str,
    metadata: Dict[str, Any],
) -> None:
    lines = [
        "# Performance Report",
        "",
        "## Model Comparison",
        "",
        markdown_table(metrics_df, max_rows=20, float_digits=4),
        "",
        f"Recommended model by default-class PR AUC: `{best_model_name}`.",
        "",
        "## Business Interpretation",
        "",
        "- Accuracy is secondary because charged-off loans are the minority class.",
        "- PR AUC, recall for Charged Off, precision for Charged Off, Brier score, and threshold economics should drive model selection.",
        "- A model with high recall but low precision can be useful for manual review, while a stricter threshold is better for automatic rejection.",
        "",
        "## Strengths and Weaknesses",
        "",
    ]
    for _, row in metrics_df.iterrows():
        lines.extend(
            [
                f"### {row['model']}",
                "",
                (
                    f"- Strength: ROC AUC {row['roc_auc']:.4f}, PR AUC "
                    f"{row['pr_auc_default']:.4f}, balanced accuracy "
                    f"{row['balanced_accuracy']:.4f}."
                ),
                (
                    f"- Weakness: default recall {row['recall_default']:.4f} "
                    f"and precision {row['precision_default']:.4f} should be "
                    "reviewed against business loss tolerance."
                ),
                "",
            ]
        )
    if metadata.get("skipped_models"):
        lines.extend(
            [
                "## Skipped Models",
                "",
                markdown_table(pd.DataFrame({"model": metadata["skipped_models"]})),
                "",
            ]
        )
    (dirs["reports"] / "performance_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_threshold_report(
    dirs: Dict[str, Path],
    threshold_df: Any,
    best_model_name: str,
    args: Any,
) -> float:
    threshold_df.to_csv(dirs["thresholds"] / "threshold_analysis.csv", index=False)
    ranked = threshold_df.sort_values(
        ["f1_default", "recall_default", "precision_default"], ascending=False
    )
    best_threshold = float(ranked.iloc[0]["threshold"])

    lines = [
        "# Optimal Threshold Report",
        "",
        f"Model reviewed: `{best_model_name}`",
        f"Best F1 threshold in this grid: `{best_threshold:.2f}`",
        "",
        "## Threshold Grid",
        "",
        markdown_table(threshold_df, max_rows=40, float_digits=4),
        "",
        "## Business Recommendation",
        "",
        f"- Approve: PD below {args.manual_review_lower:.2f}.",
        f"- Manual Review: PD from {args.manual_review_lower:.2f} to below {args.reject_threshold:.2f}.",
        f"- Reject: PD at or above {args.reject_threshold:.2f}.",
        "",
    ]
    (dirs["reports"] / "optimal_threshold_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return best_threshold


def write_calibration_artifacts(
    dirs: Dict[str, Path],
    deps: Dict[str, Any],
    y_test: Any,
    proba: Any,
    best_model_name: str,
) -> None:
    fraction_pos, mean_pred = deps["calibration_curve"](
        y_test, proba, n_bins=10, strategy="quantile"
    )
    cal_df = pd.DataFrame(
        {
            "mean_predicted_probability": mean_pred,
            "observed_default_rate": fraction_pos,
        }
    )
    cal_df.to_csv(dirs["metrics"] / "calibration_curve.csv", index=False)
    brier = deps["brier_score_loss"](y_test, proba)

    if importlib.util.find_spec("matplotlib") is not None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
        ax.plot(mean_pred, fraction_pos, marker="o", label=best_model_name)
        ax.set_xlabel("Mean predicted PD")
        ax.set_ylabel("Observed default rate")
        ax.set_title("Reliability Diagram")
        ax.legend()
        fig.tight_layout()
        fig.savefig(dirs["plots"] / "calibration_curve.png", dpi=160)
        plt.close(fig)

    lines = [
        "# Calibration Report",
        "",
        f"Model: `{best_model_name}`",
        f"Brier score: `{brier:.6f}`",
        "",
        "Lower Brier score indicates better probability calibration.",
        "",
        markdown_table(cal_df, max_rows=20, float_digits=5),
        "",
    ]
    (dirs["reports"] / "calibration_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_risk_scorecard(
    dirs: Dict[str, Path],
    args: Any,
) -> Any:
    bounds = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 1.00]
    grades = ["A", "B", "C", "D", "E", "F"]
    rows = []
    for lower, upper, grade in zip(bounds[:-1], bounds[1:], grades):
        midpoint = (lower + upper) / 2
        rows.append(
            {
                "probability_lower": lower,
                "probability_upper": upper,
                "risk_grade": grade,
                "recommendation": recommendation_for_pd(
                    midpoint, args.manual_review_lower, args.reject_threshold
                ),
            }
        )
    scorecard = pd.DataFrame(rows)
    scorecard.to_csv(dirs["metrics"] / "risk_scorecard.csv", index=False)
    return scorecard


def write_business_simulation(
    dirs: Dict[str, Path],
    y_test: Any,
    proba: Any,
    args: Any,
) -> Any:
    def approved_stats(mask: Any, scenario: str) -> Dict[str, Any]:
        approved_y = y_test[mask]
        return {
            "scenario": scenario,
            "approved_count": int(mask.sum()),
            "approval_rate": float(mask.mean()),
            "default_rate_among_approved": float(approved_y.mean()) if len(approved_y) else np.nan,
        }

    approve_all = np.ones(len(y_test), dtype=bool)
    reject_15 = proba <= 0.15
    reject_25 = proba <= 0.25
    approve_band = proba < args.manual_review_lower
    manual_band = (proba >= args.manual_review_lower) & (proba < args.reject_threshold)
    reject_band = proba >= args.reject_threshold

    rows = [
        approved_stats(approve_all, "Approve everyone"),
        approved_stats(reject_15, "Reject >15% PD"),
        approved_stats(reject_25, "Reject >25% PD"),
        approved_stats(approve_band, "Three-way: approve band"),
        {
            "scenario": "Three-way: manual review band",
            "approved_count": int(manual_band.sum()),
            "approval_rate": float(manual_band.mean()),
            "default_rate_among_approved": float(y_test[manual_band].mean()) if manual_band.sum() else np.nan,
        },
        {
            "scenario": "Three-way: reject band",
            "approved_count": int(reject_band.sum()),
            "approval_rate": float(reject_band.mean()),
            "default_rate_among_approved": float(y_test[reject_band].mean()) if reject_band.sum() else np.nan,
        },
    ]
    simulation = pd.DataFrame(rows)
    simulation.to_csv(dirs["metrics"] / "business_simulation.csv", index=False)

    lines = [
        "# Business Simulation Report",
        "",
        markdown_table(simulation, max_rows=20, float_digits=4),
        "",
        "Portfolio quality improves when higher-PD applications are routed to manual review or rejection, but approval rate declines. Final cutoffs should be selected with expected loss and customer acquisition goals.",
        "",
    ]
    (dirs["reports"] / "business_simulation_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return simulation


def write_business_kpi_summary(
    dirs: Dict[str, Path],
    y_test: Any,
    proba: Any,
    args: Any,
) -> Any:
    scenarios = [
        ("Approve everyone", 1.01),
        ("Reject >15% PD", 0.15),
        ("Reject >25% PD", 0.25),
        ("Reject configured reject threshold", args.reject_threshold),
    ]
    base_default_count = int(y_test.sum())
    base_good_count = int((y_test == 0).sum())
    rows = []
    for scenario, cutoff in scenarios:
        approved = np.ones(len(y_test), dtype=bool) if cutoff > 1 else proba <= cutoff
        rejected = ~approved
        approved_y = y_test[approved]
        rejected_y = y_test[rejected]
        rows.append(
            {
                "scenario": scenario,
                "approval_rate": float(approved.mean()),
                "rejection_rate": float(rejected.mean()),
                "expected_default_rate": float(approved_y.mean()) if len(approved_y) else np.nan,
                "good_loans_rejected": int((rejected_y == 0).sum()),
                "bad_loans_avoided": int((rejected_y == 1).sum()),
                "good_loans_rejected_rate": float((rejected_y == 0).sum() / base_good_count) if base_good_count else np.nan,
                "bad_loans_avoided_rate": float((rejected_y == 1).sum() / base_default_count) if base_default_count else np.nan,
                "approved_count": int(approved.sum()),
                "rejected_count": int(rejected.sum()),
            }
        )
    kpi = pd.DataFrame(rows)
    kpi.to_csv(dirs["metrics"] / "business_kpi_summary.csv", index=False)
    return kpi


def write_probability_analysis(
    dirs: Dict[str, Path],
    y_test: Any,
    proba: Any,
    args: Any,
) -> Any:
    bins = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.40, 0.60, 0.80, 1.0]
    labels = [
        "0-5%",
        "5-10%",
        "10-15%",
        "15-20%",
        "20-25%",
        "25-40%",
        "40-60%",
        "60-80%",
        "80-100%",
    ]
    frame = pd.DataFrame({"default_flag": y_test.to_numpy(), "pd": proba})
    frame["pd_band"] = pd.cut(frame["pd"], bins=bins, labels=labels, include_lowest=True)
    frame["risk_grade"] = frame["pd"].apply(risk_grade_for_probability)
    frame["recommendation"] = frame["pd"].apply(
        lambda value: recommendation_for_pd(
            value, args.manual_review_lower, args.reject_threshold
        )
    )
    distribution = (
        frame.groupby(["pd_band", "risk_grade", "recommendation"], observed=False)
        .agg(
            loans=("default_flag", "size"),
            portfolio_share=("default_flag", lambda s: len(s) / len(frame)),
            observed_default_rate=("default_flag", "mean"),
            avg_predicted_pd=("pd", "mean"),
        )
        .reset_index()
    )
    distribution = distribution[distribution["loans"] > 0]
    distribution.to_csv(dirs["metrics"] / "probability_distribution.csv", index=False)

    lines = [
        "# Probability Analysis",
        "",
        "This report shows the portfolio composition by predicted probability of default.",
        "",
        markdown_table(distribution, max_rows=40, float_digits=4),
        "",
    ]
    (dirs["reports"] / "probability_analysis.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return distribution


def segment_default_rate(df: Any, segment_col: str, label: str) -> Any:
    grouped = (
        df.groupby(segment_col, dropna=False)
        .agg(
            loan_count=("default_flag", "size"),
            default_rate=("default_flag", "mean"),
            avg_loan_amnt=("loan_amnt", "mean"),
        )
        .reset_index()
        .rename(columns={segment_col: "segment"})
    )
    grouped.insert(0, "segment_type", label)
    return grouped.sort_values(["segment_type", "default_rate"], ascending=[True, False])


def write_portfolio_analytics(
    dirs: Dict[str, Path],
    metadata: Dict[str, Any],
) -> Any:
    df = metadata["analysis_frame"].copy()
    df["income_band"] = pd.qcut(
        df["annual_inc"].rank(method="first"),
        q=5,
        labels=["Very Low", "Low", "Middle", "High", "Very High"],
    )
    df["dti_band"] = pd.cut(
        df["dti"],
        bins=[-np.inf, 10, 20, 30, 40, np.inf],
        labels=["<=10", "10-20", "20-30", "30-40", ">40"],
    )
    segments = [
        ("grade", "Grade"),
        ("sub_grade", "Sub Grade"),
        ("purpose", "Purpose"),
        ("address_state", "State"),
        ("home_ownership", "Home Ownership"),
        ("income_band", "Income Band"),
        ("dti_band", "DTI Band"),
    ]
    analytics = pd.concat(
        [segment_default_rate(df, col, label) for col, label in segments],
        ignore_index=True,
    )
    analytics.to_csv(dirs["metrics"] / "portfolio_analytics.csv", index=False)

    if importlib.util.find_spec("matplotlib") is not None:
        import matplotlib.pyplot as plt

        for segment_type in analytics["segment_type"].unique():
            plot_df = analytics[analytics["segment_type"] == segment_type].head(15)
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.bar(plot_df["segment"].astype(str), plot_df["default_rate"])
            ax.set_title(f"Default Rate by {segment_type}")
            ax.set_ylabel("Default Rate")
            ax.tick_params(axis="x", labelrotation=45)
            fig.tight_layout()
            filename = segment_type.lower().replace(" ", "_")
            fig.savefig(dirs["plots"] / f"default_rate_by_{filename}.png", dpi=160)
            plt.close(fig)

    lines = [
        "# Portfolio Analytics Report",
        "",
        "Default rate by major portfolio segment.",
        "",
        markdown_table(analytics, max_rows=60, float_digits=4),
        "",
    ]
    (dirs["reports"] / "portfolio_analytics_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return analytics


def write_champion_challenger_report(
    dirs: Dict[str, Path],
    metrics_df: Any,
    cv_summary: Any,
    best_model_name: str,
    metadata: Dict[str, Any],
) -> None:
    model_notes = {
        "logistic_regression": ("High", "Low", "Strong baseline; easiest to explain and deploy."),
        "decision_tree": ("Medium", "Low", "Readable nonlinear baseline but can be unstable."),
        "random_forest": ("Medium", "Medium", "Robust ensemble with moderate explainability."),
        "xgboost": ("Medium", "Medium-High", "Often strong performance; requires careful monitoring."),
        "lightgbm": ("Medium", "Medium", "Fast gradient boosting challenger."),
        "catboost": ("Medium", "Medium", "Strong categorical handling; useful challenger for mixed feature sets."),
    }
    rows = []
    for _, row in metrics_df.iterrows():
        explainability, complexity, note = model_notes.get(
            row["model"], ("Medium", "Medium", "Candidate model.")
        )
        rows.append(
            {
                "model": row["model"],
                "role": "Champion" if row["model"] == best_model_name else "Challenger",
                "pr_auc_default": row["pr_auc_default"],
                "roc_auc": row["roc_auc"],
                "brier_score": row["brier_score"],
                "explainability": explainability,
                "deployment_complexity": complexity,
                "rationale": note,
            }
        )
    challenger = pd.DataFrame(rows)
    challenger.to_csv(dirs["metrics"] / "champion_challenger.csv", index=False)

    lines = [
        "# Champion-Challenger Framework",
        "",
        f"Champion model: `{best_model_name}`",
        "",
        "Selection considers default-class PR AUC, ROC AUC, calibration/Brier score, explainability, complexity, and deployment cost.",
        "",
        markdown_table(challenger, max_rows=20, float_digits=4),
        "",
    ]
    if cv_summary is not None and len(cv_summary) > 0:
        lines.extend(
            [
                "## Cross-Validation Summary",
                "",
                markdown_table(cv_summary, max_rows=20, float_digits=4),
                "",
            ]
        )
    if metadata.get("skipped_models"):
        lines.extend(
            [
                "## Skipped Optional Models",
                "",
                markdown_table(pd.DataFrame({"model": metadata["skipped_models"]})),
                "",
            ]
        )
    (dirs["reports"] / "champion_challenger.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_time_stability_report(
    dirs: Dict[str, Path],
    deps: Dict[str, Any],
    best_model: Any,
    best_model_name: str,
    X: Any,
    y: Any,
    issue_date: Any,
    random_metrics: Dict[str, Any],
) -> None:
    valid = issue_date.notna()
    if valid.sum() < 100:
        text = "# Stability Report\n\nNot enough valid `issue_d` values for a time split.\n"
        (dirs["reports"] / "stability_report.md").write_text(text, encoding="utf-8")
        return

    ordered_idx = issue_date[valid].sort_values().index
    split_pos = int(len(ordered_idx) * 0.8)
    train_idx = ordered_idx[:split_pos]
    test_idx = ordered_idx[split_pos:]

    model = deps["clone"](best_model)
    try:
        result = evaluate_model(
            f"{best_model_name}_time_split",
            model,
            deps,
            X.loc[train_idx],
            X.loc[test_idx],
            y.loc[train_idx],
            y.loc[test_idx],
            [0.5],
        )
        stability = pd.DataFrame(
            [
                {
                    "split": "random",
                    "roc_auc": random_metrics.get("roc_auc"),
                    "pr_auc_default": random_metrics.get("pr_auc_default"),
                    "balanced_accuracy": random_metrics.get("balanced_accuracy"),
                    "recall_default": random_metrics.get("recall_default"),
                    "brier_score": random_metrics.get("brier_score"),
                },
                {
                    "split": "time",
                    "roc_auc": result["metrics"].get("roc_auc"),
                    "pr_auc_default": result["metrics"].get("pr_auc_default"),
                    "balanced_accuracy": result["metrics"].get("balanced_accuracy"),
                    "recall_default": result["metrics"].get("recall_default"),
                    "brier_score": result["metrics"].get("brier_score"),
                },
            ]
        )
        stability.to_csv(dirs["metrics"] / "stability_comparison.csv", index=False)
        stability.to_csv(dirs["metrics"] / "time_split_performance.csv", index=False)
        lines = [
            "# Stability Report",
            "",
            "Training uses older loans and testing uses newer loans. Large drops versus random split indicate temporal drift risk.",
            "",
            markdown_table(stability, max_rows=10, float_digits=4),
            "",
        ]
    except Exception as exc:
        lines = [
            "# Stability Report",
            "",
            f"Time-split evaluation failed: `{exc}`",
            "",
        ]
    (dirs["reports"] / "stability_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_model_registry(
    dirs: Dict[str, Path],
    input_path: Path,
    metrics_df: Any,
    best_threshold: float,
    best_model_name: str,
) -> None:
    dataset_version = file_sha256(input_path)[:16]
    rows = []
    for _, row in metrics_df.iterrows():
        rows.append(
            {
                "model_name": row["model"],
                "version": "1.0",
                "training_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
                "dataset_version": dataset_version,
                "roc_auc": row["roc_auc"],
                "pr_auc": row["pr_auc_default"],
                "best_threshold": best_threshold if row["model"] == best_model_name else np.nan,
                "status": "recommended" if row["model"] == best_model_name else "candidate",
            }
        )
    pd.DataFrame(rows).to_csv(dirs["metrics"] / "model_registry.csv", index=False)


def write_run_metadata(
    dirs: Dict[str, Path],
    input_path: Path,
    args: Any,
    X: Any,
    y: Any,
    models: Dict[str, Any],
    best_model_name: str,
) -> None:
    cli_args = vars(args).copy()
    for key in ["input", "output_dir"]:
        if cli_args.get(key) is not None:
            cli_args[key] = public_path(cli_args[key])

    metadata = {
        "run_timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": package_versions(
            [
                "pandas",
                "numpy",
                "scikit-learn",
                "matplotlib",
                "joblib",
                "xgboost",
                "lightgbm",
                "catboost",
                "shap",
            ]
        ),
        "dataset_path": public_path(input_path),
        "dataset_hash_sha256": file_sha256(input_path),
        "random_seed": args.random_state,
        "row_count_after_cleaning": int(len(X)),
        "feature_count": int(X.shape[1]),
        "target_default_rate": float(y.mean()),
        "models_trained": list(models.keys()),
        "champion_model": best_model_name,
        "cli_args": cli_args,
    }
    (dirs["reports"] / "run_metadata.json").write_text(
        json.dumps(to_jsonable(metadata), indent=2), encoding="utf-8"
    )
    (dirs["metrics"] / "run_metadata.json").write_text(
        json.dumps(to_jsonable(metadata), indent=2), encoding="utf-8"
    )


def write_model_metadata(
    dirs: Dict[str, Path],
    results: Dict[str, Dict[str, Any]],
    X: Any,
    best_hyperparameters: Dict[str, Dict[str, Any]],
    best_model_name: str,
) -> None:
    all_metadata: Dict[str, Any] = {}
    for model_name, result in results.items():
        model = result["model"]
        estimator = model.named_steps["model"]
        model_meta = {
            "model_name": model_name,
            "version": "1.0",
            "status": "champion" if model_name == best_model_name else "challenger",
            "training_timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
            "features": list(X.columns),
            "feature_count": int(X.shape[1]),
            "hyperparameters": best_hyperparameters.get(model_name)
            or {
                key: stringify_param(value)
                for key, value in estimator.get_params().items()
                if "__" not in key
            },
            "metrics": result["metrics"],
        }
        all_metadata[model_name] = model_meta
        (dirs["models"] / f"{model_name}_metadata.json").write_text(
            json.dumps(to_jsonable(model_meta), indent=2), encoding="utf-8"
        )
    (dirs["models"] / "model_metadata.json").write_text(
        json.dumps(to_jsonable(all_metadata), indent=2), encoding="utf-8"
    )
    (dirs["metrics"] / "model_metadata.json").write_text(
        json.dumps(to_jsonable(all_metadata), indent=2), encoding="utf-8"
    )


def write_shap_artifacts(
    dirs: Dict[str, Path],
    model: Any,
    X_train: Any,
    X_test: Any,
    args: Any,
) -> None:
    if args.skip_shap:
        (dirs["shap"] / "shap_not_generated.md").write_text(
            "SHAP skipped by --skip-shap.\n", encoding="utf-8"
        )
        return
    if importlib.util.find_spec("shap") is None or importlib.util.find_spec("matplotlib") is None:
        (dirs["shap"] / "shap_not_generated.md").write_text(
            "SHAP or matplotlib is not installed. Install shap to generate SHAP plots.\n",
            encoding="utf-8",
        )
        return

    try:
        import matplotlib.pyplot as plt
        import shap

        sample_size = min(500 if args.quick else 1000, len(X_test))
        background_size = min(100, len(X_train))
        X_sample = X_test.sample(n=sample_size, random_state=args.random_state)
        background = X_train.sample(n=background_size, random_state=args.random_state)
        explainer = shap.Explainer(model.predict_proba, background)
        shap_values = explainer(X_sample)

        values = shap_values
        if len(getattr(shap_values, "shape", [])) == 3:
            values = shap_values[:, :, 1]

        shap.summary_plot(values, X_sample, show=False)
        plt.tight_layout()
        plt.savefig(dirs["shap"] / "shap_summary.png", dpi=160)
        plt.close()

        shap.plots.beeswarm(values, show=False)
        plt.tight_layout()
        plt.savefig(dirs["shap"] / "shap_beeswarm.png", dpi=160)
        plt.close()

        shap.plots.bar(values, max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(dirs["shap"] / "shap_bar.png", dpi=160)
        plt.close()

        shap.plots.waterfall(values[0], max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(dirs["shap"] / "shap_waterfall_example.png", dpi=160)
        plt.close()
    except Exception as exc:
        (dirs["shap"] / "shap_not_generated.md").write_text(
            f"SHAP generation failed: {exc}\n", encoding="utf-8"
        )


def write_executive_summary_pdf(
    dirs: Dict[str, Path],
    metrics_df: Any,
    best_model_name: str,
    simulation: Any,
    scorecard: Any,
) -> None:
    md_lines = [
        "# Executive Summary",
        "",
        "## Problem",
        "Predict charged-off loan risk and support approve/manual-review/reject decisions.",
        "",
        "## Methodology",
        "The pipeline audits data quality, engineers risk features, trains multiple models, evaluates thresholds, calibrates probabilities, and produces registry artifacts.",
        "",
        "## Model Comparison",
        "",
        markdown_table(metrics_df, max_rows=20, float_digits=4),
        "",
        f"Recommended model: `{best_model_name}`.",
        "",
        "## Business Impact",
        "",
        markdown_table(simulation, max_rows=10, float_digits=4),
        "",
        "## Risk Segmentation",
        "",
        markdown_table(scorecard, max_rows=10, float_digits=2),
        "",
        "## Future Improvements",
        "",
        "- Add expected-loss optimization with LGD/EAD assumptions.",
        "- Validate fairness and stability by applicant and geography segments.",
        "- Calibrate and monitor model drift before production use.",
        "",
    ]
    (dirs["reports"] / "executive_summary.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )

    if importlib.util.find_spec("matplotlib") is None:
        return

    import textwrap
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    pdf_path = dirs["reports"] / "executive_summary.pdf"
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.08, 0.94, "Enterprise Credit Risk Modeling", fontsize=18, weight="bold")
        fig.text(0.08, 0.90, f"Recommended model: {best_model_name}", fontsize=11)
        y_pos = 0.85
        bullets = [
            "Problem: predict charged-off loan risk and guide credit decisions.",
            "Methodology: audit, feature engineering, multi-model training, thresholding, calibration, simulation, and registry.",
            f"Best PR AUC: {metrics_df.iloc[0]['pr_auc_default']:.4f}; ROC AUC: {metrics_df.iloc[0]['roc_auc']:.4f}.",
            "Risk bands translate predicted default probability into approve, manual review, and reject decisions.",
            "Next steps: expected-loss optimization, calibration monitoring, fairness checks, and time-drift monitoring.",
        ]
        for bullet in bullets:
            wrapped = textwrap.wrap(bullet, width=95)
            for line in wrapped:
                fig.text(0.10, y_pos, line, fontsize=10)
                y_pos -= 0.035
            y_pos -= 0.02
        fig.text(0.08, 0.08, "Generated by loantap_credit_risk_pipeline.py", fontsize=8)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


def maybe_write_plots(
    output_dir: Path,
    metrics_df: Any,
    results: Dict[str, Dict[str, Any]],
    y_test: Any,
) -> None:
    if importlib.util.find_spec("matplotlib") is None:
        return

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    plot_df = metrics_df.set_index("model")[
        ["balanced_accuracy", "roc_auc", "pr_auc_default", "recall_default"]
    ]
    plot_df.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, result) in zip(axes, results.items()):
        cm = result["confusion_matrix"]
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Paid", "Pred Default"])
        ax.set_yticklabels(["Actual Paid", "Actual Default"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def save_models(output_dir: Path, results: Dict[str, Dict[str, Any]]) -> None:
    if importlib.util.find_spec("joblib") is None:
        print("joblib is not installed; skipping model persistence.", file=sys.stderr)
        return
    import joblib

    for name, result in results.items():
        joblib.dump(result["model"], output_dir / f"{name}.pkl")
