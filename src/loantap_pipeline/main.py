"""Pipeline orchestration entrypoint."""

from __future__ import annotations

import json
from pathlib import Path

from loantap_pipeline.cli import find_input_path, parse_args
from loantap_pipeline.data import (
    build_feature_frame,
    high_correlation_table,
    profile_raw_data,
    read_dataset,
    top_missing_table,
    validate_columns,
)
from loantap_pipeline.dependencies import pd, require_dependencies
from loantap_pipeline.modeling import (
    build_models,
    cross_validate_models,
    evaluate_model,
    feature_importance_table,
    parallel_evaluate_models,
    select_models,
    tune_models,
)
from loantap_pipeline.reports import (
    save_models,
    maybe_write_plots,
    write_business_kpi_summary,
    write_business_simulation,
    write_calibration_artifacts,
    write_champion_challenger_report,
    write_executive_summary_pdf,
    write_feature_importance_report,
    write_feature_registry_and_dictionary,
    write_feature_selection_artifacts,
    write_model_metadata,
    write_model_registry,
    write_performance_report,
    write_portfolio_analytics,
    write_probability_analysis,
    write_report,
    write_risk_scorecard,
    write_run_metadata,
    write_shap_artifacts,
    write_threshold_report,
    write_time_stability_report,
    write_data_audit_artifacts,
)
from loantap_pipeline.utils import (
    create_output_dirs,
    parse_thresholds,
    public_path,
    to_jsonable,
)


def main() -> None:
    args = parse_args()
    deps = require_dependencies()
    thresholds = parse_thresholds(args.thresholds)

    input_path = find_input_path(args.input)
    output_dir = args.output_dir
    # Keep all generated artifacts under one directory so debug runs do not
    # overwrite source files or scatter reports across the working tree.
    dirs = create_output_dirs(output_dir)

    raw_df = read_dataset(input_path, args.sample_rows)
    validate_columns(raw_df)
    raw_profile = profile_raw_data(raw_df)
    write_data_audit_artifacts(dirs, raw_df, raw_profile)

    # Feature engineering removes direct leakage fields and keeps the retained
    # issue date separately for downstream stability checks.
    X, y, metadata = build_feature_frame(raw_df, args.drop_policy_features)
    feature_df = X.copy()
    feature_df["default_flag"] = y
    feature_profile = {
        "missing": top_missing_table(feature_df, n=15),
        "high_correlations": high_correlation_table(feature_df),
    }
    feature_selection = write_feature_selection_artifacts(
        dirs, deps, X, y, metadata, args
    )
    feature_registry = write_feature_registry_and_dictionary(
        dirs, X, metadata, feature_selection
    )
    X.assign(default_flag=y).to_csv(dirs["data"] / "clean_dataset.csv", index=False)
    X.assign(default_flag=y).to_csv(dirs["data"] / "cleaned_model_input.csv", index=False)

    X_train, X_test, y_train, y_test = deps["train_test_split"](
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    models = build_models(deps, metadata, args)
    models = select_models(models, args.models)
    models, hyperparameter_results, best_hyperparameters = tune_models(
        models, deps, X_train, y_train, args
    )
    hyperparameter_results.to_csv(
        dirs["metrics"] / "hyperparameter_results.csv", index=False
    )
    hyperparameter_results.to_csv(
        dirs["metrics"] / "hyperparameter_trials.csv", index=False
    )
    (dirs["metrics"] / "best_hyperparameters.json").write_text(
        json.dumps(to_jsonable(best_hyperparameters), indent=2), encoding="utf-8"
    )

    cv_results, cv_summary = cross_validate_models(models, deps, X_train, y_train, args)
    cv_results.to_csv(dirs["metrics"] / "cross_validation_results.csv", index=False)
    cv_summary.to_csv(dirs["metrics"] / "cross_validation_summary.csv", index=False)

    if args.parallel_models:
        results = parallel_evaluate_models(
            models,
            deps,
            X_train,
            X_test,
            y_train,
            y_test,
            thresholds,
        )
    else:
        # Sequential mode is easier to debug because exceptions surface from the
        # model currently being trained instead of a worker thread.
        results = {
            name: evaluate_model(
                name,
                model,
                deps,
                X_train,
                X_test,
                y_train,
                y_test,
                thresholds,
            )
            for name, model in models.items()
        }

    metrics_df = pd.DataFrame([result["metrics"] for result in results.values()])
    metrics_df = metrics_df.sort_values("pr_auc_default", ascending=False)
    best_model_name = str(metrics_df.iloc[0]["model"])

    importance_tables = {}
    for name, result in results.items():
        importance = feature_importance_table(name, result["model"])
        importance_tables[name] = importance
        importance.to_csv(
            dirs["feature_importance"] / f"{name}_top_features.csv", index=False
        )
    importance_tables[best_model_name].head(20).to_csv(
        dirs["feature_importance"] / "feature_importance.csv", index=False
    )
    write_feature_importance_report(dirs, importance_tables, best_model_name)

    metrics_df.to_csv(dirs["metrics"] / "model_performance.csv", index=False)
    metrics_df.to_csv(dirs["metrics"] / "model_metrics.csv", index=False)
    best_threshold = write_threshold_report(
        dirs, results[best_model_name]["thresholds"], best_model_name, args
    )
    X.head(1000).assign(default_flag=y.head(1000)).to_csv(
        dirs["data"] / "cleaned_model_input_sample.csv", index=False
    )

    summary = {
        "input_file": public_path(input_path),
        "output_dir": public_path(output_dir),
        "rows": int(raw_df.shape[0]),
        "features": int(X.shape[1]),
        "models": list(results.keys()),
        "best_model_by_pr_auc": best_model_name,
        "skipped_models": metadata.get("skipped_models", []),
        "tuning_enabled": bool(args.tune),
    }
    (dirs["reports"] / "run_summary.json").write_text(
        json.dumps(to_jsonable(summary), indent=2), encoding="utf-8"
    )

    write_report(
        dirs["reports"] / "loantap_ml_observations.md",
        input_path,
        raw_profile,
        feature_profile,
        metadata,
        metrics_df,
        results,
        importance_tables,
        best_model_name,
    )
    write_performance_report(dirs, metrics_df, results, best_model_name, metadata)
    maybe_write_plots(dirs["plots"], metrics_df, results, y_test)

    best_result = results[best_model_name]
    write_calibration_artifacts(
        dirs,
        deps,
        y_test,
        best_result["probabilities"],
        best_model_name,
    )
    scorecard = write_risk_scorecard(dirs, args)
    simulation = write_business_simulation(
        dirs, y_test, best_result["probabilities"], args
    )
    business_kpis = write_business_kpi_summary(
        dirs, y_test, best_result["probabilities"], args
    )
    # Probability analysis feeds the final executive report and also leaves a
    # standalone markdown/CSV trail for threshold review.
    probability_distribution = write_probability_analysis(
        dirs, y_test, best_result["probabilities"], args
    )
    write_portfolio_analytics(dirs, metadata)
    write_champion_challenger_report(
        dirs, metrics_df, cv_summary, best_model_name, metadata
    )
    best_metrics = metrics_df[metrics_df["model"] == best_model_name].iloc[0].to_dict()
    write_time_stability_report(
        dirs,
        deps,
        best_result["model"],
        best_model_name,
        X,
        y,
        metadata["issue_date"],
        best_metrics,
    )
    write_model_registry(dirs, input_path, metrics_df, best_threshold, best_model_name)
    write_model_metadata(dirs, results, X, best_hyperparameters, best_model_name)
    write_run_metadata(dirs, input_path, args, X, y, models, best_model_name)
    write_shap_artifacts(dirs, best_result["model"], X_train, X_test, args)
    write_executive_summary_pdf(
        dirs, metrics_df, best_model_name, simulation, scorecard
    )

    if args.save_models:
        save_models(dirs["models"], results)

    print("\nDone.")
    print(f"Report: {dirs['reports'] / 'loantap_ml_observations.md'}")
    print(f"Performance: {dirs['metrics'] / 'model_performance.csv'}")
    print(f"Models: {dirs['models']}")
    print(f"Best model by PR AUC: {best_model_name}")


if __name__ == "__main__":
    main()
