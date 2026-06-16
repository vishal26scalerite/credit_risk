"""Model construction, tuning, evaluation, and feature importance."""

from __future__ import annotations

import concurrent.futures
import importlib
import os
import warnings
from typing import Any, Dict, Iterable, List, Optional, Tuple

from loantap_pipeline.dependencies import np, pd
from loantap_pipeline.preprocessing import build_preprocessor
from loantap_pipeline.utils import stringify_param

MODEL_NAMES = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
]


def build_models(
    deps: Dict[str, Any],
    metadata: Dict[str, Any],
    args: Any,
) -> Dict[str, Any]:
    Pipeline = deps["Pipeline"]
    LogisticRegression = deps["LogisticRegression"]
    DecisionTreeClassifier = deps["DecisionTreeClassifier"]
    RandomForestClassifier = deps["RandomForestClassifier"]

    numeric_features = metadata["numeric_features"]
    categorical_features = metadata["categorical_features"]

    linear_preprocessor = build_preprocessor(
        deps,
        numeric_features,
        categorical_features,
        scale_numeric=True,
        clip_numeric=True,
        min_category_frequency=args.min_category_frequency,
    )
    tree_preprocessor = build_preprocessor(
        deps,
        numeric_features,
        categorical_features,
        scale_numeric=False,
        clip_numeric=False,
        min_category_frequency=args.min_category_frequency,
    )

    parallel_jobs = 1 if getattr(args, "parallel_models", False) else -1
    rf_estimators = 60 if args.quick else 200
    models: Dict[str, Any] = {
        "logistic_regression": Pipeline(
            [
                ("preprocess", linear_preprocessor),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=args.random_state,
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            [
                ("preprocess", tree_preprocessor),
                (
                    "model",
                    DecisionTreeClassifier(
                        max_depth=8,
                        min_samples_leaf=100,
                        class_weight="balanced",
                        random_state=args.random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocess", tree_preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=rf_estimators,
                        max_depth=16,
                        min_samples_leaf=50,
                        class_weight="balanced_subsample",
                        n_jobs=parallel_jobs,
                        random_state=args.random_state,
                    ),
                ),
            ]
        ),
    }

    skipped_models = []
    if not args.skip_optional_models:
        if importlib.util.find_spec("xgboost") is not None:
            from xgboost import XGBClassifier

            models["xgboost"] = Pipeline(
                [
                    ("preprocess", tree_preprocessor),
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=80 if args.quick else 250,
                            max_depth=4,
                            learning_rate=0.05,
                            subsample=0.9,
                            colsample_bytree=0.9,
                            objective="binary:logistic",
                            eval_metric="logloss",
                            n_jobs=parallel_jobs,
                            random_state=args.random_state,
                        ),
                    ),
                ]
            )
        else:
            skipped_models.append("xgboost (package not installed)")

        if importlib.util.find_spec("lightgbm") is not None:
            from lightgbm import LGBMClassifier

            models["lightgbm"] = Pipeline(
                [
                    ("preprocess", tree_preprocessor),
                    (
                        "model",
                        LGBMClassifier(
                            n_estimators=80 if args.quick else 250,
                            max_depth=-1,
                            learning_rate=0.05,
                            num_leaves=31,
                            class_weight="balanced",
                            n_jobs=parallel_jobs,
                            random_state=args.random_state,
                            verbose=-1,
                        ),
                    ),
                ]
            )
        else:
            skipped_models.append("lightgbm (package not installed)")

        if importlib.util.find_spec("catboost") is not None:
            from catboost import CatBoostClassifier

            catboost_args = {
                "iterations": 100 if args.quick else 300,
                "depth": 6,
                "learning_rate": 0.05,
                "loss_function": "Logloss",
                "eval_metric": "PRAUC",
                "auto_class_weights": "Balanced",
                "random_seed": args.random_state,
                "verbose": False,
                "allow_writing_files": False,
            }
            if getattr(args, "parallel_models", False):
                catboost_args["thread_count"] = 1

            models["catboost"] = Pipeline(
                [
                    ("preprocess", tree_preprocessor),
                    ("model", CatBoostClassifier(**catboost_args)),
                ]
            )
        else:
            skipped_models.append("catboost (package not installed)")
    else:
        skipped_models.extend(
            [
                "xgboost (skipped by user)",
                "lightgbm (skipped by user)",
                "catboost (skipped by user)",
            ]
        )

    metadata["skipped_models"] = skipped_models
    return models


def select_models(models: Dict[str, Any], requested_names: Optional[List[str]]) -> Dict[str, Any]:
    if requested_names is None:
        return models
    selected: Dict[str, Any] = {}
    for requested in requested_names:
        requested_name = requested.strip().lower()
        if requested_name not in models:
            raise ValueError(
                f"Unknown model '{requested}'. Supported models: {', '.join(models.keys())}."
            )
        if requested_name not in selected:
            selected[requested_name] = models[requested_name]
    return selected


def _model_search_space(name: str) -> Dict[str, Iterable[Any]]:
    if name == "logistic_regression":
        return {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__solver": ["liblinear", "saga"],
        }
    if name == "decision_tree":
        return {
            "model__max_depth": [5, 8, 12, None],
            "model__min_samples_leaf": [20, 50, 100],
        }
    if name == "random_forest":
        return {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [8, 12, 16, None],
            "model__min_samples_leaf": [20, 50, 100],
        }
    if name == "xgboost":
        return {
            "model__n_estimators": [80, 150, 250],
            "model__max_depth": [3, 4, 5],
            "model__learning_rate": [0.01, 0.05, 0.1],
        }
    if name == "lightgbm":
        return {
            "model__n_estimators": [80, 150, 250],
            "model__max_depth": [-1, 6, 10],
            "model__learning_rate": [0.01, 0.05, 0.1],
        }
    if name == "catboost":
        return {
            "model__iterations": [100, 200, 300],
            "model__depth": [4, 6, 8],
            "model__learning_rate": [0.01, 0.05, 0.1],
        }
    return {}


def tune_models(
    models: Dict[str, Any],
    deps: Dict[str, Any],
    X_train: Any,
    y_train: Any,
    args: Any,
) -> Tuple[Dict[str, Any], Any, Dict[str, Any]]:
    if not args.tune:
        empty = pd.DataFrame(
            columns=["model", "params", "mean_test_score"]
        )
        return models, empty, {}

    n_iter = args.tuning_iter if args.tuning_iter is not None else (2 if args.quick else 8)
    sample_rows = args.tuning_sample_rows if args.tuning_sample_rows is not None else (10000 if args.quick else 50000)
    if len(X_train) > sample_rows:
        idx = y_train.sample(n=sample_rows, random_state=args.random_state).index
        X_work = X_train.loc[idx]
        y_work = y_train.loc[idx]
    else:
        X_work = X_train
        y_work = y_train

    rows = []
    best_hyperparameters: Dict[str, Any] = {}

    for name, model in models.items():
        param_distributions = _model_search_space(name)
        if not param_distributions:
            warnings.warn(f"Skipping tuning for {name}; no search space defined.")
            continue

        searcher = deps["RandomizedSearchCV"](
            model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring="average_precision",
            cv=3,
            random_state=args.random_state,
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        try:
            searcher.fit(X_work, y_work)
            models[name] = searcher.best_estimator_
            best_hyperparameters[name] = {
                key: stringify_param(value)
                for key, value in searcher.best_params_.items()
            }
            for mean_score, params in zip(
                searcher.cv_results_["mean_test_score"],
                searcher.cv_results_["params"],
            ):
                rows.append(
                    {
                        "model": name,
                        "params": stringify_param(params),
                        "mean_test_score": float(mean_score),
                    }
                )
        except Exception as exc:
            warnings.warn(f"Tuning failed for {name}: {exc}")

    return models, pd.DataFrame(rows), best_hyperparameters


def cross_validate_models(
    models: Dict[str, Any],
    deps: Dict[str, Any],
    X_train: Any,
    y_train: Any,
    args: Any,
) -> Tuple[Any, Any]:
    if args.skip_cross_validation:
        empty_results = pd.DataFrame(
            columns=["model", "fold", "roc_auc", "pr_auc_default"]
        )
        empty_summary = pd.DataFrame(
            columns=[
                "model",
                "roc_auc_mean",
                "roc_auc_std",
                "pr_auc_default_mean",
                "pr_auc_default_std",
            ]
        )
        return empty_results, empty_summary

    sample_rows = args.cv_sample_rows if args.cv_sample_rows is not None else None
    if sample_rows is None:
        sample_rows = 10000 if args.quick else len(X_train)
    if len(X_train) > sample_rows:
        idx = y_train.sample(n=sample_rows, random_state=args.random_state).index
        X_work = X_train.loc[idx]
        y_work = y_train.loc[idx]
    else:
        X_work = X_train
        y_work = y_train

    cv = deps["StratifiedKFold"](
        n_splits=args.cv_folds,
        shuffle=True,
        random_state=args.random_state,
    )

    rows = []
    summary_rows = []
    for name, model in models.items():
        cv_results = deps["cross_validate"](
            model,
            X_work,
            y_work,
            cv=cv,
            scoring={
                "roc_auc": "roc_auc",
                "pr_auc_default": "average_precision",
            },
            n_jobs=-1,
            return_train_score=False,
        )
        test_roc_auc = cv_results["test_roc_auc"]
        test_pr_auc = cv_results["test_pr_auc_default"]
        for fold_index, (score_roc, score_pr) in enumerate(
            zip(test_roc_auc, test_pr_auc), start=1
        ):
            rows.append(
                {
                    "model": name,
                    "fold": fold_index,
                    "roc_auc": float(score_roc),
                    "pr_auc_default": float(score_pr),
                }
            )
        summary_rows.append(
            {
                "model": name,
                "roc_auc_mean": float(pd.Series(test_roc_auc).mean()),
                "roc_auc_std": float(pd.Series(test_roc_auc).std()),
                "pr_auc_default_mean": float(pd.Series(test_pr_auc).mean()),
                "pr_auc_default_std": float(pd.Series(test_pr_auc).std()),
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(summary_rows)


def _predict_scores(model: Any, X: Any) -> Any:
    # Prefer calibrated class probabilities; fall back to a logistic transform
    # only for estimators that expose decision_function but not predict_proba.
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        if probabilities.ndim == 2 and probabilities.shape[1] > 1:
            return probabilities[:, 1]
        return probabilities.ravel()
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))
    raise ValueError("Model does not support probability or decision-function predictions.")


def evaluate_model(
    name: str,
    model: Any,
    deps: Dict[str, Any],
    X_train: Any,
    X_test: Any,
    y_train: Any,
    y_test: Any,
    thresholds: List[float],
) -> Dict[str, Any]:
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = _predict_scores(model, X_test)

    metrics = {
        "model": name,
        "accuracy": float(deps["accuracy_score"](y_test, predictions)),
        "balanced_accuracy": float(deps["balanced_accuracy_score"](y_test, predictions)),
        "precision_default": float(
            deps["precision_score"](y_test, predictions, zero_division=0)
        ),
        "recall_default": float(
            deps["recall_score"](y_test, predictions, zero_division=0)
        ),
        "f1_default": float(deps["f1_score"](y_test, predictions, zero_division=0)),
        "roc_auc": float(deps["roc_auc_score"](y_test, probabilities)),
        "pr_auc_default": float(deps["average_precision_score"](y_test, probabilities)),
        "brier_score": float(deps["brier_score_loss"](y_test, probabilities)),
        "log_loss": float(deps["log_loss"](y_test, probabilities)),
    }

    threshold_rows = []
    for threshold in thresholds:
        # Business thresholding treats a high probability as "predicted default",
        # so precision/recall are calculated for the risky-loan class.
        predicted_default = (probabilities >= threshold).astype(int)
        threshold_rows.append(
            {
                "model": name,
                "threshold": float(threshold),
                "precision_default": float(
                    deps["precision_score"](
                        y_test, predicted_default, zero_division=0
                    )
                ),
                "recall_default": float(
                    deps["recall_score"](
                        y_test, predicted_default, zero_division=0
                    )
                ),
                "f1_default": float(
                    deps["f1_score"](
                        y_test, predicted_default, zero_division=0
                    )
                ),
            }
        )

    return {
        "model": model,
        "metrics": metrics,
        "confusion_matrix": deps["confusion_matrix"](y_test, predictions),
        "probabilities": probabilities,
        "thresholds": pd.DataFrame(threshold_rows),
    }


def parallel_evaluate_models(
    models: Dict[str, Any],
    deps: Dict[str, Any],
    X_train: Any,
    X_test: Any,
    y_train: Any,
    y_test: Any,
    thresholds: List[float],
) -> Dict[str, Dict[str, Any]]:
    if len(models) <= 1:
        return {
            name: evaluate_model(
                name, model, deps, X_train, X_test, y_train, y_test, thresholds
            )
            for name, model in models.items()
        }

    max_workers = min(len(models), os.cpu_count() or 1)
    results: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                evaluate_model,
                name,
                model,
                deps,
                X_train,
                X_test,
                y_train,
                y_test,
                thresholds,
            ): name
            for name, model in models.items()
        }
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            results[name] = future.result()

    return {name: results[name] for name in models}


def feature_importance_table(name: str, model: Any) -> Any:
    fitted_model = model
    if hasattr(model, "named_steps") and "model" in model.named_steps:
        fitted_model = model.named_steps["model"]

    if hasattr(fitted_model, "feature_importances_"):
        importances = fitted_model.feature_importances_
    elif hasattr(fitted_model, "coef_"):
        importances = getattr(fitted_model, "coef_")
        if importances.ndim > 1:
            importances = importances[0]
        importances = np.abs(importances)
    else:
        return pd.DataFrame(
            {"feature": [], "importance": []}
        )

    feature_names = []
    if hasattr(model, "named_steps") and "preprocess" in model.named_steps:
        preprocessor = model.named_steps["preprocess"]
        try:
            feature_names = list(preprocessor.get_feature_names_out())
        except Exception:
            feature_names = []

    if len(feature_names) != len(importances):
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    return (
        pd.DataFrame(
            {"feature": feature_names, "importance": importances}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
