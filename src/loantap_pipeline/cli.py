"""CLI helpers for the LoanTap credit-risk pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze, clean, transform, and model the LoanTap credit-risk dataset."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Path to logistic_regression.csv. If omitted, the script searches the "
            "current folder and common Downloads locations."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where reports, metrics, and optional models are written.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split fraction.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for splitting and tree-based models.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Optional row sample for quick experiments.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use fewer random-forest trees for faster iteration.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help=(
            "Run RandomizedSearchCV hyperparameter optimization before final "
            "model fitting. Use with --quick for a lighter tuning pass."
        ),
    )
    parser.add_argument(
        "--tuning-iter",
        type=int,
        default=None,
        help="RandomizedSearchCV iterations per model. Defaults to 2 in quick mode, else 8.",
    )
    parser.add_argument(
        "--tuning-sample-rows",
        type=int,
        default=None,
        help=(
            "Optional cap on training rows used for hyperparameter search. "
            "Defaults to 10000 in quick mode, else 50000."
        ),
    )
    parser.add_argument(
        "--drop-policy-features",
        action="store_true",
        help=(
            "Drop grade, sub_grade, int_rate, and installment. Use this when the "
            "model must score applications before pricing/grade assignment."
        ),
    )
    parser.add_argument(
        "--skip-optional-models",
        action="store_true",
        help="Skip XGBoost, LightGBM, and CatBoost even if the packages are installed.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=str,
        default=None,
        metavar="MODEL",
        help=(
            "Optional subset of models to train. Available models: "
            "logistic_regression, decision_tree, random_forest, xgboost, lightgbm, catboost. "
            "If omitted, all available models are trained."
        ),
    )
    parser.add_argument(
        "--parallel-models",
        dest="parallel_models",
        action="store_true",
        help="Train available models concurrently instead of sequentially.",
    )
    parser.add_argument(
        "--no-parallel-models",
        dest="parallel_models",
        action="store_false",
        help="Disable concurrent model training and evaluate models sequentially.",
    )
    parser.set_defaults(parallel_models=True)
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of stratified folds for cross-validation.",
    )
    parser.add_argument(
        "--skip-cross-validation",
        action="store_true",
        help="Skip StratifiedKFold cross-validation artifacts.",
    )
    parser.add_argument(
        "--cv-sample-rows",
        type=int,
        default=None,
        help=(
            "Optional cap on rows used for cross-validation. Defaults to "
            "10000 in quick mode, else the full training set."
        ),
    )
    parser.add_argument(
        "--skip-shap",
        action="store_true",
        help="Skip SHAP plots even when the shap package is installed.",
    )
    parser.add_argument(
        "--min-category-frequency",
        type=float,
        default=0.005,
        help=(
            "Minimum category frequency for OneHotEncoder infrequent grouping "
            "when supported by the installed scikit-learn version."
        ),
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Persist fitted model pipelines. This is enabled by default.",
    )
    parser.add_argument(
        "--no-save-models",
        dest="save_models",
        action="store_false",
        help="Do not persist fitted model pipelines.",
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default=(
            "0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,"
            "0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90"
        ),
        help="Comma-separated probability thresholds for default-risk review.",
    )
    parser.add_argument(
        "--manual-review-lower",
        type=float,
        default=0.15,
        help="Lower PD cutoff for manual-review band in scorecard/simulation.",
    )
    parser.add_argument(
        "--reject-threshold",
        type=float,
        default=0.25,
        help="PD cutoff for reject band in scorecard/simulation.",
    )
    parser.set_defaults(save_models=True)
    return parser.parse_args()


def find_input_path(user_path: Optional[Path]) -> Path:
    if user_path is not None:
        return user_path

    candidates = [
        Path("logistic_regression.csv"),
        Path.home() / "Downloads" / "logistic_regression.csv",
        Path(r"C:\Users\ASUS\Downloads\logistic_regression.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]
