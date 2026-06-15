#!/usr/bin/env python3
"""
LoanTap credit-risk analysis, cleaning, transformation, and modeling pipeline.

The script creates a reproducible machine-learning workflow for the LoanTap /
LendingClub-style logistic_regression.csv dataset. It:

1. Profiles the raw data and records observations.
2. Cleans and engineers model-ready features.
3. Splits data with stratification.
4. Fits Logistic Regression, Decision Tree, and Random Forest models.
5. Evaluates default-risk performance with imbalance-aware metrics.
6. Writes audit, cross-validation, feature-selection, threshold, explainability,
   calibration, scorecard, simulation, stability, registry, data-dictionary,
   champion-challenger, and executive artifacts.

Example:
    python loantap_credit_risk_pipeline.py ^
        --input "C:\\Users\\ASUS\\Downloads\\logistic_regression.csv" ^
        --output-dir outputs
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


pd = None
np = None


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


class QuantileClipper:
    """Clip numeric columns using quantiles learned from the training split."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99) -> None:
        self.lower = lower
        self.upper = upper

    def fit(self, X: Any, y: Optional[Any] = None) -> "QuantileClipper":
        global np
        arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(arr, self.lower, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper, axis=0)
        return self

    def transform(self, X: Any) -> Any:
        global np
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)

    def get_params(self, deep: bool = True) -> Dict[str, float]:
        return {"lower": self.lower, "upper": self.upper}

    def set_params(self, **params: float) -> "QuantileClipper":
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def get_feature_names_out(
        self, input_features: Optional[Sequence[str]] = None
    ) -> Any:
        global np
        if input_features is None:
            return np.array([])
        return np.asarray(input_features, dtype=object)


def require_dependencies() -> Dict[str, Any]:
    required = [
        "pandas",
        "numpy",
        "sklearn",
    ]
    missing = []
    for module_name in required:
        if importlib.util.find_spec(module_name) is None:
            missing.append(module_name)

    if missing:
        print(
            "Missing required packages: "
            + ", ".join(missing)
            + "\nInstall them with: pip install -r requirements.txt",
            file=sys.stderr,
        )
        sys.exit(1)

    global pd, np
    pd = importlib.import_module("pandas")
    np = importlib.import_module("numpy")

    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    deps = {
        "ColumnTransformer": ColumnTransformer,
        "RandomForestClassifier": RandomForestClassifier,
        "SimpleImputer": SimpleImputer,
        "LogisticRegression": LogisticRegression,
        "accuracy_score": accuracy_score,
        "average_precision_score": average_precision_score,
        "balanced_accuracy_score": balanced_accuracy_score,
        "classification_report": classification_report,
        "confusion_matrix": confusion_matrix,
        "f1_score": f1_score,
        "precision_score": precision_score,
        "recall_score": recall_score,
        "roc_auc_score": roc_auc_score,
        "train_test_split": train_test_split,
        "Pipeline": Pipeline,
        "OneHotEncoder": OneHotEncoder,
        "StandardScaler": StandardScaler,
        "DecisionTreeClassifier": DecisionTreeClassifier,
    }

    from sklearn.base import clone
    from sklearn.calibration import calibration_curve
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.metrics import (
        brier_score_loss,
        cohen_kappa_score,
        log_loss,
        matthews_corrcoef,
    )
    from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate

    deps.update(
        {
            "brier_score_loss": brier_score_loss,
            "calibration_curve": calibration_curve,
            "clone": clone,
            "cohen_kappa_score": cohen_kappa_score,
            "log_loss": log_loss,
            "matthews_corrcoef": matthews_corrcoef,
            "mutual_info_classif": mutual_info_classif,
            "RandomizedSearchCV": RandomizedSearchCV,
            "StratifiedKFold": StratifiedKFold,
            "cross_validate": cross_validate,
        }
    )
    return deps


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


def read_dataset(path: Path, sample_rows: Optional[int]) -> Any:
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


def safe_percent(part: float, whole: float) -> float:
    if not whole:
        return 0.0
    return round(100 * part / whole, 2)


def create_output_dirs(base_dir: Path) -> Dict[str, Path]:
    dirs = {
        "base": base_dir,
        "data": base_dir / "data",
        "reports": base_dir / "reports",
        "metrics": base_dir / "metrics",
        "models": base_dir / "models",
        "plots": base_dir / "plots",
        "shap": base_dir / "shap",
        "thresholds": base_dir / "thresholds",
        "feature_importance": base_dir / "feature_importance",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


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


def make_one_hot_encoder(
    OneHotEncoder: Any,
    min_category_frequency: Optional[float],
) -> Any:
    base_kwargs = {"handle_unknown": "ignore"}
    if min_category_frequency is None or min_category_frequency <= 0:
        return OneHotEncoder(**base_kwargs)

    try:
        return OneHotEncoder(
            **base_kwargs,
            min_frequency=min_category_frequency,
        )
    except TypeError:
        return OneHotEncoder(**base_kwargs)


def build_preprocessor(
    deps: Dict[str, Any],
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    scale_numeric: bool,
    clip_numeric: bool,
    min_category_frequency: float,
) -> Any:
    ColumnTransformer = deps["ColumnTransformer"]
    Pipeline = deps["Pipeline"]
    SimpleImputer = deps["SimpleImputer"]
    StandardScaler = deps["StandardScaler"]
    OneHotEncoder = deps["OneHotEncoder"]

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if clip_numeric:
        numeric_steps.append(("clipper", QuantileClipper(lower=0.01, upper=0.99)))
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder(OneHotEncoder, min_category_frequency)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), list(numeric_features)),
            ("cat", Pipeline(categorical_steps), list(categorical_features)),
        ],
        remainder="drop",
    )


def build_models(
    deps: Dict[str, Any],
    metadata: Dict[str, Any],
    args: argparse.Namespace,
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

    rf_estimators = 60 if args.quick else 200
    models = {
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
                        n_jobs=-1,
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
                            n_jobs=-1,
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
                            n_jobs=-1,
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

            models["catboost"] = Pipeline(
                [
                    ("preprocess", tree_preprocessor),
                    (
                        "model",
                        CatBoostClassifier(
                            iterations=100 if args.quick else 300,
                            depth=6,
                            learning_rate=0.05,
                            loss_function="Logloss",
                            eval_metric="PRAUC",
                            auto_class_weights="Balanced",
                            random_seed=args.random_state,
                            verbose=False,
                            allow_writing_files=False,
                        ),
                    ),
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


def parse_thresholds(raw: str) -> List[float]:
    thresholds = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        value = float(item)
        if value <= 0 or value >= 1:
            raise ValueError("Thresholds must be between 0 and 1.")
        thresholds.append(value)
    return thresholds


def tuning_param_grid(model_name: str) -> Dict[str, Sequence[Any]]:
    grids = {
        "logistic_regression": {
            "model__C": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
            "model__solver": ["lbfgs"],
            "model__class_weight": ["balanced", None],
        },
        "random_forest": {
            "model__n_estimators": [80, 120, 200, 300],
            "model__max_depth": [8, 12, 16, 24, None],
            "model__min_samples_leaf": [20, 50, 100, 200],
            "model__max_features": ["sqrt", "log2", None],
        },
        "xgboost": {
            "model__n_estimators": [100, 200, 350],
            "model__max_depth": [3, 4, 5, 6],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
        },
        "lightgbm": {
            "model__n_estimators": [100, 200, 350],
            "model__num_leaves": [15, 31, 63],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
        },
        "catboost": {
            "model__iterations": [100, 200, 350],
            "model__depth": [4, 6, 8],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "model__l2_leaf_reg": [1, 3, 5, 9],
        },
    }
    return grids.get(model_name, {})


def stringify_param(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def default_hyperparameters(models: Dict[str, Any]) -> Tuple[Any, Dict[str, Dict[str, Any]]]:
    rows = []
    best = {}
    for name, model in models.items():
        params = {
            key.replace("model__", ""): stringify_param(value)
            for key, value in model.get_params().items()
            if key.startswith("model__")
            and "__" not in key.replace("model__", "")
            and key != "model"
        }
        best[name] = params
        for param, value in params.items():
            rows.append(
                {
                    "model": name,
                    "parameter": param,
                    "value": value,
                    "mean_test_score": np.nan,
                    "rank_test_score": np.nan,
                    "tuned": False,
                }
            )
    return pd.DataFrame(rows), best


def tune_models(
    models: Dict[str, Any],
    deps: Dict[str, Any],
    X_train: Any,
    y_train: Any,
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], Any, Dict[str, Dict[str, Any]]]:
    if not args.tune:
        defaults_df, defaults = default_hyperparameters(models)
        return models, defaults_df, defaults

    RandomizedSearchCV = deps["RandomizedSearchCV"]
    n_iter = args.tuning_iter if args.tuning_iter is not None else (2 if args.quick else 8)
    sample_rows = (
        args.tuning_sample_rows
        if args.tuning_sample_rows is not None
        else (10000 if args.quick else 50000)
    )

    if sample_rows and len(X_train) > sample_rows:
        sample_idx = y_train.sample(n=sample_rows, random_state=args.random_state).index
        X_tune = X_train.loc[sample_idx]
        y_tune = y_train.loc[sample_idx]
    else:
        X_tune = X_train
        y_tune = y_train

    tuned_models = {}
    result_rows = []
    best_params = {}

    for name, model in models.items():
        grid = tuning_param_grid(name)
        if not grid:
            tuned_models[name] = model
            best_params[name] = {}
            continue

        print(f"Tuning {name}...")
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=grid,
            n_iter=min(n_iter, math.prod(len(v) for v in grid.values())),
            scoring="average_precision",
            cv=3,
            n_jobs=-1,
            random_state=args.random_state,
            refit=False,
            verbose=0,
        )
        try:
            search.fit(X_tune, y_tune)
            best = {
                key.replace("model__", ""): stringify_param(value)
                for key, value in search.best_params_.items()
            }
            best_params[name] = best
            model.set_params(**search.best_params_)
            tuned_models[name] = model

            cv_results = pd.DataFrame(search.cv_results_)
            for _, row in cv_results.iterrows():
                for param, value in row["params"].items():
                    result_rows.append(
                        {
                            "model": name,
                            "parameter": param.replace("model__", ""),
                            "value": stringify_param(value),
                            "mean_test_score": row.get("mean_test_score", np.nan),
                            "rank_test_score": row.get("rank_test_score", np.nan),
                            "tuned": True,
                        }
                    )
        except Exception as exc:
            print(f"Skipping tuning for {name}: {exc}", file=sys.stderr)
            tuned_models[name] = model
            best_params[name] = {"tuning_error": str(exc)}
            result_rows.append(
                {
                    "model": name,
                    "parameter": "tuning_error",
                    "value": str(exc),
                    "mean_test_score": np.nan,
                    "rank_test_score": np.nan,
                    "tuned": False,
                }
            )

    return tuned_models, pd.DataFrame(result_rows), best_params


def cross_validate_models(
    models: Dict[str, Any],
    deps: Dict[str, Any],
    X_train: Any,
    y_train: Any,
    args: argparse.Namespace,
) -> Tuple[Any, Any]:
    if args.skip_cross_validation or args.cv_folds < 2:
        return pd.DataFrame(), pd.DataFrame()

    sample_rows = (
        args.cv_sample_rows
        if args.cv_sample_rows is not None
        else (10000 if args.quick else None)
    )
    if sample_rows is not None and len(X_train) > sample_rows:
        sample_idx = y_train.sample(n=sample_rows, random_state=args.random_state).index
        X_cv = X_train.loc[sample_idx]
        y_cv = y_train.loc[sample_idx]
    else:
        X_cv = X_train
        y_cv = y_train

    StratifiedKFold = deps["StratifiedKFold"]
    cross_validate = deps["cross_validate"]
    cv = StratifiedKFold(
        n_splits=args.cv_folds,
        shuffle=True,
        random_state=args.random_state,
    )
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "roc_auc": "roc_auc",
        "pr_auc_default": "average_precision",
        "precision_default": "precision",
        "recall_default": "recall",
        "f1_default": "f1",
    }

    fold_rows = []
    for model_name, model in models.items():
        print(f"Cross-validating {model_name}...")
        try:
            scores = cross_validate(
                deps["clone"](model),
                X_cv,
                y_cv,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                error_score=np.nan,
                return_train_score=False,
            )
            for fold in range(args.cv_folds):
                row = {"model": model_name, "fold": fold + 1}
                for metric in scoring:
                    row[metric] = float(scores[f"test_{metric}"][fold])
                fold_rows.append(row)
        except Exception as exc:
            fold_rows.append(
                {
                    "model": model_name,
                    "fold": np.nan,
                    "error": str(exc),
                }
            )

    cv_results = pd.DataFrame(fold_rows)
    metric_cols = [col for col in scoring if col in cv_results.columns]
    if metric_cols:
        cv_summary = (
            cv_results.groupby("model")[metric_cols]
            .agg(["mean", "std"])
            .reset_index()
        )
        cv_summary.columns = [
            "_".join([part for part in col if part]).rstrip("_")
            if isinstance(col, tuple)
            else col
            for col in cv_summary.columns
        ]
    else:
        cv_summary = pd.DataFrame()
    return cv_results, cv_summary


def get_positive_scores(model: Any, X: Any) -> Any:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))
    raise AttributeError("Model has neither predict_proba nor decision_function.")


def threshold_metrics(
    deps: Dict[str, Any],
    y_true: Any,
    proba: Any,
    thresholds: Sequence[float],
) -> Any:
    rows = []
    for threshold in thresholds:
        y_pred = (proba >= threshold).astype(int)
        cm = deps["confusion_matrix"](y_true, y_pred, labels=[0, 1])
        rows.append(
            {
                "threshold": threshold,
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
                "precision_default": deps["precision_score"](
                    y_true, y_pred, pos_label=1, zero_division=0
                ),
                "recall_default": deps["recall_score"](
                    y_true, y_pred, pos_label=1, zero_division=0
                ),
                "f1_default": deps["f1_score"](
                    y_true, y_pred, pos_label=1, zero_division=0
                ),
                "approval_rate": float((y_pred == 0).mean()),
                "rejection_rate": float((y_pred == 1).mean()),
            }
        )
    return pd.DataFrame(rows)


def evaluate_model(
    name: str,
    model: Any,
    deps: Dict[str, Any],
    X_train: Any,
    X_test: Any,
    y_train: Any,
    y_test: Any,
    thresholds: Sequence[float],
) -> Dict[str, Any]:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    proba = get_positive_scores(model, X_test)

    report = deps["classification_report"](
        y_test,
        y_pred,
        target_names=["Fully Paid", "Charged Off"],
        output_dict=True,
        zero_division=0,
    )
    cm = deps["confusion_matrix"](y_test, y_pred, labels=[0, 1])
    threshold_df = threshold_metrics(deps, y_test, proba, thresholds)

    try:
        roc_auc = deps["roc_auc_score"](y_test, proba)
    except ValueError:
        roc_auc = math.nan
    try:
        pr_auc = deps["average_precision_score"](y_test, proba)
    except ValueError:
        pr_auc = math.nan
    try:
        log_loss_value = deps["log_loss"](y_test, proba, labels=[0, 1])
    except ValueError:
        log_loss_value = math.nan
    try:
        brier_value = deps["brier_score_loss"](y_test, proba)
    except ValueError:
        brier_value = math.nan

    metrics = {
        "model": name,
        "accuracy": deps["accuracy_score"](y_test, y_pred),
        "balanced_accuracy": deps["balanced_accuracy_score"](y_test, y_pred),
        "roc_auc": roc_auc,
        "pr_auc_default": pr_auc,
        "precision_default": deps["precision_score"](
            y_test, y_pred, pos_label=1, zero_division=0
        ),
        "recall_default": deps["recall_score"](
            y_test, y_pred, pos_label=1, zero_division=0
        ),
        "f1_default": deps["f1_score"](y_test, y_pred, pos_label=1, zero_division=0),
        "log_loss": log_loss_value,
        "brier_score": brier_value,
        "mcc": deps["matthews_corrcoef"](y_test, y_pred),
        "cohen_kappa": deps["cohen_kappa_score"](y_test, y_pred),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }

    return {
        "model": model,
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": cm,
        "thresholds": threshold_df,
        "probabilities": proba,
        "predictions": y_pred,
    }


def get_feature_names(pipeline: Any) -> List[str]:
    preprocessor = pipeline.named_steps["preprocess"]
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return []


def feature_importance_table(name: str, fitted_pipeline: Any, top_n: int = 25) -> Any:
    feature_names = get_feature_names(fitted_pipeline)
    estimator = fitted_pipeline.named_steps["model"]

    if not feature_names:
        return pd.DataFrame(columns=["model", "feature", "importance"])

    if hasattr(estimator, "coef_"):
        values = estimator.coef_[0]
        table = pd.DataFrame(
            {
                "model": name,
                "feature": feature_names,
                "coefficient": values,
                "importance": np.abs(values),
            }
        )
        table = table.sort_values("importance", ascending=False).head(top_n)
        return table

    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        table = pd.DataFrame(
            {
                "model": name,
                "feature": feature_names,
                "importance": values,
            }
        )
        table = table.sort_values("importance", ascending=False).head(top_n)
        return table

    return pd.DataFrame(columns=["model", "feature", "importance"])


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


def markdown_table(df: Any, max_rows: int = 20, float_digits: int = 4) -> str:
    if df is None or len(df) == 0:
        return "_None found._"
    shown = df.head(max_rows).copy()
    shown = shown.reset_index()

    def format_value(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.{float_digits}f}"
        return str(value).replace("\n", " ").replace("|", "\\|")

    headers = [str(col) for col in shown.columns]
    rows = [
        [format_value(value) for value in row]
        for row in shown.itertuples(index=False, name=None)
    ]
    header_line = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, separator] + body)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict"):
        return to_jsonable(value.to_dict())
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if not isinstance(value, (str, bytes, dict, list, tuple)):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
    return value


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
    args: argparse.Namespace,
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


def write_feature_selection_artifacts(
    dirs: Dict[str, Path],
    deps: Dict[str, Any],
    X: Any,
    y: Any,
    metadata: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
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


def metrics_markdown(metrics_df: Any) -> str:
    cols = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc_default",
        "precision_default",
        "recall_default",
        "f1_default",
        "log_loss",
        "brier_score",
        "mcc",
        "cohen_kappa",
    ]
    return markdown_table(metrics_df[cols].sort_values("pr_auc_default", ascending=False))


def confusion_matrix_markdown(name: str, cm: Any) -> str:
    table = pd.DataFrame(
        cm,
        index=["Actual Fully Paid", "Actual Charged Off"],
        columns=["Pred Fully Paid", "Pred Charged Off"],
    )
    return f"### {name}\n\n" + markdown_table(table)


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
    default_count = int(raw_profile["target_counts"].get(DEFAULT_POSITIVE_LABEL, 0))
    fully_paid_count = int(raw_profile["target_counts"].get(DEFAULT_NEGATIVE_LABEL, 0))
    total_target = default_count + fully_paid_count

    lines = [
        "# LoanTap Credit Risk ML Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Input file: `{input_path}`",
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
        metrics_markdown(metrics_df),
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
        lines.extend(
            [
                confusion_matrix_markdown(name, result["confusion_matrix"]),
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
        metrics_markdown(metrics_df),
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
    args: argparse.Namespace,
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


def recommendation_for_pd(
    pd_value: float,
    manual_review_lower: float,
    reject_threshold: float,
) -> str:
    if pd_value >= reject_threshold:
        return "Reject"
    if pd_value >= manual_review_lower:
        return "Manual Review"
    return "Approve"


def write_risk_scorecard(
    dirs: Dict[str, Path],
    args: argparse.Namespace,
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
    args: argparse.Namespace,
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
            "default_rate_among_approved": float(y_test[manual_band].mean())
            if manual_band.sum()
            else np.nan,
        },
        {
            "scenario": "Three-way: reject band",
            "approved_count": int(reject_band.sum()),
            "approval_rate": float(reject_band.mean()),
            "default_rate_among_approved": float(y_test[reject_band].mean())
            if reject_band.sum()
            else np.nan,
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
    args: argparse.Namespace,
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
                "good_loans_rejected_rate": float((rejected_y == 0).sum() / base_good_count)
                if base_good_count
                else np.nan,
                "bad_loans_avoided_rate": float((rejected_y == 1).sum() / base_default_count)
                if base_default_count
                else np.nan,
                "approved_count": int(approved.sum()),
                "rejected_count": int(rejected.sum()),
            }
        )
    kpi = pd.DataFrame(rows)
    kpi.to_csv(dirs["metrics"] / "business_kpi_summary.csv", index=False)
    return kpi


def risk_grade_for_probability(probability: float) -> str:
    if probability < 0.05:
        return "A"
    if probability < 0.10:
        return "B"
    if probability < 0.15:
        return "C"
    if probability < 0.20:
        return "D"
    if probability < 0.25:
        return "E"
    return "F"


def write_probability_analysis(
    dirs: Dict[str, Path],
    y_test: Any,
    proba: Any,
    args: argparse.Namespace,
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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
                "training_date": datetime.now().strftime("%Y-%m-%d"),
                "dataset_version": dataset_version,
                "roc_auc": row["roc_auc"],
                "pr_auc": row["pr_auc_default"],
                "best_threshold": best_threshold if row["model"] == best_model_name else np.nan,
                "status": "recommended" if row["model"] == best_model_name else "candidate",
            }
        )
    pd.DataFrame(rows).to_csv(dirs["metrics"] / "model_registry.csv", index=False)


def package_versions(packages: Sequence[str]) -> Dict[str, Optional[str]]:
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def write_run_metadata(
    dirs: Dict[str, Path],
    input_path: Path,
    args: argparse.Namespace,
    X: Any,
    y: Any,
    models: Dict[str, Any],
    best_model_name: str,
) -> None:
    metadata = {
        "run_timestamp": datetime.now().isoformat(timespec="seconds"),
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
        "dataset_path": str(input_path),
        "dataset_hash_sha256": file_sha256(input_path),
        "random_seed": args.random_state,
        "row_count_after_cleaning": int(len(X)),
        "feature_count": int(X.shape[1]),
        "target_default_rate": float(y.mean()),
        "models_trained": list(models.keys()),
        "champion_model": best_model_name,
        "cli_args": vars(args),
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
    all_metadata = {}
    for model_name, result in results.items():
        model = result["model"]
        estimator = model.named_steps["model"]
        model_meta = {
            "model_name": model_name,
            "version": "1.0",
            "status": "champion" if model_name == best_model_name else "challenger",
            "training_timestamp": datetime.now().isoformat(timespec="seconds"),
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
    args: argparse.Namespace,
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
        metrics_markdown(metrics_df),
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
        ax.set_xticks([0, 1], ["Pred Paid", "Pred Default"])
        ax.set_yticks([0, 1], ["Actual Paid", "Actual Default"])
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


def main() -> None:
    args = parse_args()
    deps = require_dependencies()
    thresholds = parse_thresholds(args.thresholds)

    input_path = find_input_path(args.input)
    output_dir = args.output_dir
    dirs = create_output_dirs(output_dir)

    raw_df = read_dataset(input_path, args.sample_rows)
    validate_columns(raw_df)
    raw_profile = profile_raw_data(raw_df)
    write_data_audit_artifacts(dirs, raw_df, raw_profile)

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
    X.assign(default_flag=y).to_csv(
        dirs["data"] / "cleaned_model_input.csv", index=False
    )

    train_test_split = deps["train_test_split"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    models = build_models(deps, metadata, args)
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

    results = {}
    for name, model in models.items():
        print(f"Training {name}...")
        results[name] = evaluate_model(
            name,
            model,
            deps,
            X_train,
            X_test,
            y_train,
            y_test,
            thresholds,
        )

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
        "input_file": str(input_path),
        "output_dir": str(output_dir),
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
