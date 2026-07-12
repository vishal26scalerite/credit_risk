"""Serving utilities for the LoanTap credit-risk model artifacts."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

try:
    from loantap_pipeline.data import feature_source_and_description
except Exception:  # pragma: no cover - best-effort metadata for serving
    feature_source_and_description = None


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"

CATEGORICAL_FEATURES = [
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

POLICY_FEATURES = ["grade", "sub_grade", "int_rate", "installment"]

DEFAULT_CATEGORICAL_OPTIONS = {
    "grade": list("ABCDEFG"),
    "sub_grade": [f"{grade}{idx}" for grade in "ABCDEFG" for idx in range(1, 6)],
    "home_ownership": ["RENT", "MORTGAGE", "OWN", "OTHER"],
    "verification_status": ["Not Verified", "Source Verified", "Verified"],
    "purpose": [
        "debt_consolidation",
        "credit_card",
        "home_improvement",
        "major_purchase",
        "small_business",
        "car",
        "medical",
        "moving",
        "vacation",
        "house",
        "wedding",
        "renewable_energy",
        "educational",
        "other",
    ],
    "initial_list_status": ["w", "f"],
    "application_type": ["INDIVIDUAL", "JOINT", "DIRECT_PAY"],
    "address_state": [
        "AL",
        "AK",
        "AZ",
        "AR",
        "CA",
        "CO",
        "CT",
        "DE",
        "FL",
        "GA",
        "HI",
        "ID",
        "IL",
        "IN",
        "IA",
        "KS",
        "KY",
        "LA",
        "ME",
        "MD",
        "MA",
        "MI",
        "MN",
        "MS",
        "MO",
        "MT",
        "NE",
        "NV",
        "NH",
        "NJ",
        "NM",
        "NY",
        "NC",
        "ND",
        "OH",
        "OK",
        "OR",
        "PA",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VT",
        "VA",
        "WA",
        "WV",
        "WI",
        "WY",
    ],
    "zip3": [],
}

APPLICATION_DEFAULTS = {
    "loan_amnt": 10000.0,
    "term_months": 36,
    "annual_inc": 117000.0,
    "dti": 26.24,
    "open_acc": 16,
    "pub_rec": 0,
    "revol_bal": 36369.0,
    "revol_util": 41.8,
    "total_acc": 25,
    "mort_acc": 0,
    "pub_rec_bankruptcies": 0,
    "credit_history_years": 24.58,
    "emp_length_years": 10.0,
    "home_ownership": "RENT",
    "verification_status": "Not Verified",
    "purpose": "vacation",
    "initial_list_status": "w",
    "application_type": "INDIVIDUAL",
    "address_state": "OK",
    "zip3": "226",
}


class PredictionError(ValueError):
    """Raised when a prediction request cannot be converted into model input."""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_registry(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _parse_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value in (None, ""):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(parsed):
        return default
    return parsed


def _parse_emp_length(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if not text:
        return np.nan
    if "<" in text:
        return 0.5
    if "10+" in text:
        return 10.0
    match = re.search(r"\d+", text)
    return float(match.group(0)) if match else np.nan


def _coerce_records(records: Any) -> list[dict[str, Any]]:
    if isinstance(records, dict):
        return [records]
    if isinstance(records, list) and all(isinstance(item, dict) for item in records):
        return records
    raise PredictionError("Expected a JSON object or a list of JSON objects.")


def _numeric_series(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[name], errors="coerce")


def _text_series(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="object")
    series = df[name].astype("object")
    return series.where(series.notna(), np.nan)


def _combine(primary: pd.Series, fallback: pd.Series) -> pd.Series:
    return primary.where(primary.notna(), fallback)


def _clean_zip3(series: pd.Series) -> pd.Series:
    extracted = series.astype("string").str.extract(r"(\d+)", expand=False)
    extracted = extracted.str[:3].str.zfill(3)
    return extracted.where(extracted.notna(), np.nan).astype("object")


def _default_model_name(output_dir: Path, requested: Optional[str]) -> str:
    if requested:
        return requested

    registry = _read_registry(output_dir / "metrics" / "model_registry.csv")
    for row in registry:
        if row.get("status", "").lower() in {"recommended", "champion"}:
            return row["model_name"]

    all_metadata = _read_json(output_dir / "models" / "model_metadata.json")
    for name, metadata in all_metadata.items():
        if str(metadata.get("status", "")).lower() == "champion":
            return name

    if registry:
        return registry[0]["model_name"]

    model_files = sorted((output_dir / "models").glob("*.pkl"))
    if model_files:
        return model_files[0].stem

    raise FileNotFoundError(f"No model artifacts found under {output_dir / 'models'}")


class CreditRiskService:
    """Loads a saved model pipeline and prepares prediction payloads."""

    def __init__(
        self,
        output_dir: Path | str = DEFAULT_OUTPUT_DIR,
        model_name: Optional[str] = None,
        threshold: Optional[float] = None,
        manual_review_threshold: float = 0.15,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.model_name = _default_model_name(self.output_dir, model_name)
        self.model_path = self.output_dir / "models" / f"{self.model_name}.pkl"
        self.metadata_path = self.output_dir / "models" / f"{self.model_name}_metadata.json"
        self.metadata = self._load_metadata()
        self.features = list(self.metadata.get("features", []))
        if not self.features:
            raise ValueError(f"No feature list found for model '{self.model_name}'.")

        self.numeric_features = [
            feature for feature in self.features if feature not in CATEGORICAL_FEATURES
        ]
        self.categorical_features = [
            feature for feature in self.features if feature in CATEGORICAL_FEATURES
        ]
        self.registry_row = self._load_registry_row()
        registry_threshold = _parse_float(self.registry_row.get("best_threshold"))
        self.threshold = self._validated_threshold(
            threshold if threshold is not None else registry_threshold or 0.5
        )
        self.manual_review_threshold = self._validated_threshold(manual_review_threshold)
        self.sample_frame = self._load_sample_frame()
        self.defaults = self._feature_defaults()
        self.category_options = self._category_options()
        self.model = self._load_model()

    @classmethod
    def from_environment(cls) -> "CreditRiskService":
        """Create a service from optional CREDIT_RISK_* environment variables."""

        output_dir = Path(os.getenv("CREDIT_RISK_OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR)))
        model_name = os.getenv("CREDIT_RISK_MODEL_NAME")
        threshold = _parse_float(os.getenv("CREDIT_RISK_THRESHOLD"))
        manual_review_threshold = _parse_float(
            os.getenv("CREDIT_RISK_MANUAL_REVIEW_THRESHOLD"), 0.15
        )
        return cls(
            output_dir=output_dir,
            model_name=model_name,
            threshold=threshold,
            manual_review_threshold=manual_review_threshold or 0.15,
        )

    def _load_model(self) -> Any:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        try:
            import joblib
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "joblib is required to load model artifacts. "
                "Install project dependencies with `pip install -r requirements.txt`."
            ) from exc
        return joblib.load(self.model_path)

    def _load_metadata(self) -> dict[str, Any]:
        metadata = _read_json(self.metadata_path)
        if metadata:
            return metadata
        all_metadata = _read_json(self.output_dir / "models" / "model_metadata.json")
        return dict(all_metadata.get(self.model_name, {}))

    def _load_registry_row(self) -> dict[str, str]:
        rows = _read_registry(self.output_dir / "metrics" / "model_registry.csv")
        for row in rows:
            if row.get("model_name") == self.model_name:
                return row
        return {}

    def _load_sample_frame(self) -> pd.DataFrame:
        sample_path = self.output_dir / "data" / "cleaned_model_input_sample.csv"
        if not sample_path.exists():
            return pd.DataFrame(columns=self.features)
        return pd.read_csv(sample_path, dtype={"zip3": "string"})

    def _feature_defaults(self) -> dict[str, Any]:
        defaults: dict[str, Any] = {}
        for feature in self.features:
            if feature in APPLICATION_DEFAULTS:
                defaults[feature] = APPLICATION_DEFAULTS[feature]

            if self.sample_frame.empty or feature not in self.sample_frame.columns:
                defaults.setdefault(feature, None)
                continue

            series = self.sample_frame[feature].dropna()
            if series.empty:
                defaults.setdefault(feature, None)
            elif feature in CATEGORICAL_FEATURES:
                defaults[feature] = str(series.mode().iloc[0])
            else:
                defaults[feature] = float(pd.to_numeric(series, errors="coerce").median())
        return defaults

    def _category_options(self) -> dict[str, list[str]]:
        options: dict[str, list[str]] = {}
        for feature in self.categorical_features:
            values = list(DEFAULT_CATEGORICAL_OPTIONS.get(feature, []))
            if feature in self.sample_frame.columns:
                sample_values = (
                    self.sample_frame[feature]
                    .dropna()
                    .astype(str)
                    .sort_values()
                    .unique()
                    .tolist()
                )
                values.extend(sample_values)
            deduped = list(dict.fromkeys(str(value) for value in values if str(value)))
            options[feature] = deduped
        return options

    def _validated_threshold(self, value: Any) -> float:
        threshold = _parse_float(value)
        if threshold is None or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be a number between 0 and 1.")
        return float(threshold)

    def build_features_from_applications(
        self, applications: Iterable[dict[str, Any]]
    ) -> pd.DataFrame:
        """Build model-ready features from raw or lightly engineered loan inputs."""

        records = _coerce_records(applications)
        if not records:
            raise PredictionError("At least one application record is required.")

        raw = pd.DataFrame(records)
        features = pd.DataFrame(index=raw.index)

        for column in [
            "loan_amnt",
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
        ]:
            features[column] = _numeric_series(raw, column)

        term_months = _numeric_series(raw, "term_months")
        if "term" in raw.columns:
            parsed_term = pd.to_numeric(
                raw["term"].astype("string").str.extract(r"(\d+)", expand=False),
                errors="coerce",
            )
            term_months = _combine(term_months, parsed_term)
        features["term_months"] = term_months

        emp_length_years = _numeric_series(raw, "emp_length_years")
        if "emp_length" in raw.columns:
            parsed_emp_length = raw["emp_length"].apply(_parse_emp_length)
            emp_length_years = _combine(emp_length_years, parsed_emp_length)
        features["emp_length_years"] = emp_length_years

        credit_history_months = _numeric_series(raw, "credit_history_months")
        credit_history_years = _numeric_series(raw, "credit_history_years")
        credit_history_months = _combine(
            credit_history_months, credit_history_years * 12.0
        )
        if {"earliest_cr_line", "issue_d"}.issubset(raw.columns):
            earliest = pd.to_datetime(raw["earliest_cr_line"], errors="coerce")
            issue = pd.to_datetime(raw["issue_d"], errors="coerce")
            parsed_months = (
                (issue.dt.year - earliest.dt.year) * 12
                + (issue.dt.month - earliest.dt.month)
            )
            parsed_months = parsed_months.where(parsed_months >= 0)
            credit_history_months = _combine(credit_history_months, parsed_months)
        features["credit_history_months"] = credit_history_months
        features["credit_history_years"] = _combine(
            credit_history_years, credit_history_months / 12.0
        )

        annual_inc = features["annual_inc"].replace(0, np.nan)
        monthly_inc = annual_inc / 12.0
        features["loan_to_income"] = features["loan_amnt"] / annual_inc
        features["installment_to_monthly_income"] = (
            features["installment"] / monthly_inc
        )
        features["revol_bal_income_ratio"] = features["revol_bal"] / annual_inc
        features["credit_stress_index"] = (
            features["dti"] / 100.0
            + features["revol_util"] / 100.0
            + features["installment_to_monthly_income"]
        )

        for column in ["mort_acc", "pub_rec", "pub_rec_bankruptcies"]:
            values = features[column]
            features[f"has_{column}"] = (values.fillna(0) > 0).astype(int)
            features[f"{column}_missing"] = values.isna().astype(int)
        features["bankruptcy_missing"] = features["pub_rec_bankruptcies_missing"]
        features["emp_length_missing"] = features["emp_length_years"].isna().astype(int)
        features["revol_util_missing"] = features["revol_util"].isna().astype(int)

        for column in [
            "grade",
            "sub_grade",
            "home_ownership",
            "verification_status",
            "purpose",
            "initial_list_status",
            "application_type",
        ]:
            features[column] = _text_series(raw, column)

        features["home_ownership"] = (
            features["home_ownership"]
            .where(features["home_ownership"].isin(["RENT", "OWN", "MORTGAGE"]), "OTHER")
            .astype("object")
        )

        state = _text_series(raw, "address_state").astype("string").str.upper()
        if "address" in raw.columns:
            parsed_state = raw["address"].astype("string").str.extract(
                r"\b([A-Z]{2})\s+\d{5}\s*$", expand=False
            )
            state = _combine(state, parsed_state)
        features["address_state"] = state.astype("object")

        zip3 = _text_series(raw, "zip3")
        if "zip_code" in raw.columns:
            zip3 = _combine(zip3, _text_series(raw, "zip_code"))
        if "address" in raw.columns:
            parsed_zip = raw["address"].astype("string").str.extract(
                r"(\d{5})\s*$", expand=False
            )
            zip3 = _combine(zip3, parsed_zip)
        features["zip3"] = _clean_zip3(zip3)

        return self.normalize_feature_records(features.to_dict(orient="records"))

    def normalize_feature_records(self, records: Any) -> pd.DataFrame:
        """Validate and order model-ready feature records."""

        feature_records = _coerce_records(records)
        if not feature_records:
            raise PredictionError("At least one feature record is required.")

        frame = pd.DataFrame(feature_records)
        for feature in self.features:
            if feature not in frame.columns:
                frame[feature] = np.nan

        for feature in self.numeric_features:
            frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
        for feature in self.categorical_features:
            if feature == "zip3":
                frame[feature] = _clean_zip3(frame[feature])
            else:
                frame[feature] = frame[feature].where(frame[feature].notna(), np.nan)
                frame[feature] = frame[feature].astype("object")

        frame = frame[self.features].replace([np.inf, -np.inf], np.nan)
        return frame

    def predict(
        self,
        records: Any,
        input_type: str = "application",
        threshold: Optional[float] = None,
    ) -> dict[str, Any]:
        """Return default probability and threshold decision for each record."""

        cutoff = self._validated_threshold(
            self.threshold if threshold is None else threshold
        )
        if input_type in {"application", "applications", "raw"}:
            frame = self.build_features_from_applications(records)
        elif input_type in {"features", "feature", "model"}:
            frame = self.normalize_feature_records(records)
        else:
            raise PredictionError(
                "input_type must be either 'application' or 'features'."
            )

        if not hasattr(self.model, "predict_proba"):
            raise RuntimeError("Loaded model does not expose predict_proba.")

        probabilities = self.model.predict_proba(frame)
        positive_index = self._positive_class_index(probabilities)
        default_probabilities = probabilities[:, positive_index]

        predictions = []
        for probability in default_probabilities:
            probability_float = float(probability)
            predicted_default = int(probability_float >= cutoff)
            risk_band = self._risk_band(probability_float, cutoff)
            predictions.append(
                {
                    "default_probability": round(probability_float, 6),
                    "threshold": cutoff,
                    "predicted_default": predicted_default,
                    "risk_band": risk_band,
                    "decision": self._decision_label(risk_band),
                }
            )

        return {
            "model_name": self.model_name,
            "model_version": self.metadata.get("version"),
            "input_type": input_type,
            "record_count": len(predictions),
            "predictions": predictions,
        }

    def _positive_class_index(self, probabilities: np.ndarray) -> int:
        classes = getattr(self.model, "classes_", None)
        if classes is not None and 1 in list(classes):
            return list(classes).index(1)
        return 1 if probabilities.shape[1] > 1 else 0

    def _risk_band(self, probability: float, cutoff: float) -> str:
        if probability >= cutoff:
            return "high"
        if probability >= self.manual_review_threshold:
            return "review"
        return "low"

    @staticmethod
    def _decision_label(risk_band: str) -> str:
        labels = {
            "high": "High default risk",
            "review": "Manual review",
            "low": "Lower default risk",
        }
        return labels[risk_band]

    def metadata_payload(self) -> dict[str, Any]:
        """Return model and input metadata for API clients."""

        metrics = dict(self.metadata.get("metrics", {}))
        return {
            "model": {
                "name": self.model_name,
                "version": self.metadata.get("version"),
                "status": self.metadata.get("status")
                or self.registry_row.get("status"),
                "training_timestamp": self.metadata.get("training_timestamp"),
                "threshold": self.threshold,
                "manual_review_threshold": self.manual_review_threshold,
                "feature_count": len(self.features),
                "policy_features_in_model": [
                    feature for feature in POLICY_FEATURES if feature in self.features
                ],
                "metrics": metrics,
            },
            "application_defaults": dict(APPLICATION_DEFAULTS),
            "categorical_options": self.category_options,
            "features": self.feature_schema(),
        }

    def feature_schema(self) -> list[dict[str, Any]]:
        rows = []
        for feature in self.features:
            source = "unknown"
            engineered = feature not in CATEGORICAL_FEATURES
            description = "Model feature."
            if feature_source_and_description is not None:
                source, engineered, description = feature_source_and_description(feature)

            rows.append(
                {
                    "name": feature,
                    "type": "categorical"
                    if feature in CATEGORICAL_FEATURES
                    else "numeric",
                    "source": source,
                    "engineered": bool(engineered),
                    "description": description,
                    "default": self.defaults.get(feature),
                    "options": self.category_options.get(feature),
                }
            )
        return rows
