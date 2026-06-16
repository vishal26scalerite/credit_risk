"""Preprocessing pipelines and custom transformers."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from loantap_pipeline.dependencies import np


class QuantileClipper:
    """Clip numeric columns using quantiles learned from the training split."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99) -> None:
        self.lower = lower
        self.upper = upper

    def fit(self, X: Any, y: Optional[Any] = None) -> "QuantileClipper":
        arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(arr, self.lower, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper, axis=0)
        return self

    def transform(self, X: Any) -> Any:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)

    def get_params(self, deep: bool = True) -> dict[str, float]:
        return {"lower": self.lower, "upper": self.upper}

    def set_params(self, **params: float) -> "QuantileClipper":
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def get_feature_names_out(
        self, input_features: Optional[Sequence[str]] = None
    ) -> Any:
        if input_features is None:
            return np.array([])
        return np.asarray(input_features, dtype=object)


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
    deps: dict[str, Any],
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
        # Clipping is learned on the training fold only, which limits outlier
        # influence without leaking test-set quantiles into the pipeline.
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
