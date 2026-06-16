"""Dynamic dependency loading for the LoanTap credit-risk pipeline."""

from __future__ import annotations

import importlib
import importlib.metadata
import sys
from typing import Any, Dict, Optional, Sequence


class _LazyModuleProxy:
    def __init__(self, name: str) -> None:
        self._name = name

    def _resolve(self) -> Any:
        module = globals().get(self._name)
        # If the module hasn't been loaded yet (either None or still the proxy),
        # try to import it lazily. This handles worker processes started by joblib
        # where `require_dependencies()` in the parent hasn't run in the child.
        if module is None or isinstance(module, _LazyModuleProxy):
            mapping = {"pd": "pandas", "np": "numpy"}
            pkg = mapping.get(self._name)
            if pkg is None:
                raise RuntimeError(
                    f"Unknown lazy dependency '{self._name}'; cannot import."
                )
            try:
                real = importlib.import_module(pkg)
                globals()[self._name] = real
                return real
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to import '{pkg}' for lazy dependency '{self._name}': {exc}"
                )
        return module

    def __getattr__(self, item: str) -> Any:
        return getattr(self._resolve(), item)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._resolve()(*args, **kwargs)

    def __iter__(self) -> Any:
        return iter(self._resolve())

    def __bool__(self) -> bool:
        return bool(self._resolve())

    def __getitem__(self, key: Any) -> Any:
        return self._resolve()[key]


pd: Any = _LazyModuleProxy("pd")
np: Any = _LazyModuleProxy("np")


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
            "pd": pd,
            "np": np,
        }
    )
    return deps


def package_versions(packages: Sequence[str]) -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions
