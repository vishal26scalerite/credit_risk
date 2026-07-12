"""Utility helpers for the LoanTap credit-risk pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from loantap_pipeline.dependencies import np, pd


def safe_percent(part: float, whole: float) -> float:
    if not whole:
        return 0.0
    return round(100 * part / whole, 2)


def parse_thresholds(raw: str) -> List[float]:
    thresholds: List[float] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        value = float(item)
        if value <= 0 or value >= 1:
            raise ValueError("Thresholds must be between 0 and 1.")
        thresholds.append(value)
    return thresholds


def stringify_param(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def public_path(path: Any) -> str:
    """Return a GitHub-safe path for reports and metadata."""

    path_obj = Path(path)
    try:
        shown = path_obj.resolve().relative_to(Path.cwd().resolve())
    except (OSError, ValueError):
        shown = Path(path_obj.name)
    return str(shown).replace("\\", "/")


def markdown_table(df: Any, max_rows: int = 20, float_digits: int = 4) -> str:
    if df is None or len(df) == 0:
        return "_None found._"
    shown = df.head(max_rows).copy()
    shown = shown.reset_index(drop=True)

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


def file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
