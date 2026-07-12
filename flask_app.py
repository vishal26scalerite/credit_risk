#!/usr/bin/env python3
"""Flask API for the saved LoanTap credit-risk model."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from loantap_pipeline.serving import CreditRiskService, PredictionError

ALLOWED_MODELS = {
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
}
TRAINING_JOBS: dict[str, dict[str, Any]] = {}
TRAINING_JOBS_LOCK = threading.Lock()


def _json_error(message: str, status_code: int):
    response = jsonify({"error": message})
    response.status_code = status_code
    return response


def _extract_prediction_request(payload: dict[str, Any]) -> tuple[Any, str]:
    if "applications" in payload:
        return payload["applications"], "application"
    if "application" in payload:
        return payload["application"], "application"
    if "records" in payload:
        return payload["records"], payload.get("input_type", "features")
    if "record" in payload:
        return payload["record"], payload.get("input_type", "features")
    return payload, payload.get("input_type", "application")


def _resolve_output_dir(value: Any = None) -> Path:
    output_dir = Path(value or os.getenv("CREDIT_RISK_OUTPUT_DIR", str(ROOT_DIR / "outputs")))
    if not output_dir.is_absolute():
        output_dir = ROOT_DIR / output_dir
    return output_dir


def _read_csv_records(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for idx, row in enumerate(csv.DictReader(handle)):
            if limit is not None and idx >= limit:
                break
            rows.append(row)
    return rows


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_text(path: Path, max_chars: int = 6000) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")[:max_chars]


def _artifact_payload(output_dir: Path, service: CreditRiskService) -> dict[str, Any]:
    metrics_dir = output_dir / "metrics"
    reports_dir = output_dir / "reports"
    thresholds_dir = output_dir / "thresholds"
    features_dir = output_dir / "feature_importance"

    return {
        "output_dir": str(output_dir),
        "model": service.metadata_payload()["model"],
        "tables": {
            "model_performance": _read_csv_records(
                metrics_dir / "model_performance.csv"
            ),
            "cross_validation_summary": _read_csv_records(
                metrics_dir / "cross_validation_summary.csv"
            ),
            "champion_challenger": _read_csv_records(
                metrics_dir / "champion_challenger.csv"
            ),
            "model_registry": _read_csv_records(metrics_dir / "model_registry.csv"),
            "threshold_analysis": _read_csv_records(
                thresholds_dir / "threshold_analysis.csv"
            ),
            "business_kpi_summary": _read_csv_records(
                metrics_dir / "business_kpi_summary.csv"
            ),
            "business_simulation": _read_csv_records(
                metrics_dir / "business_simulation.csv"
            ),
            "calibration_curve": _read_csv_records(
                metrics_dir / "calibration_curve.csv"
            ),
            "feature_registry": _read_csv_records(
                features_dir / "feature_registry.csv", limit=200
            ),
            "leakage_review": _read_csv_records(reports_dir / "leakage_review.csv"),
            "missing_values": _read_csv_records(reports_dir / "missing_values.csv"),
            "hyperparameter_results": _read_csv_records(
                metrics_dir / "hyperparameter_results.csv"
            ),
            "hyperparameter_trials": _read_csv_records(
                metrics_dir / "hyperparameter_trials.csv", limit=200
            ),
        },
        "json": {
            "best_hyperparameters": _read_json(
                metrics_dir / "best_hyperparameters.json"
            ),
            "run_metadata": _read_json(metrics_dir / "run_metadata.json")
            or _read_json(reports_dir / "run_metadata.json"),
            "dataset_profile": _read_json(reports_dir / "dataset_profile.json"),
        },
        "reports": {
            "executive_summary": _read_text(reports_dir / "executive_summary.md"),
            "performance_report": _read_text(reports_dir / "performance_report.md"),
            "feature_selection_report": _read_text(
                reports_dir / "feature_selection_report.md"
            ),
            "champion_challenger_report": _read_text(
                reports_dir / "champion_challenger.md"
            ),
            "optimal_threshold_report": _read_text(
                reports_dir / "optimal_threshold_report.md"
            ),
        },
    }


def _update_job(job_id: str, **updates: Any) -> None:
    with TRAINING_JOBS_LOCK:
        TRAINING_JOBS[job_id].update(updates)


def _safe_int(value: Any, default: int | None = None) -> int | None:
    if value in (None, ""):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _build_training_command(payload: dict[str, Any], job_id: str) -> tuple[list[str], Path]:
    output_dir = ROOT_DIR / "outputs" / "studio_runs" / job_id
    input_path = Path(payload.get("input_path") or ROOT_DIR / "logistic_regression.csv")
    if not input_path.is_absolute():
        input_path = ROOT_DIR / input_path

    command = [
        sys.executable,
        str(ROOT_DIR / "loantap_credit_risk_pipeline.py"),
        "--input",
        str(input_path),
        "--output-dir",
        str(output_dir),
    ]

    run_mode = payload.get("run_mode", "quick")
    if run_mode in {"quick", "tuned_quick"}:
        command.append("--quick")
    if run_mode in {"tuned_quick", "tuned_full"} or payload.get("tune"):
        command.append("--tune")

    if payload.get("drop_policy_features"):
        command.append("--drop-policy-features")
    if payload.get("skip_optional_models"):
        command.append("--skip-optional-models")
    if payload.get("skip_cross_validation"):
        command.append("--skip-cross-validation")
    if payload.get("skip_shap", True):
        command.append("--skip-shap")

    sample_rows = _safe_int(payload.get("sample_rows"))
    if sample_rows:
        command.extend(["--sample-rows", str(sample_rows)])
    cv_folds = _safe_int(payload.get("cv_folds"))
    if cv_folds:
        command.extend(["--cv-folds", str(cv_folds)])
    tuning_iter = _safe_int(payload.get("tuning_iter"))
    if tuning_iter:
        command.extend(["--tuning-iter", str(tuning_iter)])

    selected_models = [
        str(model)
        for model in payload.get("models", [])
        if str(model) in ALLOWED_MODELS
    ]
    if selected_models:
        command.append("--models")
        command.extend(selected_models)

    return command, output_dir


def _run_training_job(job_id: str, command: list[str], output_dir: Path) -> None:
    _update_job(job_id, status="running", started_at=time.time())
    try:
        process = subprocess.run(
            command,
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            finished_at=time.time(),
            returncode=None,
            stdout="",
            stderr=str(exc),
        )
        return

    status = "succeeded" if process.returncode == 0 else "failed"
    _update_job(
        job_id,
        status=status,
        finished_at=time.time(),
        returncode=process.returncode,
        stdout=process.stdout[-12000:],
        stderr=process.stderr[-12000:],
        output_dir=str(output_dir),
    )


def create_app() -> Flask:
    app = Flask(__name__)
    service = CreditRiskService.from_environment()
    service_cache: dict[tuple[str, str], CreditRiskService] = {
        (str(service.output_dir), service.model_name): service
    }

    def get_service(
        model_name: str | None = None,
        output_dir: Any = None,
    ) -> CreditRiskService:
        requested_output_dir = _resolve_output_dir(output_dir)
        if (
            not output_dir
            and (not model_name or model_name == service.model_name)
        ):
            return service
        cache_key = (str(requested_output_dir), model_name or "")
        if cache_key not in service_cache:
            service_cache[cache_key] = CreditRiskService(
                output_dir=requested_output_dir,
                model_name=model_name,
            )
        return service_cache[cache_key]

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_name": service.model_name,
                "model_version": service.metadata.get("version"),
                "feature_count": len(service.features),
            }
        )

    @app.get("/metadata")
    def metadata():
        return jsonify(service.metadata_payload())

    @app.get("/studio/artifacts")
    def studio_artifacts():
        output_dir = _resolve_output_dir(request.args.get("output_dir"))
        try:
            artifact_service = CreditRiskService(output_dir=output_dir)
        except Exception:
            artifact_service = service
        return jsonify(_artifact_payload(output_dir, artifact_service))

    @app.post("/train")
    def train():
        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            return _json_error("Request body must be a JSON object.", 400)

        job_id = uuid.uuid4().hex[:12]
        command, output_dir = _build_training_command(payload, job_id)
        with TRAINING_JOBS_LOCK:
            TRAINING_JOBS[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "created_at": time.time(),
                "command": command,
                "output_dir": str(output_dir),
            }
        thread = threading.Thread(
            target=_run_training_job,
            args=(job_id, command, output_dir),
            daemon=True,
        )
        thread.start()
        return jsonify(TRAINING_JOBS[job_id]), 202

    @app.get("/training-jobs/<job_id>")
    def training_job(job_id: str):
        with TRAINING_JOBS_LOCK:
            job = TRAINING_JOBS.get(job_id)
            if job is None:
                return _json_error("Training job not found.", 404)
            return jsonify(job)

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _json_error("Request body must be a JSON object.", 400)

        records, input_type = _extract_prediction_request(payload)
        prediction_service = get_service(
            payload.get("model_name"),
            payload.get("output_dir"),
        )
        try:
            result = prediction_service.predict(
                records=records,
                input_type=input_type,
                threshold=payload.get("threshold"),
            )
        except PredictionError as exc:
            return _json_error(str(exc), 400)
        except ValueError as exc:
            return _json_error(str(exc), 400)
        except Exception as exc:
            app.logger.exception("Prediction failed")
            return _json_error(f"{type(exc).__name__}: {exc}", 500)
        return jsonify(result)

    return app


app = create_app()


if __name__ == "__main__":
    host = os.getenv("FLASK_RUN_HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)
