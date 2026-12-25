"""FastAPI serving layer with runtime schema checks, drift monitoring, and metrics."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.drift import detect_drift
from src.train import DEFAULT_ARTIFACTS_DIR

BUFFER_MAXLEN = 500


class TelemetryPayload(BaseModel):
    cpu_utilization: float = Field(..., ge=0.0, le=100.0)
    memory_pressure: float = Field(..., ge=0.0, le=100.0)
    request_rate: float = Field(..., ge=0.0, le=10000.0)
    error_rate: float = Field(..., ge=0.0, le=1.0)
    queue_depth: float = Field(..., ge=0.0, le=5000.0)
    io_wait_ms: float = Field(..., ge=0.0, le=10000.0)


@dataclass
class ServiceState:
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    pipeline: Any = None
    feature_names: list[str] = field(default_factory=list)
    reference_samples: dict[str, list[float]] = field(default_factory=dict)
    model_metrics: dict[str, Any] = field(default_factory=dict)
    trained_at_utc: str | None = None
    live_buffer: dict[str, deque[float]] = field(default_factory=dict)
    total_requests: int = 0
    validation_failures: int = 0
    drift_alerts: int = 0
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=BUFFER_MAXLEN))


state = ServiceState()


def _resolve_artifacts_dir() -> Path:
    override = os.getenv("ARTIFACTS_DIR")
    return Path(override) if override else DEFAULT_ARTIFACTS_DIR


def load_artifacts(artifacts_dir: Path | None = None) -> None:
    target = artifacts_dir or _resolve_artifacts_dir()
    model_path = target / "model.joblib"
    stats_path = target / "reference_stats.json"

    if not model_path.exists() or not stats_path.exists():
        raise FileNotFoundError(
            f"Missing artifacts in {target}. Run `python -m src.train` first."
        )

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    state.artifacts_dir = target
    state.pipeline = joblib.load(model_path)
    state.feature_names = stats["feature_names"]
    state.reference_samples = stats["reference_samples"]
    state.model_metrics = stats["metrics"]
    state.trained_at_utc = stats["trained_at_utc"]
    state.live_buffer = {
        name: deque(maxlen=BUFFER_MAXLEN) for name in state.feature_names
    }


def reset_state(artifacts_dir: Path | None = None) -> None:
    """Reset runtime counters and reload artifacts (used in tests and resets)."""
    state.total_requests = 0
    state.validation_failures = 0
    state.drift_alerts = 0
    state.latencies_ms = deque(maxlen=BUFFER_MAXLEN)
    load_artifacts(artifacts_dir)


def _ensure_loaded() -> None:
    if state.pipeline is None:
        try:
            load_artifacts()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc


app = FastAPI(
    title="ML Quality Gate & Drift Monitor",
    version="1.0.0",
    description="Data-quality-gated ML serving API with live PSI/KS drift observability.",
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Any, exc: RequestValidationError) -> JSONResponse:
    state.validation_failures += 1
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})


@app.get("/health")
def health() -> dict[str, Any]:
    _ensure_loaded()
    return {
        "status": "ok",
        "model_trained_at_utc": state.trained_at_utc,
        "features_expected": state.feature_names,
    }


@app.post("/predict")
def predict(payload: TelemetryPayload) -> dict[str, Any]:
    _ensure_loaded()
    start = time.perf_counter()

    row_dict = payload.model_dump()
    features = np.array([[row_dict[name] for name in state.feature_names]], dtype=float)
    incident_probability = float(state.pipeline.predict_proba(features)[0, 1])
    predicted_incident = int(incident_probability >= 0.5)

    for name in state.feature_names:
        state.live_buffer[name].append(float(row_dict[name]))

    latency_ms = (time.perf_counter() - start) * 1000.0
    state.total_requests += 1
    state.latencies_ms.append(latency_ms)

    return {
        "incident_risk": predicted_incident,
        "probability": round(incident_probability, 4),
        "latency_ms": round(latency_ms, 3),
    }


@app.get("/monitor/drift")
def monitor_drift() -> dict[str, Any]:
    _ensure_loaded()
    current_data = {name: list(buf) for name, buf in state.live_buffer.items()}
    report = detect_drift(state.reference_samples, current_data)
    if report["retrain_recommended"]:
        state.drift_alerts += 1
    return report


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    _ensure_loaded()
    lats = list(state.latencies_ms)
    buffered = len(next(iter(state.live_buffer.values()))) if state.live_buffer else 0
    return {
        "total_requests": state.total_requests,
        "validation_failures": state.validation_failures,
        "drift_alerts": state.drift_alerts,
        "buffered_samples": buffered,
        "mean_latency_ms": round(float(np.mean(lats)), 3) if lats else 0.0,
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 3) if lats else 0.0,
        "model_metrics": state.model_metrics,
    }


@app.post("/monitor/reset")
def reset_monitor() -> dict[str, str]:
    _ensure_loaded()
    for buf in state.live_buffer.values():
        buf.clear()
    return {"status": "buffer_cleared"}
