"""Unit and API tests for data quality gates, drift detection, and serving layer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from src.api import app, reset_state
from src.drift import detect_drift
from src.train import generate_synthetic_telemetry, train_and_save
from src.validator import validate_batch


def test_validator_accepts_clean_batch() -> None:
    records, _ = generate_synthetic_telemetry(n_samples=100, seed=7)
    report = validate_batch(records)
    assert report["passed"] is True
    assert report["missing_or_invalid_ratio"] == 0.0
    assert report["oob_ratio"] == 0.0


def test_validator_rejects_bad_types_bools_and_oob() -> None:
    bad_batch = [
        {
            "cpu_utilization": 140.0,
            "memory_pressure": None,
            "request_rate": True,
            "error_rate": 0.02,
            "queue_depth": 10.0,
            "io_wait_ms": 5.0,
        }
    ]
    report = validate_batch(bad_batch)
    assert report["passed"] is False
    assert report["missing_or_invalid_ratio"] > 0.05
    assert report["oob_ratio"] > 0.02


def test_validator_rejects_high_duplicate_ratio() -> None:
    row = {
        "cpu_utilization": 40.0,
        "memory_pressure": 50.0,
        "request_rate": 1000.0,
        "error_rate": 0.01,
        "queue_depth": 20.0,
        "io_wait_ms": 10.0,
    }
    report = validate_batch([row] * 10)
    assert report["passed"] is False
    assert report["duplicate_ratio"] == 0.9


def test_drift_stable_same_distribution() -> None:
    rng = np.random.default_rng(1)
    ref = {"cpu_utilization": rng.normal(45.0, 10.0, 400).tolist()}
    cur = {"cpu_utilization": rng.normal(45.0, 10.0, 200).tolist()}
    report = detect_drift(ref, cur)
    assert report["overall_status"] == "healthy"
    assert report["retrain_recommended"] is False


def test_drift_detects_shifted_distribution() -> None:
    rng = np.random.default_rng(2)
    ref = {"cpu_utilization": rng.normal(45.0, 10.0, 400).tolist()}
    cur = {"cpu_utilization": rng.normal(82.0, 8.0, 150).tolist()}
    report = detect_drift(ref, cur)
    assert report["retrain_recommended"] is True
    assert report["features"]["cpu_utilization"]["status"] == "critical_drift"


def test_drift_insufficient_data() -> None:
    ref = {"cpu_utilization": [40.0, 45.0, 50.0] * 50}
    cur = {"cpu_utilization": [42.0, 44.0, 46.0]}
    report = detect_drift(ref, cur, min_samples=20)
    assert report["overall_status"] == "insufficient_data"
    assert report["retrain_recommended"] is False


def test_api_lifecycle_predict_drift_metrics(tmp_path: Path) -> None:
    train_and_save(artifacts_dir=tmp_path, n_samples=600, seed=42)
    reset_state(artifacts_dir=tmp_path)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    valid = client.post(
        "/predict",
        json={
            "cpu_utilization": 42.0,
            "memory_pressure": 50.0,
            "request_rate": 1100.0,
            "error_rate": 0.02,
            "queue_depth": 35.0,
            "io_wait_ms": 14.0,
        },
    )
    assert valid.status_code == 200
    assert valid.json()["incident_risk"] in (0, 1)

    invalid = client.post(
        "/predict",
        json={
            "cpu_utilization": 150.0,
            "memory_pressure": 50.0,
            "request_rate": 1100.0,
            "error_rate": 0.02,
            "queue_depth": 35.0,
            "io_wait_ms": 14.0,
        },
    )
    assert invalid.status_code == 422

    rng = np.random.default_rng(99)
    for _ in range(39):
        resp = client.post(
            "/predict",
            json={
                "cpu_utilization": float(np.clip(rng.normal(90.0, 4.0), 0.0, 100.0)),
                "memory_pressure": float(np.clip(rng.normal(88.0, 4.0), 0.0, 100.0)),
                "request_rate": float(np.clip(rng.normal(4200.0, 200.0), 0.0, 10000.0)),
                "error_rate": float(np.clip(rng.normal(0.45, 0.05), 0.0, 1.0)),
                "queue_depth": float(np.clip(rng.normal(650.0, 40.0), 0.0, 5000.0)),
                "io_wait_ms": float(np.clip(rng.normal(220.0, 20.0), 0.0, 10000.0)),
            },
        )
        assert resp.status_code == 200

    drift = client.get("/monitor/drift")
    assert drift.status_code == 200
    assert drift.json()["retrain_recommended"] is True

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    body = metrics.json()
    assert body["total_requests"] == 40
    assert body["validation_failures"] == 1
    assert body["drift_alerts"] == 1
    assert body["buffered_samples"] == 40
