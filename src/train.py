"""Quality-gated training pipeline producing model and reference drift artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.validator import DEFAULT_SCHEMA, validate_batch

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
FEATURE_NAMES = [rule.name for rule in DEFAULT_SCHEMA]


def generate_synthetic_telemetry(
    n_samples: int = 2000, seed: int = 42
) -> tuple[list[dict[str, float]], np.ndarray]:
    """Generate realistic service telemetry predicting imminent incident risk."""
    rng = np.random.default_rng(seed)

    cpu = np.clip(rng.normal(45.0, 18.0, n_samples), 0.0, 100.0)
    memory = np.clip(rng.normal(52.0, 16.0, n_samples), 0.0, 100.0)
    req_rate = np.clip(rng.normal(1200.0, 350.0, n_samples), 50.0, 9500.0)
    err_rate = np.clip(rng.beta(1.5, 40.0, n_samples), 0.0, 1.0)
    queue = np.clip(rng.normal(40.0, 20.0, n_samples), 0.0, 4000.0)
    io_wait = np.clip(rng.normal(18.0, 9.0, n_samples), 0.0, 9000.0)

    logits = (
        0.06 * (cpu - 50.0)
        + 0.05 * (memory - 56.0)
        + 18.0 * (err_rate - 0.045)
        + 0.04 * (queue - 45.0)
        + 0.08 * (io_wait - 20.0)
        + rng.normal(0.0, 0.6, n_samples)
    )
    labels = (logits > 0.0).astype(int)

    records = [
        {
            "cpu_utilization": round(float(cpu[i]), 3),
            "memory_pressure": round(float(memory[i]), 3),
            "request_rate": round(float(req_rate[i]), 3),
            "error_rate": round(float(err_rate[i]), 5),
            "queue_depth": round(float(queue[i]), 3),
            "io_wait_ms": round(float(io_wait[i]), 3),
        }
        for i in range(n_samples)
    ]
    return records, labels


def train_and_save(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    n_samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate training data, train classifier, and save versioned artifacts."""
    records, y = generate_synthetic_telemetry(n_samples=n_samples, seed=seed)

    quality_report = validate_batch(records)
    if not quality_report["passed"]:
        raise RuntimeError(f"Training data failed quality gate: {quality_report}")

    X = np.array([[row[name] for name in FEATURE_NAMES] for row in records], dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
    }

    ref_cap = min(500, len(X_train))
    reference_samples = {
        name: [round(float(v), 5) for v in X_train[:ref_cap, idx]]
        for idx, name in enumerate(FEATURE_NAMES)
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "model.joblib"
    stats_path = artifacts_dir / "reference_stats.json"

    joblib.dump(pipeline, model_path)
    stats_payload = {
        "feature_names": FEATURE_NAMES,
        "reference_samples": reference_samples,
        "metrics": metrics,
        "quality_gate": quality_report,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")
    return stats_payload


if __name__ == "__main__":
    summary = train_and_save()
    print(json.dumps({"metrics": summary["metrics"], "trained_at_utc": summary["trained_at_utc"]}, indent=2))
