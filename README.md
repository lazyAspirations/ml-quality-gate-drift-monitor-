# ML Quality Gate & Drift Monitor

A lightweight DataOps and runtime observability service for intelligent software systems. It validates telemetry data before training, serves incident-risk predictions via FastAPI, detects live distribution shift with PSI and two-sample Kolmogorov-Smirnov tests, and enforces CI quality checks on every push.

## Architecture

```text
Synthetic Telemetry ──► Data Quality Gate (src/validator.py)
                              │  (schema, nulls/bools, duplicates, bounds)
                              ▼
                        Training Pipeline (src/train.py)
                              ├── artifacts/model.joblib
                              └── artifacts/reference_stats.json
                                          │
Live Requests ──► FastAPI /predict ──► Bounded Feature Buffer (deque)
                        │                         │
                        ▼                         ▼
                  /metrics (latency,        /monitor/drift
                  422 failures, alerts)     (PSI + KS-test + retrain flag)
```

## Key Features
- **Design-time data gate (`src/validator.py`):** Blocks training if missing/invalid/boolean values, exact duplicates, or out-of-range metrics breach configurable thresholds.
- **Reproducible training (`src/train.py`):** Trains a `StandardScaler + LogisticRegression` pipeline on 6 service-telemetry features and persists evaluation metrics plus reference distributions.
- **Runtime drift detection (`src/drift.py`):** Computes Population Stability Index (PSI) and two-sample KS tests per feature, guarding against noisy alerts below a minimum sample threshold.
- **Serving & observability (`src/api.py`):** Exposes `/health`, `/predict`, `/monitor/drift`, `/metrics`, and `/monitor/reset` with strict Pydantic v2 input validation and bounded in-memory buffers.
- **Automated testing & packaging:** Full `pytest` suite covering unit and API lifecycles, plus `Dockerfile` and GitHub Actions CI.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Validate training data and build baseline artifacts
python -m src.train

# 2. Run unit and API lifecycle tests
pytest -v

# 3. Start the serving API
uvicorn src.api:app --reload
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

## Example Prediction Request

```bash
curl -X POST [http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict) \
  -H "Content-Type: application/json" \
  -d '{
    "cpu_utilization": 42.0,
    "memory_pressure": 50.0,
    "request_rate": 1100.0,
    "error_rate": 0.02,
    "queue_depth": 35.0,
    "io_wait_ms": 14.0
  }'
```

Then inspect live drift and service counters:
- `GET /monitor/drift`
- `GET /metrics`

## Docker

```bash
docker build -t ml-quality-gate-drift-monitor .
docker run -p 8000:8000 ml-quality-gate-drift-monitor
```

## License
MIT — Aissat Moncef (`lazyAspirations`) 
