"""Design-time and runtime data quality gate for telemetry feature batches."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FeatureRule:
    name: str
    min_val: float
    max_val: float


DEFAULT_SCHEMA: tuple[FeatureRule, ...] = (
    FeatureRule("cpu_utilization", 0.0, 100.0),
    FeatureRule("memory_pressure", 0.0, 100.0),
    FeatureRule("request_rate", 0.0, 10000.0),
    FeatureRule("error_rate", 0.0, 1.0),
    FeatureRule("queue_depth", 0.0, 5000.0),
    FeatureRule("io_wait_ms", 0.0, 10000.0),
)


def _is_valid_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_batch(
    records: list[dict[str, Any]],
    schema: tuple[FeatureRule, ...] = DEFAULT_SCHEMA,
    max_missing_ratio: float = 0.05,
    max_duplicate_ratio: float = 0.05,
    max_oob_ratio: float = 0.02,
) -> dict[str, Any]:
    """Validate a batch of feature records and return a pass/fail quality report."""
    if not records:
        return {
            "passed": False,
            "num_records": 0,
            "missing_or_invalid_ratio": 1.0,
            "duplicate_ratio": 0.0,
            "oob_ratio": 0.0,
            "feature_issues": {},
            "reasons": ["empty_batch"],
        }

    total_cells = len(records) * len(schema)
    missing_or_invalid = 0
    valid_numeric_cells = 0
    oob_cells = 0
    feature_issues: dict[str, dict[str, int]] = {
        rule.name: {"missing_or_invalid": 0, "out_of_bounds": 0} for rule in schema
    }

    seen_hashes: set[str] = set()
    duplicates = 0

    for record in records:
        canonical = json.dumps(
            {rule.name: record.get(rule.name) for rule in schema},
            sort_keys=True,
            default=str,
        )
        if canonical in seen_hashes:
            duplicates += 1
        else:
            seen_hashes.add(canonical)

        for rule in schema:
            val = record.get(rule.name)
            if not _is_valid_number(val):
                missing_or_invalid += 1
                feature_issues[rule.name]["missing_or_invalid"] += 1
                continue

            num = float(val)
            valid_numeric_cells += 1
            if num < rule.min_val or num > rule.max_val:
                oob_cells += 1
                feature_issues[rule.name]["out_of_bounds"] += 1

    missing_ratio = missing_or_invalid / total_cells
    duplicate_ratio = duplicates / len(records)
    oob_ratio = (oob_cells / valid_numeric_cells) if valid_numeric_cells > 0 else 1.0

    reasons: list[str] = []
    if missing_ratio > max_missing_ratio:
        reasons.append(
            f"missing_or_invalid_ratio={missing_ratio:.4f} exceeds {max_missing_ratio}"
        )
    if duplicate_ratio > max_duplicate_ratio:
        reasons.append(
            f"duplicate_ratio={duplicate_ratio:.4f} exceeds {max_duplicate_ratio}"
        )
    if oob_ratio > max_oob_ratio:
        reasons.append(f"oob_ratio={oob_ratio:.4f} exceeds {max_oob_ratio}")

    return {
        "passed": len(reasons) == 0,
        "num_records": len(records),
        "missing_or_invalid_ratio": round(missing_ratio, 4),
        "duplicate_ratio": round(duplicate_ratio, 4),
        "oob_ratio": round(oob_ratio, 4),
        "feature_issues": feature_issues,
        "reasons": reasons,
    }
