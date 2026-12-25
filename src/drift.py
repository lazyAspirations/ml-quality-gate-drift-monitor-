"""Runtime data drift detection using PSI and two-sample Kolmogorov-Smirnov tests."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import ks_2samp


def calculate_psi(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) using reference quantile bins."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    if ref.size == 0 or cur.size == 0:
        raise ValueError("Reference and current arrays must contain finite values.")

    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / ref.size, eps, None)
    cur_pct = np.clip(cur_counts / cur.size, eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, psi)


def detect_drift(
    reference_data: dict[str, list[float]],
    current_data: dict[str, list[float]],
    min_samples: int = 20,
    ks_alpha: float = 0.01,
    psi_moderate: float = 0.10,
    psi_critical: float = 0.25,
) -> dict[str, Any]:
    """Compare live feature distributions against training reference samples."""
    feature_reports: dict[str, dict[str, Any]] = {}
    moderate_count = 0
    critical_count = 0
    insufficient = False

    for feature_name, ref_vals in reference_data.items():
        cur_vals = current_data.get(feature_name, [])
        if len(cur_vals) < min_samples:
            insufficient = True
            feature_reports[feature_name] = {
                "status": "insufficient_data",
                "sample_count": len(cur_vals),
                "min_required": min_samples,
            }
            continue

        ref_arr = np.asarray(ref_vals, dtype=float)
        cur_arr = np.asarray(cur_vals, dtype=float)

        psi = calculate_psi(ref_arr, cur_arr)
        ks_res = ks_2samp(ref_arr, cur_arr)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)

        if psi >= psi_critical or (psi >= psi_moderate and ks_pval < ks_alpha):
            status = "critical_drift"
            critical_count += 1
        elif psi >= psi_moderate or ks_pval < ks_alpha:
            status = "moderate_drift"
            moderate_count += 1
        else:
            status = "stable"

        feature_reports[feature_name] = {
            "status": status,
            "sample_count": int(cur_arr.size),
            "psi": round(psi, 4),
            "ks_statistic": round(ks_stat, 4),
            "ks_pvalue": round(ks_pval, 6),
        }

    retrain_recommended = (not insufficient) and (
        critical_count >= 1 or moderate_count >= 2
    )

    return {
        "overall_status": (
            "insufficient_data"
            if insufficient
            else "drift_detected"
            if retrain_recommended
            else "healthy"
        ),
        "retrain_recommended": retrain_recommended,
        "critical_features": critical_count,
        "moderate_features": moderate_count,
        "features": feature_reports,
    }
