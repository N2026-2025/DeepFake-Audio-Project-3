"""Operational metrics collection and data drift detection."""

import json
import logging
from collections import deque
from pathlib import Path
from typing import Any, Deque

import numpy as np
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("metrics_collector")

DEFAULT_DRIFT_WINDOW = 1000
DEFAULT_DRIFT_P_THRESHOLD = 0.01


class MetricsCollector:
    """Collects request latency/throughput metrics and runs KS drift detection."""

    def __init__(self, window: int = DEFAULT_DRIFT_WINDOW, baseline_window: int = DEFAULT_DRIFT_WINDOW):
        self.window = window
        self.latencies: Deque[float] = deque(maxlen=window)
        self.request_count = 0
        self.error_count = 0
        self.feature_samples: Deque[dict[str, Any]] = deque(maxlen=window)
        self.baseline_features: list[dict[str, Any]] = []
        self.baseline_loaded = False
        self._baseline_arrays: dict[str, np.ndarray] = {}

    def observe(self, latency_ms: float, features: dict[str, Any], error: bool = False) -> None:
        self.latencies.append(float(latency_ms))
        self.request_count += 1
        if error:
            self.error_count += 1
        if features:
            self.feature_samples.append(features)

    def load_baseline(self, features: list[dict[str, Any]]) -> None:
        """Load the training baseline feature set for drift detection."""
        self.baseline_features = features
        self.baseline_loaded = True
        # Pre-compute arrays per numeric feature
        import polars as pl

        df = pl.DataFrame(self.baseline_features)
        for col in [
            "integrated_lufs",
            "peak_dbfs",
            "crest_factor_db",
            "clipped_samples_count",
            "silence_ratio",
            "high_freq_rolloff_hz",
            "spectral_centroid_hz",
            "spectral_flatness",
        ]:
            if col in df.columns:
                self._baseline_arrays[col] = df[col].to_numpy(dtype=float)

    def check_drift(self) -> list[str]:
        """Run KS test per numeric feature vs baseline; return list of drifted features."""
        if not self.baseline_loaded or not self.baseline_features:
            return []

        if not self.feature_samples:
            return []

        current: dict[str, np.ndarray] = {}
        import polars as pl

        df_cur = pl.DataFrame(list(self.feature_samples))
        for col in self._baseline_arrays.keys():
            if col in df_cur.columns:
                current[col] = df_cur[col].to_numpy(dtype=float)

        drifted = []
        for col, baseline in self._baseline_arrays.items():
            if col not in current:
                continue
            cur = current[col]
            if len(baseline) < 2 or len(cur) < 2:
                continue
            p_value = stats.ks_2samp(baseline, cur).pvalue
            if p_value < DEFAULT_DRIFT_P_THRESHOLD:
                drifted.append(col)
                logger.warning(f"Drift detected on feature {col}: p={p_value:.4f}")
        return drifted

    def p95_latency_ms(self) -> float:
        if not self.latencies:
            return 0.0
        return float(np.percentile(list(self.latencies), 95))

    def avg_latency_ms(self) -> float:
        if not self.latencies:
            return 0.0
        return float(np.mean(list(self.latencies)))

    def snapshot(self) -> dict[str, Any]:
        drift = self.check_drift()
        return {
            "request_count": self.request_count,
            "error_count": self.error_count,
            "avg_latency_ms": round(self.avg_latency_ms(), 3),
            "p95_latency_ms": round(self.p95_latency_ms(), 3),
            "drift_alert": len(drift) > 0,
            "drifted_features": drift,
            "model_version": "v1",
            "sample_count": len(self.feature_samples),
            "baseline_loaded": self.baseline_loaded,
        }


def load_baseline_from_json(path: str) -> list[dict[str, Any]]:
    """Load baseline feature samples from a JSON file (optional)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return data.get("baseline", [])


def baseline_from_parquet(parquet_path: str) -> list[dict[str, Any]]:
    """Load baseline feature dicts from a parquet file."""
    import polars as pl

    df = pl.read_parquet(parquet_path)
    return df.to_dicts()


if __name__ == "__main__":
    import sys

    # Simple CLI: load baseline from parquet, snapshot current (empty)
    coll = MetricsCollector()
    if len(sys.argv) >= 2:
        coll.load_baseline(baseline_from_parquet(sys.argv[1]))
    print(json.dumps(coll.snapshot(), indent=2))
