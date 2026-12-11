#!/usr/bin/env python3
"""
FastAPI inference service for deepfake audio detection.

Endpoints:
  GET  /health   -> service liveness + model loaded state
  POST /infer    -> spoof probability score for a DSP telemetry record
  GET  /metrics  -> request latency & drift metrics
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.extract_ml_features import CATEGORICAL_FEATURE, ML_NUMERIC_FEATURES, is_spoof
from src.metrics_collector import MetricsCollector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("inference_api")

app = FastAPI(title="WaveFake Deepfake Audio Detection", version="1.0.0")

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "model.pkl"))
EER_THRESHOLD_PATH = Path(os.environ.get("EER_THRESHOLD_PATH", "metrics.json"))

# --- request/response schemas ---


class InferRequest(BaseModel):
    sample_id: str = Field(..., description="Unique sample identifier")
    integrated_lufs: float = Field(..., ge=-70.0, le=0.0)
    peak_dbfs: float = Field(..., ge=-120.0, le=0.5)
    crest_factor_db: float = Field(..., ge=0.0, le=60.0)
    clipped_samples_count: int = Field(..., ge=0)
    silence_ratio: float = Field(..., ge=0.0, le=1.0)
    high_freq_rolloff_hz: float = Field(..., ge=0.0, le=48000.0)
    spectral_centroid_hz: float = Field(..., ge=0.0, le=48000.0)
    spectral_flatness: float = Field(..., ge=0.0, le=1.0)
    vocoder_architecture: str = Field(..., description="Vocoder architecture label used at training")
    source_type: str | None = Field(None, description="Ground truth label (bonafide/spoof), optional")


class InferResponse(BaseModel):
    sample_id: str
    score: float = Field(..., ge=0.0, le=1.0, description="Probability the audio is spoof (deepfake)")
    risk_level: str = Field(..., description="low / medium / high based on EER threshold")
    model_version: str
    inference_ms: int
    risk_factors: dict[str, Any]


# --- shared metrics collector (operational metrics + drift) ---


metrics_collector = MetricsCollector()

# --- model loading ---


model: Any = None
model_version: str = "v1"
eer_threshold: float = 0.5


def load_model() -> None:
    global model, model_version, eer_threshold
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
        model_version = f"{MODEL_PATH.stem}:{datetime.now().strftime('%Y%m%d')}"
        logger.info(f"Model loaded from {MODEL_PATH}")
    else:
        model = None
        logger.warning(f"Model file not found at {MODEL_PATH}; /infer will return 503 until model is loaded")

    if EER_THRESHOLD_PATH.exists():
        try:
            with open(EER_THRESHOLD_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            eer_threshold = float(metrics.get("eer_threshold", 0.5))
            logger.info(f"EER threshold loaded: {eer_threshold:.4f}")
        except Exception as exc:
            logger.warning(f"Failed to load EER threshold: {exc}")
            eer_threshold = 0.5
    else:
        eer_threshold = 0.5


@app.on_event("startup")
def startup() -> None:
    load_model()


# --- endpoints ---


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if model is not None else "degraded",
        "model_loaded": model is not None,
        "model_version": model_version,
        "eer_threshold": eer_threshold,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    return metrics_collector.snapshot()


@app.post("/infer", response_model=InferResponse)
def infer(req: InferRequest) -> InferResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.perf_counter()
    try:
        numeric_values = [
            req.integrated_lufs,
            req.peak_dbfs,
            req.crest_factor_db,
            float(req.clipped_samples_count),
            req.silence_ratio,
            req.high_freq_rolloff_hz,
            req.spectral_centroid_hz,
            req.spectral_flatness,
        ]
        vocoder_values = [req.vocoder_architecture]

        X = np.hstack([np.array([numeric_values]), np.array([vocoder_values]).T.reshape(-1, 1)])

        proba = model.predict_proba(X)
        classes = model.classes_
        # classes_ order is [0, 1] where 0=bonafide, 1=spoof
        spoof_idx = list(classes).index(1) if 1 in classes else 1
        score = float(proba[0][spoof_idx])

        if score >= eer_threshold:
            risk_level = "high"
        elif score >= eer_threshold * 0.6:
            risk_level = "medium"
        else:
            risk_level = "low"

        elapsed_ms = int((time.perf_counter() - start) * 1000)

        risk_factors: dict[str, Any] = {
            "integrated_lufs": req.integrated_lufs,
            "peak_dbfs": req.peak_dbfs,
            "crest_factor_db": req.crest_factor_db,
            "clipped_samples_count": float(req.clipped_samples_count),
            "silence_ratio": req.silence_ratio,
            "high_freq_rolloff_hz": req.high_freq_rolloff_hz,
            "spectral_centroid_hz": req.spectral_centroid_hz,
            "spectral_flatness": req.spectral_flatness,
            CATEGORICAL_FEATURE: req.vocoder_architecture,
        }

        metrics_collector.observe(elapsed_ms, risk_factors, error=False)

        return InferResponse(
            sample_id=req.sample_id,
            score=score,
            risk_level=risk_level,
            model_version=model_version,
            inference_ms=elapsed_ms,
            risk_factors=risk_factors,
        )
    except Exception as exc:
        metrics_collector.observe(0.0, {}, error=True)
        raise HTTPException(status_code=500, detail=str(exc))