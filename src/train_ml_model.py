#!/usr/bin/env python3
"""
Train deepfake audio detection model on WaveFake DSP telemetry.

Usage:
    python -m src.train_ml_model --data-root data/silver/wavefake_audio_qa \
        --model-out model.pkl --metrics-out metrics.json --report-out reports/ml_evaluation_report.md
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.extract_ml_features import (
    load_ml_dataset,
    get_target,
    get_vocoder_column,
    ml_feature_columns,
    TARGET_LABEL_BONAFIDE,
    TARGET_LABEL_SPOOF,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_ml_model")


def discover_parquet_by_split(data_root: Path) -> dict[str, list[str]]:
    """Find parquet files grouped by split directory (train/test)."""
    parquet_files = list(data_root.rglob("*.parquet"))
    result = {"train": [], "test": []}
    for f in parquet_files:
        parts = f.parts
        split_part = next((p for p in parts if p.startswith("split=")), None)
        if split_part:
            split_name = split_part.split("=")[1]
            if split_name in result:
                result[split_name].append(str(f))
            else:
                logger.warning(f"Unknown split '{split_name}' in {f}, ignoring")
        else:
            logger.warning(f"No split= found in path {f}, ignoring")
    return result


def assign_split_from_hash(record_hash: str, test_frac: float = 0.2) -> str:
    """Deterministic train/test split based on hash prefix."""
    return "test" if int(record_hash[:8], 16) % 100 < test_frac * 100 else "train"


def prepare_xy(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Convert telemetry DataFrame to (X, y, feature_names) for sklearn."""
    numeric_cols = ml_feature_columns(df)
    X_numeric = df.select(numeric_cols).to_numpy()
    vocoder_col = get_vocoder_column(df)
    y = np.array(get_target(df))
    feature_names = numeric_cols + [f"vocoder_{v}" for v in sorted(set(vocoder_col))]
    return X_numeric, vocoder_col, y, feature_names


def build_pipeline(vocoders: list[str]) -> Pipeline:
    """Build sklearn pipeline: ColumnTransformer -> RandomForestClassifier."""
    numeric_features = [c for c in ML_NUMERIC_FEATURES]
    categorical_features = [CATEGORICAL_FEATURE]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(range(len(numeric_features)))),
            (
                "cat",
                OneHotEncoder(categories=[sorted(vocoders)], handle_unknown="ignore", sparse_output=False),
                [len(numeric_features)],  # column index for vocoder
            ),
        ],
        remainder="drop",
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


ML_NUMERIC_FEATURES = [
    "integrated_lufs",
    "peak_dbfs",
    "crest_factor_db",
    "clipped_samples_count",
    "silence_ratio",
    "high_freq_rolloff_hz",
    "spectral_centroid_hz",
    "spectral_flatness",
]
CATEGORICAL_FEATURE = "vocoder_architecture"


def evaluate_model(
    pipeline: Pipeline, X_test: np.ndarray, y_test: np.ndarray, feature_names: list[str]
) -> dict[str, Any]:
    """Compute comprehensive evaluation metrics."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    eer_idx = np.argmin(np.abs(fpr - (1 - tpr)))
    eer = (fpr[eer_idx] + (1 - tpr[eer_idx])) / 2
    eer_threshold = thresholds[eer_idx]

    auc = roc_auc_score(y_test, y_proba)
    accuracy = accuracy_score(y_test, y_pred)

    # Feature importances (aggregate one-hot vocoder back to single feature)
    rf = pipeline.named_steps["classifier"]
    importances = rf.feature_importances_

    # Map importances to original feature names (numeric + one-hot expanded)
    # OneHotEncoder creates len(vocoders) columns for the single categorical feature
    # We don't have the exact vocoder list here; approximate by distributing vocoder importance
    # For report, we can just log the top numeric importances.

    return {
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "eer": float(eer),
        "eer_threshold": float(eer_threshold),
        "auc_roc": float(auc),
        "accuracy": float(accuracy),
        "classification_report": classification_report(
            y_test, y_pred, target_names=[TARGET_LABEL_BONAFIDE, TARGET_LABEL_SPOOF], output_dict=True
        ),
        "feature_importances": {
            name: float(imp) for name, imp in zip(feature_names, importances)
        },
        "n_test_samples": int(len(y_test)),
        "n_spoof": int(np.sum(y_test)),
        "n_bonafide": int(len(y_test) - np.sum(y_test)),
    }


def evaluate_per_vocoder(
    pipeline: Pipeline, df_test: pl.DataFrame, X_test_numeric: np.ndarray, vocoder_test: list[str]
) -> dict[str, dict[str, float]]:
    """Evaluate model per vocoder architecture."""
    results = {}
    for vocoder in sorted(set(vocoder_test)):
        mask = np.array([v == vocoder for v in vocoder_test])
        if mask.sum() == 0:
            continue
        X_v = X_test_numeric[mask]
        # Build full X_test with vocoder column
        X_v_full = np.hstack([X_v, np.full((X_v.shape[0], 1), vocoder, dtype=object)])
        y_v = np.array([1 if s == "spoof" else 0 for s in df_test.filter(mask)["source_type"].to_list()])
        if len(np.unique(y_v)) < 2:
            continue
        y_proba = pipeline.predict_proba(X_v_full)[:, 1]
        auc = roc_auc_score(y_v, y_proba)
        fpr, tpr, _ = roc_curve(y_v, y_proba)
        eer = float((fpr[np.argmin(np.abs(fpr - (1 - tpr)))] + (1 - tpr[np.argmin(np.abs(fpr - (1 - tpr)))])) / 2)
        results[vocoder] = {"auc": float(auc), "eer": eer, "n_samples": int(mask.sum())}
    return results


def write_report(metrics: dict[str, Any], report_path: Path) -> None:
    """Write markdown evaluation report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# WaveFake Deepfake Audio Detection — Evaluation Report\n\n")
        f.write(f"**Generated:** {datetime.now().isoformat()}\n\n")
        f.write("## Overall Metrics\n\n")
        f.write(f"- **AUC-ROC:** {metrics['auc_roc']:.4f}\n")
        f.write(f"- **EER:** {metrics['eer']:.4f} (threshold: {metrics['eer_threshold']:.4f})\n")
        f.write(f"- **Accuracy:** {metrics['accuracy']:.4f}\n")
        f.write(f"- **Test samples:** {metrics['n_test_samples']} (spoof: {metrics['n_spoof']}, bonafide: {metrics['n_bonafide']})\n\n")

        f.write("## Confusion Matrix\n\n")
        cm = metrics["confusion_matrix"]
        f.write("| | Predicted Bonafide | Predicted Spoof |\n")
        f.write("|---|---|---|\n")
        f.write(f"| Actual Bonafide | {cm['tn']} | {cm['fp']} |\n")
        f.write(f"| Actual Spoof | {cm['fn']} | {cm['tp']} |\n\n")

        f.write("## Per-Vocoder Performance\n\n")
        f.write("| Vocoder | AUC | EER | Samples |\n")
        f.write("|---|---|---|---|\n")
        for voc, vals in metrics.get("per_vocoder", {}).items():
            f.write(f"| {voc} | {vals['auc']:.4f} | {vals['eer']:.4f} | {vals['n_samples']} |\n")
        f.write("\n")

        f.write("## Feature Importances (Top 15)\n\n")
        importances = metrics.get("feature_importances", {})
        sorted_importances = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:15]
        f.write("| Feature | Importance |\n")
        f.write("|---|---|\n")
        for name, imp in sorted_importances:
            f.write(f"| {name} | {imp:.6f} |\n")
        f.write("\n")

        f.write("---\n*Report generated by `src/train_ml_model.py`*\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train deepfake audio detection model on WaveFake DSP telemetry",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/silver/wavefake_audio_qa"),
        help="Root directory containing date=*/split=*/*.parquet",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("model.pkl"),
        help="Output path for trained model (joblib)",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=Path("metrics.json"),
        help="Output path for evaluation metrics (JSON)",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=Path("reports/ml_evaluation_report.md"),
        help="Output path for markdown evaluation report",
    )
    parser.add_argument(
        "--test-frac",
        type=float,
        default=0.2,
        help="Test split fraction if no test parquet exists",
    )
    parser.add_argument(
        "--force-split",
        action="store_true",
        help="Ignore existing train/test directories and re-split all data by hash",
    )
    args = parser.parse_args()

    if not args.data_root.exists():
        logger.error(f"Data root not found: {args.data_root}")
        return 1

    # Discover data
    splits = discover_parquet_by_split(args.data_root)
    logger.info(f"Found {len(splits['train'])} train files, {len(splits['test'])} test files")

    # Load train data
    if not splits["train"]:
        logger.error("No training data found (need split=train parquet files)")
        return 1

    df_train = load_ml_dataset(splits["train"])
    logger.info(f"Train samples: {df_train.height}")

    # Load or derive test data
    if splits["test"] and not args.force_split:
        df_test = load_ml_dataset(splits["test"])
        logger.info(f"Test samples: {df_test.height}")
    else:
        logger.info("No test split found; deriving test split from train using hash")
        df_train["split"] = df_train["record_hash"].apply(lambda h: assign_split_from_hash(h, args.test_frac))
        df_test = df_train.filter(pl.col("split") == "test")
        df_train = df_train.filter(pl.col("split") == "train")
        df_train = df_train.drop("split")
        df_test = df_test.drop("split")
        logger.info(f"Derived train: {df_train.height}, test: {df_test.height}")

    if df_test.height == 0:
        logger.error("No test samples available")
        return 1

    # Prepare features
    X_train_numeric, vocoder_train, y_train, feature_names = prepare_xy(df_train)
    X_test_numeric, vocoder_test, y_test, _ = prepare_xy(df_test)

    # Combine numeric + vocoder column for pipeline
    X_train = np.hstack([X_train_numeric, np.array(vocoder_train, dtype=object).reshape(-1, 1)])
    X_test = np.hstack([X_test_numeric, np.array(vocoder_test, dtype=object).reshape(-1, 1)])

    # Get all vocoder classes from train
    all_vocoders = sorted(set(vocoder_train))

    # Build and train pipeline
    pipeline = build_pipeline(all_vocoders)
    logger.info("Training RandomForest pipeline...")
    pipeline.fit(X_train, y_train)

    # Evaluate
    logger.info("Evaluating on test set...")
    metrics = evaluate_model(pipeline, X_test, y_test, feature_names)
    metrics["per_vocoder"] = evaluate_per_vocoder(pipeline, df_test, X_test_numeric, vocoder_test)

    # Save model
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.model_out)
    logger.info(f"Model saved to {args.model_out}")

    # Save metrics
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {args.metrics_out}")

    # Write report
    write_report(metrics, args.report_out)
    logger.info(f"Report saved to {args.report_out}")

    # Print summary
    print("\n=== Training Summary ===")
    print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"EER:     {metrics['eer']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Test samples: {metrics['n_test_samples']}")
    print("=========================\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())