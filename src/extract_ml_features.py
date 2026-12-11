"""ML feature extraction from DSP telemetry for deepfake audio detection."""

import polars as pl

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

TARGET_COLUMN = "source_type"

TARGET_LABEL_BONAFIDE = "bonafide"
TARGET_LABEL_SPOOF = "spoof"


def load_ml_dataset(parquet_paths: list[str]) -> pl.DataFrame:
    """Load multiple parquet telemetry files into a single Polars DataFrame."""
    if not parquet_paths:
        raise ValueError("No parquet paths provided")

    frames = [pl.read_parquet(path) for path in parquet_paths]
    return pl.concat(frames, how="vertical_relaxed")


def is_spoof(source_type: str) -> int:
    return 1 if source_type == TARGET_LABEL_SPOOF else 0


def get_target(df: pl.DataFrame) -> list[int]:
    return [1 if s == TARGET_LABEL_SPOOF else 0 for s in df[TARGET_COLUMN].to_list()]


def get_vocoder_column(df: pl.DataFrame) -> list[str]:
    return df[CATEGORICAL_FEATURE].to_list()


def ml_feature_columns(df: pl.DataFrame) -> list[str]:
    """Feature column list: numeric telemetry columns present in the schema."""
    return [c for c in ML_NUMERIC_FEATURES if c in df.columns]