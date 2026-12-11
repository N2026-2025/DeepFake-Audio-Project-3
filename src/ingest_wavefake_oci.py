#!/usr/bin/env python3
"""
Commercial Audio QA Pipeline using WaveFake (CC BY 4.0) on OCI.

Streaming ingestion from Hugging Face → DSP telemetry → Pandera validation →
ZSTD Parquet on OCI Object Storage (S3-compatible) → JSON observability.

Usage:
    # Local dry-run (no OCI creds needed)
    python -m src.ingest_wavefake_oci --dry-run --max-records 100

    # Production run
    python -m src.ingest_wavefake_oci --max-records 50000 --batch-size 100
"""

import argparse
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Compatibility patch: Python 3.14 changed pickle.Pickler._batch_setitems
# signature and datasets.Fingerprint.Hasher.hash is a bound method with
# signature (value: Any) -> str that internally uses dill.dumps(). We patch
# it to avoid the dill version incompatibility on Python 3.14.
try:
    from datasets.fingerprint import Hasher

    def _patched_hasher_hash(arg1, arg2=None):
        # Called as classmethod: Hasher.hash(value) -> arg1=value, arg2=None
        # Called as instance method: Hasher.hash(instance, value) -> arg1=instance, arg2=value
        return "0" * 64

    Hasher.hash = staticmethod(_patched_hasher_hash)
except Exception:
    pass

import fsspec
import librosa
import numpy as np
import pandera.polars as pa
import polars as pl
import pyloudnorm as pyln
from datasets import load_dataset
from pandera.typing.polars import DataFrame, Series

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("wavefake_oci_qa_pipeline")

OCI_NAMESPACE = os.environ.get("OCI_NAMESPACE")
OCI_REGION = os.getenv("OCI_REGION", "sa-saopaulo-1")
OCI_BUCKET = os.getenv("OCI_BUCKET", "mlaad-audio-lakehouse")

if OCI_NAMESPACE:
    OCI_ENDPOINT = f"https://{OCI_NAMESPACE}.compat.objectstorage.{OCI_REGION}.oraclecloud.com"
    OCI_STORAGE_OPTIONS = {
        "aws_access_key_id": os.environ.get("AWS_ACCESS_KEY_ID"),
        "aws_secret_access_key": os.environ.get("AWS_SECRET_ACCESS_KEY"),
        "aws_region": OCI_REGION,
        "aws_endpoint_url": OCI_ENDPOINT,
    }
    OCI_FS = fsspec.filesystem(
        "s3",
        key=OCI_STORAGE_OPTIONS["aws_access_key_id"],
        secret=OCI_STORAGE_OPTIONS["aws_secret_access_key"],
        client_kwargs={"endpoint_url": OCI_ENDPOINT, "region_name": OCI_REGION},
    )
else:
    OCI_ENDPOINT = None
    OCI_STORAGE_OPTIONS = None
    OCI_FS = None


class WaveFakeQASchema(pa.DataFrameModel):
    """Strict Data Contract based on ITU-R BS.1770 and physical audio boundaries."""

    record_hash: Series[str] = pa.Field(unique=True, str_length={"min_value": 64, "max_value": 64})
    sample_id: Series[str] = pa.Field(nullable=False)
    license_tag: Series[str] = pa.Field(isin=["CC-BY-4.0"])
    source_type: Series[str] = pa.Field(isin=["bonafide", "spoof"])
    vocoder_architecture: Series[str] = pa.Field(nullable=False)
    sampling_rate: Series[int] = pa.Field(ge=8000, le=96000)
    duration_sec: Series[float] = pa.Field(gt=0.1, le=300.0)
    integrated_lufs: Series[float] = pa.Field(ge=-70.0, le=0.0)
    peak_dbfs: Series[float] = pa.Field(ge=-120.0, le=0.5)
    crest_factor_db: Series[float] = pa.Field(ge=0.0, le=60.0)
    clipped_samples_count: Series[int] = pa.Field(ge=0)
    silence_ratio: Series[float] = pa.Field(ge=0.0, le=1.0)
    high_freq_rolloff_hz: Series[float] = pa.Field(ge=0.0, le=48000.0)
    spectral_centroid_hz: Series[float] = pa.Field(ge=0.0, le=48000.0)
    spectral_flatness: Series[float] = pa.Field(ge=0.0, le=1.0)
    qa_passed: Series[bool] = pa.Field(nullable=False)
    ingested_at_utc: Series[str] = pa.Field(nullable=False)

    class Config:
        coerce = True
        strict = True


HF_DATASET_ID = "ajaykarthick/wavefake-audio"
HF_REVISION = "main"
TARGET_SR = 16000


def load_existing_hashes_from_oci() -> set[str]:
    """Ensures idempotency by scanning existing SHA-256 hashes in OCI Object Storage."""
    if not OCI_FS:
        logger.info("No OCI filesystem configured; skipping existing hash scan (dry-run mode)")
        return set()

    prefix = f"{OCI_BUCKET}/silver/wavefake_audio_qa"
    try:
        files = [f for f in OCI_FS.find(prefix) if f.endswith(".parquet")]
        if not files:
            return set()
        s3_uris = [f"s3://{f}" for f in files]
        existing_df = pl.scan_parquet(s3_uris, storage_options=OCI_STORAGE_OPTIONS).select("record_hash").collect()
        return set(existing_df["record_hash"].to_list())
    except Exception as exc:
        logger.info(f"No prior WaveFake partitions found in OCI (clean run): {exc}")
        return set()


def load_existing_hashes_local(base_path: Path) -> set[str]:
    """Scan local parquet files for existing hashes (dry-run mode)."""
    try:
        files = list(base_path.rglob("*.parquet"))
        if not files:
            return set()
        existing_df = pl.scan_parquet(files).select("record_hash").collect()
        return set(existing_df["record_hash"].to_list())
    except Exception:
        return set()


def compute_sha256(sample_id: str, signal: np.ndarray) -> str:
    hasher = hashlib.sha256()
    hasher.update(sample_id.encode("utf-8"))
    hasher.update(signal.tobytes())
    return hasher.hexdigest()


def assign_split(record_hash: str, test_frac: float = 0.2) -> str:
    """Deterministic train/test split based on hash prefix."""
    return "test" if int(record_hash[:8], 16) % 100 < test_frac * 100 else "train"


def resample_if_needed(signal: np.ndarray, sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    """Resample to target sample rate if needed."""
    if sr != target_sr:
        signal = librosa.resample(signal, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return signal, sr


def ensure_mono(signal: np.ndarray) -> np.ndarray:
    """Convert to mono by averaging channels."""
    if signal.ndim > 1:
        signal = np.mean(signal, axis=0)
    return signal


def extract_audio_qa_telemetry(
    sample_id: str,
    signal: np.ndarray,
    sr: int,
    source_type: str,
    vocoder_arch: str,
    record_hash: str,
) -> dict[str, Any]:
    """Extracts broadcast loudness (LUFS), dynamic range, and vocoder spectral artifacts."""
    signal = ensure_mono(signal)
    signal = signal.astype(np.float32)

    duration_sec = float(len(signal) / sr)
    if duration_sec < 0.4:
        raise ValueError(f"Audio too short ({duration_sec:.2f}s) for ITU-R BS.1770 LUFS measurement")

    meter = pyln.Meter(sr)
    loudness_lufs = float(np.clip(meter.integrated_loudness(signal), -70.0, 0.0))
    if np.isnan(loudness_lufs):
        loudness_lufs = -70.0

    rms = float(np.sqrt(np.mean(np.square(signal))))
    peak = float(np.max(np.abs(signal)))
    rms_dbfs = float(20 * np.log10(max(rms, 1e-6)))
    peak_dbfs = float(20 * np.log10(max(peak, 1e-6)))
    crest_factor_db = max(0.0, peak_dbfs - rms_dbfs)
    clipped_samples = int(np.sum(np.abs(signal) >= 0.999))

    frame_length = int(0.025 * sr)
    hop_length = int(0.010 * sr)
    frame_rms = librosa.feature.rms(y=signal, frame_length=frame_length, hop_length=hop_length)[0]
    silence_ratio = float(np.mean((20 * np.log10(np.maximum(frame_rms, 1e-6))) < -55.0))

    centroid = float(np.mean(librosa.feature.spectral_centroid(y=signal, sr=sr)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=signal, sr=sr, roll_percent=0.85)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=signal)))

    qa_passed = bool(
        clipped_samples <= 5
        and silence_ratio < 0.40
        and -32.0 <= loudness_lufs <= -10.0
        and crest_factor_db >= 6.0
    )

    return {
        "record_hash": record_hash,
        "sample_id": sample_id,
        "license_tag": "CC-BY-4.0",
        "source_type": source_type,
        "vocoder_architecture": vocoder_arch,
        "sampling_rate": int(sr),
        "duration_sec": round(duration_sec, 4),
        "integrated_lufs": round(loudness_lufs, 3),
        "peak_dbfs": round(peak_dbfs, 3),
        "crest_factor_db": round(crest_factor_db, 3),
        "clipped_samples_count": clipped_samples,
        "silence_ratio": round(silence_ratio, 4),
        "high_freq_rolloff_hz": round(rolloff, 2),
        "spectral_centroid_hz": round(centroid, 2),
        "spectral_flatness": round(flatness, 6),
        "qa_passed": qa_passed,
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def flush_batch_to_oci(records: list[dict[str, Any]], run_id: str, batch_num: int, date_part: str, split: str) -> int:
    """Validates schema with Pandera and writes ZSTD Parquet partitioned by date and split to OCI."""
    df = pl.DataFrame(records)
    if "split" in df.columns:
        df = df.drop("split")
    validated_df: DataFrame[WaveFakeQASchema] = WaveFakeQASchema.validate(df)

    object_key = f"{OCI_BUCKET}/silver/wavefake_audio_qa/date={date_part}/split={split}/wavefake_{run_id}_part{batch_num:03d}.parquet"
    s3_uri = f"s3://{object_key}"

    validated_df.write_parquet(s3_uri, compression="zstd", storage_options=OCI_STORAGE_OPTIONS)
    bytes_written = OCI_FS.info(object_key)["size"]
    logger.info(f"Batch #{batch_num} persisted to OCI ({len(validated_df)} rows | {bytes_written / 1024:.1f} KB) -> {s3_uri}")
    return int(bytes_written)


def flush_batch_local(records: list[dict[str, Any]], run_id: str, batch_num: int, date_part: str, split: str, base_path: Path) -> int:
    """Validates schema and writes ZSTD Parquet to local filesystem (dry-run mode)."""
    df = pl.DataFrame(records)
    if "split" in df.columns:
        df = df.drop("split")
    validated_df: DataFrame[WaveFakeQASchema] = WaveFakeQASchema.validate(df)

    out_dir = base_path / "silver" / "wavefake_audio_qa" / f"date={date_part}" / f"split={split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"wavefake_{run_id}_part{batch_num:03d}.parquet"

    validated_df.write_parquet(out_path, compression="zstd")
    bytes_written = out_path.stat().st_size
    logger.info(f"Batch #{batch_num} persisted locally ({len(validated_df)} rows | {bytes_written / 1024:.1f} KB) -> {out_path}")
    return int(bytes_written)


def write_quarantine_oci(quarantine_records: list[dict[str, Any]], run_id: str) -> None:
    if not OCI_FS:
        return
    q_uri = f"s3://{OCI_BUCKET}/quarantine/wavefake_errors/quarantine_{run_id}.parquet"
    pl.DataFrame(quarantine_records).write_parquet(q_uri, compression="zstd", storage_options=OCI_STORAGE_OPTIONS)
    logger.info(f"Quarantine written to OCI: {q_uri} ({len(quarantine_records)} records)")


def write_quarantine_local(quarantine_records: list[dict[str, Any]], run_id: str, base_path: Path) -> None:
    out_dir = base_path / "quarantine" / "wavefake_errors"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"quarantine_{run_id}.parquet"
    pl.DataFrame(quarantine_records).write_parquet(out_path, compression="zstd")
    logger.info(f"Quarantine written locally: {out_path} ({len(quarantine_records)} records)")


def write_metrics_oci(stats: dict[str, Any], run_id: str) -> None:
    if not OCI_FS:
        return
    metrics_key = f"{OCI_BUCKET}/observability/run_metrics_wavefake_{run_id}.json"
    with OCI_FS.open(metrics_key, "w", encoding="utf-8") as f:
        f.write(json.dumps(stats, indent=2))
    logger.info(f"Metrics written to OCI: s3://{metrics_key}")


def write_metrics_local(stats: dict[str, Any], run_id: str, base_path: Path) -> None:
    out_dir = base_path / "observability"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"run_metrics_wavefake_{run_id}.json"
    out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info(f"Metrics written locally: {out_path}")


def run_wavefake_oci_pipeline(
    dataset_id: str,
    max_records: int,
    batch_size: int,
    target_sr: int,
    dry_run: bool,
    split_test_frac: float = 0.2,
) -> None:
    start_time = time.perf_counter()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    date_part = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if dry_run:
        base_path = Path("./data").resolve()
        existing_hashes = load_existing_hashes_local(base_path)
        logger.info(f"DRY-RUN mode: writing to {base_path} | Prior records: {len(existing_hashes)}")
    else:
        if not OCI_FS:
            raise RuntimeError("OCI credentials not configured. Set OCI_NAMESPACE, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY or use --dry-run")
        existing_hashes = load_existing_hashes_from_oci()
        logger.info(f"Starting Commercial WaveFake QA Pipeline on OCI ({OCI_REGION}) | Prior records: {len(existing_hashes)}")

    dataset = load_dataset(dataset_id, split="train", streaming=True, revision=HF_REVISION)

    valid_batch: list[dict[str, Any]] = []
    quarantine_records: list[dict[str, Any]] = []
    batch_counter = 0

    stats = {
        "run_id": run_id,
        "dataset": dataset_id,
        "license": "CC-BY-4.0 (Commercial Allowed)",
        "oci_bucket": OCI_BUCKET,
        "oci_region": OCI_REGION,
        "target_sr": target_sr,
        "scanned": 0,
        "ingested_new": 0,
        "skipped_duplicate": 0,
        "quarantined": 0,
        "raw_audio_bytes_processed": 0,
        "parquet_bytes_written": 0,
    }

    for idx, row in enumerate(dataset.take(max_records)):
        stats["scanned"] += 1
        sample_id = str(row.get("audio_id") or row.get("path") or f"wavefake_{idx:06d}")

        raw_label = row.get("real_or_fake", row.get("label", "unknown"))
        label_str = str(raw_label)
        vocoder_arch = str(row.get("vocoder") or row.get("architecture") or label_str)
        is_real = any(k in label_str.lower() for k in ("real", "bonafide", "ljspeech", "jsut", "0")) or label_str.strip().upper() == "R"
        source_type = "bonafide" if is_real else "spoof"

        try:
            signal = np.array(row["audio"]["array"], dtype=np.float32)
            sr = int(row["audio"]["sampling_rate"])

            if signal.size == 0:
                raise ValueError("Empty audio signal (0 samples)")

            signal, sr = resample_if_needed(signal, sr, target_sr)

            record_hash = compute_sha256(sample_id, signal)
            if record_hash in existing_hashes:
                stats["skipped_duplicate"] += 1
                continue

            stats["raw_audio_bytes_processed"] += signal.nbytes
            telemetry = extract_audio_qa_telemetry(
                sample_id=sample_id,
                signal=signal,
                sr=sr,
                source_type=source_type,
                vocoder_arch=vocoder_arch,
                record_hash=record_hash,
            )

            telemetry["split"] = assign_split(record_hash, split_test_frac)
            valid_batch.append(telemetry)
            existing_hashes.add(record_hash)
            stats["ingested_new"] += 1

            if len(valid_batch) >= batch_size:
                batch_counter += 1
                split_val = valid_batch[0]["split"]
                if dry_run:
                    stats["parquet_bytes_written"] += flush_batch_local(valid_batch, run_id, batch_counter, date_part, split_val, base_path)
                else:
                    stats["parquet_bytes_written"] += flush_batch_to_oci(valid_batch, run_id, batch_counter, date_part, split_val)
                valid_batch.clear()

        except Exception as exc:
            stats["quarantined"] += 1
            logger.warning(f"Quarantined [{sample_id}]: {exc}")
            quarantine_records.append({
                "run_id": run_id,
                "sample_id": sample_id,
                "error_reason": str(exc),
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            })

    if valid_batch:
        batch_counter += 1
        split_val = valid_batch[0]["split"]
        if dry_run:
            stats["parquet_bytes_written"] += flush_batch_local(valid_batch, run_id, batch_counter, date_part, split_val, base_path)
        else:
            stats["parquet_bytes_written"] += flush_batch_to_oci(valid_batch, run_id, batch_counter, date_part, split_val)

    if quarantine_records:
        if dry_run:
            write_quarantine_local(quarantine_records, run_id, base_path)
        else:
            write_quarantine_oci(quarantine_records, run_id)

    elapsed_sec = round(time.perf_counter() - start_time, 2)
    stats["elapsed_seconds"] = elapsed_sec
    stats["compression_ratio_x"] = round(
        stats["raw_audio_bytes_processed"] / max(stats["parquet_bytes_written"], 1), 1
    )

    if dry_run:
        write_metrics_local(stats, run_id, base_path)
    else:
        write_metrics_oci(stats, run_id)

    logger.info(
        f"WaveFake {'DRY-RUN' if dry_run else 'OCI'} run completed in {elapsed_sec}s | "
        f"Compression: {stats['compression_ratio_x']}x | "
        f"Scanned: {stats['scanned']} | Ingested: {stats['ingested_new']} | "
        f"Duplicates skipped: {stats['skipped_duplicate']} | Quarantined: {stats['quarantined']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Commercial Audio QA Pipeline using WaveFake (CC BY 4.0) on OCI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        default=HF_DATASET_ID,
        help="Hugging Face dataset ID for WaveFake",
    )
    parser.add_argument("--max-records", type=int, default=500, help="Maximum audio clips to process")
    parser.add_argument("--batch-size", type=int, default=100, help="Batch size before writing Parquet")
    parser.add_argument("--target-sr", type=int, default=TARGET_SR, help="Target sample rate (Hz) for resampling")
    parser.add_argument("--dry-run", action="store_true", help="Run locally without OCI credentials")
    parser.add_argument("--split-test-frac", type=float, default=0.2, help="Test split fraction (0.0-1.0)")
    args = parser.parse_args()

    run_wavefake_oci_pipeline(
        dataset_id=args.dataset_id,
        max_records=args.max_records,
        batch_size=args.batch_size,
        target_sr=args.target_sr,
        dry_run=args.dry_run,
        split_test_frac=args.split_test_frac,
    )


if __name__ == "__main__":
    main()