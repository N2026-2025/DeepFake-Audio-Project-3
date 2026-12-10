import argparse
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

import fsspec
import librosa
import numpy as np
import pandera.polars as pa
import polars as pl
import pyloudnorm as pyln
from datasets import load_dataset
from pandera.typing.polars import DataFrame, Series

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("wavefake_oci_qa_pipeline")

# Oracle Cloud Infrastructure (S3 Compatibility API)
OCI_NAMESPACE = os.environ["OCI_NAMESPACE"]
OCI_REGION = os.getenv("OCI_REGION", "sa-saopaulo-1")
OCI_BUCKET = os.getenv("OCI_BUCKET", "mlaad-audio-lakehouse")
OCI_ENDPOINT = f"https://{OCI_NAMESPACE}.compat.objectstorage.{OCI_REGION}.oraclecloud.com"

OCI_STORAGE_OPTIONS = {
    "aws_access_key_id": os.environ["AWS_ACCESS_KEY_ID"],
    "aws_secret_access_key": os.environ["AWS_SECRET_ACCESS_KEY"],
    "aws_region": OCI_REGION,
    "aws_endpoint_url": OCI_ENDPOINT,
}

OCI_FS = fsspec.filesystem(
    "s3",
    key=OCI_STORAGE_OPTIONS["aws_access_key_id"],
    secret=OCI_STORAGE_OPTIONS["aws_secret_access_key"],
    client_kwargs={"endpoint_url": OCI_ENDPOINT, "region_name": OCI_REGION},
)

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

def load_existing_hashes_from_oci() -> set[str]:
    """Ensures idempotency by scanning existing SHA-256 hashes in OCI Object Storage."""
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

def compute_sha256(sample_id: str, signal: np.ndarray) -> str:
    hasher = hashlib.sha256()
    hasher.update(sample_id.encode("utf-8"))
    hasher.update(signal.tobytes())
    return hasher.hexdigest()

def extract_audio_qa_telemetry(
    sample_id: str,
    signal: np.ndarray,
    sr: int,
    source_type: str,
    vocoder_arch: str,
    record_hash: str,
) -> dict[str, Any]:
    """Extracts broadcast loudness (LUFS), dynamic range, and vocoder spectral artifacts."""
    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)
    signal = signal.astype(np.float32)

    duration_sec = float(len(signal) / sr)
    if duration_sec < 0.4:
        raise ValueError(f"Audio too short ({duration_sec:.2f}s) for ITU-R BS.1770 LUFS measurement")

    # 1. Broadcast Integrated Loudness (ITU-R BS.1770-4)
    meter = pyln.Meter(sr)
    loudness_lufs = float(np.clip(meter.integrated_loudness(signal), -70.0, 0.0))
    if np.isnan(loudness_lufs):
        loudness_lufs = -70.0

    # 2. RMS, Peak, Dynamic Range (Crest Factor) & Digital Clipping
    rms = float(np.sqrt(np.mean(np.square(signal))))
    peak = float(np.max(np.abs(signal)))
    rms_dbfs = float(20 * np.log10(max(rms, 1e-6)))
    peak_dbfs = float(20 * np.log10(max(peak, 1e-6)))
    crest_factor_db = max(0.0, peak_dbfs - rms_dbfs)
    clipped_samples = int(np.sum(np.abs(signal) >= 0.999))

    # 3. Dead Silence Ratio (< -55 dBFS frames)
    frame_rms = librosa.feature.rms(y=signal, frame_length=int(0.025 * sr), hop_length=int(0.010 * sr))[0]
    silence_ratio = float(np.mean((20 * np.log10(np.maximum(frame_rms, 1e-6))) < -55.0))

    # 4. Spectral Brightness, Roll-off & Vocoder Flatness
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=signal, sr=sr)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=signal, sr=sr, roll_percent=0.85)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=signal)))

    # Commercial QA Gate: Broadcast-compliant loudness, zero clipping, healthy dynamic range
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

def flush_batch_to_oci(records: list[dict[str, Any]], run_id: str, batch_num: int) -> int:
    """Validates schema with Pandera and writes ZSTD Parquet partitioned by date to OCI."""
    df = pl.DataFrame(records)
    validated_df: DataFrame[WaveFakeQASchema] = WaveFakeQASchema.validate(df)

    date_part = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    object_key = f"{OCI_BUCKET}/silver/wavefake_audio_qa/date={date_part}/wavefake_{run_id}_part{batch_num:03d}.parquet"
    s3_uri = f"s3://{object_key}"

    validated_df.write_parquet(s3_uri, compression="zstd", storage_options=OCI_STORAGE_OPTIONS)
    bytes_written = OCI_FS.info(object_key)["size"]
    logger.info(
        f"Batch #{batch_num} persisted to OCI ({len(validated_df)} rows | {bytes_written / 1024:.1f} KB) -> {s3_uri}"
    )
    return int(bytes_written)

def run_wavefake_oci_pipeline(dataset_id: str, max_records: int, batch_size: int) -> None:
    start_time = time.perf_counter()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    existing_hashes = load_existing_hashes_from_oci()
    logger.info(
        f"Starting Commercial WaveFake QA Pipeline on OCI ({OCI_REGION}) | Prior records: {len(existing_hashes)}"
    )

    dataset = load_dataset(dataset_id, split="train", streaming=True)

    label_names = None
    if hasattr(dataset, "features") and "label" in dataset.features:
        if hasattr(dataset.features["label"], "names"):
            label_names = dataset.features["label"].names

    valid_batch: list[dict[str, Any]] = []
    quarantine_records: list[dict[str, Any]] = []
    batch_counter = 0

    stats = {
        "run_id": run_id,
        "dataset": dataset_id,
        "license": "CC-BY-4.0 (Commercial Allowed)",
        "oci_bucket": OCI_BUCKET,
        "oci_region": OCI_REGION,
        "scanned": 0,
        "ingested_new": 0,
        "skipped_duplicate": 0,
        "quarantined": 0,
        "raw_audio_bytes_processed": 0,
        "parquet_bytes_written": 0,
    }

    for idx, row in enumerate(dataset.take(max_records)):
        stats["scanned"] += 1
        sample_id = str(row.get("path", f"wavefake_{idx:06d}"))

        # Resolve vocoder / real label cleanly across Hugging Face mirrors
        raw_label = row.get("label", "unknown")
        label_str = (
            label_names[raw_label]
            if (label_names is not None and isinstance(raw_label, int))
            else str(raw_label)
        )
        vocoder_arch = str(row.get("vocoder") or row.get("architecture") or label_str)
        is_real = any(k in label_str.lower() for k in ("real", "bonafide", "ljspeech", "jsut", "0"))
        source_type = "bonafide" if is_real else "spoof"

        try:
            signal = np.array(row["audio"]["array"], dtype=np.float32)
            sr = int(row["audio"]["sampling_rate"])

            if signal.size == 0:
                raise ValueError("Empty audio signal (0 samples)")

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
            valid_batch.append(telemetry)
            existing_hashes.add(record_hash)
            stats["ingested_new"] += 1

            if len(valid_batch) >= batch_size:
                batch_counter += 1
                stats["parquet_bytes_written"] += flush_batch_to_oci(valid_batch, run_id, batch_counter)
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
stats["parquet_bytes_written"] += flush_batch_to_oci(valid_batch, run_id, batch_counter)
if quarantine_records:
q_uri = f"s3://{OCI_BUCKET}/quarantine/wavefake_errors/quarantine_{run_id}.parquet"
pl.DataFrame(quarantine_records).write_parquet(q_uri, compression="zstd", storage_options=OCI_STORAGE_OPTIONS)
elapsed_sec = round(time.perf_counter() - start_time, 2)
stats["elapsed_seconds"] = elapsed_sec
stats["compression_ratio_x"] = round(
stats["raw_audio_bytes_processed"] / max(stats["parquet_bytes_written"], 1), 1
)
metrics_key = f"{OCI_BUCKET}/observability/run_metrics_wavefake_{run_id}.json"
with OCI_FS.open(metrics_key, "w", encoding="utf-8") as f:
f.write(json.dumps(stats, indent=2))
logger.info(
f"WaveFake OCI run completed in {elapsed_sec}s | Compression: {stats['compression_ratio_x']}x | Report: s3://{metrics_key}"
)
if name == "main":
parser = argparse.ArgumentParser(description="Commercial Audio QA Pipeline using WaveFake (CC BY 4.0) on OCI")
parser.add_argument(
"--dataset-id",
type=str,
default="ajaykarthick/wavefake-audio",
help="Hugging Face dataset ID for WaveFake",
)
parser.add_argument("--max-records", type=int, default=500, help="Maximum audio clips to process")
parser.add_argument("--batch-size", type=int, default=100, help="Batch size before writing Parquet to OCI")
args = parser.parse_args()
run_wavefake_oci_pipeline(
dataset_id=args.dataset_id,
max_records=args.max_records,
batch_size=args.batch_size,
)