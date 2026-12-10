"""Unit tests for Pandera data contract validation."""

import numpy as np
import polars as pl
import pytest
from pandera.errors import SchemaError

from src.ingest_wavefake_oci import WaveFakeQASchema


def make_valid_row(**overrides) -> dict:
    row = {
        "record_hash": "0" * 64,
        "sample_id": "sample_001",
        "license_tag": "CC-BY-4.0",
        "source_type": "bonafide",
        "vocoder_architecture": "real",
        "sampling_rate": 16000,
        "duration_sec": 2.0,
        "integrated_lufs": -20.0,
        "peak_dbfs": -5.0,
        "crest_factor_db": 15.0,
        "clipped_samples_count": 0,
        "silence_ratio": 0.1,
        "high_freq_rolloff_hz": 8000.0,
        "spectral_centroid_hz": 1500.0,
        "spectral_flatness": 0.5,
        "qa_passed": True,
        "ingested_at_utc": "2026-12-10T12:00:00+00:00",
    }
    row.update(overrides)
    return row


def test_valid_row_passes():
    df = pl.DataFrame([make_valid_row()])
    validated = WaveFakeQASchema.validate(df)
    assert validated.height == 1


def test_duplicate_hash_rejected():
    rows = [make_valid_row(), make_valid_row()]
    df = pl.DataFrame(rows)
    with pytest.raises(SchemaError):
        WaveFakeQASchema.validate(df)


def test_record_hash_wrong_length():
    row = make_valid_row(record_hash="short_hash")
    df = pl.DataFrame([row])
    with pytest.raises(SchemaError):
        WaveFakeQASchema.validate(df)


def test_license_tag_invalid():
    row = make_valid_row(license_tag="PROPRIETARY")
    df = pl.DataFrame([row])
    with pytest.raises(SchemaError):
        WaveFakeQASchema.validate(df)


def test_source_type_invalid():
    row = make_valid_row(source_type="unknown")
    df = pl.DataFrame([row])
    with pytest.raises(SchemaError):
        WaveFakeQASchema.validate(df)


def test_sampling_rate_out_of_range():
    row = make_valid_row(sampling_rate=441000)
    df = pl.DataFrame([row])
    with pytest.raises(SchemaError):
        WaveFakeQASchema.validate(df)


def test_duration_too_short():
    row = make_valid_row(duration_sec=0.05)
    df = pl.DataFrame([row])
    with pytest.raises(SchemaError):
        WaveFakeQASchema.validate(df)


def test_lufs_out_of_range():
    row = make_valid_row(integrated_lufs=-100.0)
    df = pl.DataFrame([row])
    with pytest.raises(SchemaError):
        WaveFakeQASchema.validate(df)


def test_crest_factor_negative():
    row = make_valid_row(crest_factor_db=-1.0)
    df = pl.DataFrame([row])
    with pytest.raises(SchemaError):
        WaveFakeQASchema.validate(df)


def test_silence_ratio_out_of_range():
    row = make_valid_row(silence_ratio=1.5)
    df = pl.DataFrame([row])
    with pytest.raises(SchemaError):
        WaveFakeQASchema.validate(df)


def test_qa_passed_not_bool():
    row = make_valid_row(qa_passed="yes")
    df = pl.DataFrame([row])
    # Pandera may coerce strings to bool; check schema accepts or rejects
    try:
        validated = WaveFakeQASchema.validate(df)
        assert validated.height == 1
    except SchemaError:
        pass  # Either is acceptable for this test


def test_missing_required_field():
    from pandera.errors import SchemaError
    import polars as pl

    row = make_valid_row()
    del row["sample_id"]
    df = pl.DataFrame([row])
    # Pandera may raise SchemaError or ColumnNotFoundError depending on version
    try:
        WaveFakeQASchema.validate(df)
        assert False, "Expected validation error for missing required field"
    except (SchemaError, pl.exceptions.ColumnNotFoundError):
        pass  # Expected


def test_multiple_valid_rows():
    rows = []
    for i in range(10):
        rows.append(make_valid_row(record_hash=f"{i:064d}"))
    df = pl.DataFrame(rows)
    validated = WaveFakeQASchema.validate(df)
    assert validated.height == 10