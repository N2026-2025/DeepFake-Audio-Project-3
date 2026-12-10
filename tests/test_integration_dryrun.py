"""Integration test for the dry-run pipeline using a mocked Hugging Face dataset."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest

import src.ingest_wavefake_oci as mod
from src.ingest_wavefake_oci import WaveFakeQASchema


def make_wavefake_row(idx: int, label: str, vocoder: str, duration_sec: float = 2.0) -> dict:
    """Create a synthetic WaveFake dataset row."""
    sr = 16000
    n_samples = int(sr * duration_sec)
    t = np.arange(n_samples) / sr
    signal = np.sin(2 * np.pi * 300 * t).astype(np.float32)  # 300 Hz tone

    return {
        "audio_id": f"clip_{idx:06d}.wav",
        "real_or_fake": label,
        "audio": {
            "array": signal,
            "sampling_rate": sr,
        },
    }


def mock_load_dataset(dataset_id, split="train", streaming=False, revision=None):
    """Create a fake streaming dataset generator."""
    rows = [
        make_wavefake_row(0, "bonafide", "HiFi-GAN"),  # bonafide
        make_wavefake_row(1, "WF1", "MelGAN"),         # spoof
        make_wavefake_row(2, "bonafide", "HiFi-GAN"),  # bonafide
        make_wavefake_row(3, "WF2", "WaveGlow"),       # spoof
        make_wavefake_row(4, "bonafide", "HiFi-GAN"),  # bonafide
        make_wavefake_row(5, "WF3", "ParallelWaveGAN"),# spoof
    ]

    class FakeFeatures:
        def __init__(self, names):
            self.names = names

    class ListDataset:
        def __init__(self, rows, label_names):
            self._rows = rows
            self.features = {"label": FakeFeatures(label_names)}

        def take(self, n):
            return iter(self._rows[:n])

        def __iter__(self):
            return iter(self._rows)

    label_names = ["ljspeech", "jsut", "aishell3", "spoof1", "spoof2", "spoof3"]
    return ListDataset(rows, label_names)


def test_dry_run_pipeline(tmp_path, monkeypatch):
    """Run pipeline in dry-run mode with mocked dataset."""
    monkeypatch.setattr(mod, "load_dataset", mock_load_dataset)

    # Change to tmp directory for isolated output
    old_cwd = Path.cwd()
    try:
        import os
        os.chdir(tmp_path)

        with patch("src.ingest_wavefake_oci.load_dataset", side_effect=mock_load_dataset):
            mod.run_wavefake_oci_pipeline(
                dataset_id="fake/dataset",
                max_records=10,
                batch_size=3,
                target_sr=16000,
                dry_run=True,
            )

        # Check outputs exist in tmp_path/data
        base = tmp_path / "data"
        metrics_files = list((base / "observability").glob("run_metrics_wavefake_*.json"))
        parquet_files = list(base.rglob("*.parquet"))
        assert len(metrics_files) == 1, f"Expected 1 metrics file, found {len(metrics_files)}"
        assert len(parquet_files) >= 1, "Expected parquet output files"

        # Verify metrics
        metrics = json.loads(metrics_files[0].read_text())
        assert metrics["scanned"] == 6
        assert metrics["ingested_new"] == 6
        assert metrics["skipped_duplicate"] == 0

        # Verify parquet schema
        for pf in parquet_files:
            if "silver" in str(pf):
                df = pl.read_parquet(pf)
                validated = WaveFakeQASchema.validate(df)
                assert validated.height > 0
    finally:
        os.chdir(old_cwd)


def test_dry_run_idempotent(tmp_path, monkeypatch):
    """Second dry-run should skip duplicates."""
    import os

    old_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)

        monkeypatch.setattr(mod, "load_dataset", mock_load_dataset)

        with patch("src.ingest_wavefake_oci.load_dataset", side_effect=mock_load_dataset):
            mod.run_wavefake_oci_pipeline(
                dataset_id="fake/dataset",
                max_records=10,
                batch_size=100,
                target_sr=16000,
                dry_run=True,
            )

        with patch("src.ingest_wavefake_oci.load_dataset", side_effect=mock_load_dataset):
            mod.run_wavefake_oci_pipeline(
                dataset_id="fake/dataset",
                max_records=10,
                batch_size=100,
                target_sr=16000,
                dry_run=True,
            )

        base = tmp_path / "data"
        metrics_files = list((base / "observability").glob("run_metrics_wavefake_*.json"))
        assert len(metrics_files) >= 1

        # Second run should have skipped duplicates
        latest = sorted(metrics_files)[-1]
        metrics = json.loads(latest.read_text())
        assert metrics["skipped_duplicate"] > 0
        assert metrics["ingested_new"] == 0
    finally:
        os.chdir(old_cwd)


def test_quarantine_on_bad_audio(tmp_path, monkeypatch):
    """Rows with invalid audio (too short) should be quarantined."""
    import os

    old_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)

        def bad_row(idx):
            row = make_wavefake_row(idx, "bonafide", "real")
            # Make it too short (0.1s)
            row["audio"]["array"] = row["audio"]["array"][:1600]
            row["audio"]["sampling_rate"] = 16000
            return row

        class FakeFeatures:
            def __init__(self, names):
                self.names = names

        class BadListDataset2:
            def __init__(self):
                self.features = {"label": FakeFeatures(["ljspeech", "jsut"])}

            def take(self, n):
                return iter([bad_row(0), make_wavefake_row(1, "bonafide", "real")])

        with patch("src.ingest_wavefake_oci.load_dataset", return_value=BadListDataset2()):
            mod.run_wavefake_oci_pipeline(
                dataset_id="fake/dataset",
                max_records=10,
                batch_size=100,
                target_sr=16000,
                dry_run=True,
            )

        base = tmp_path / "data"
        # Quarantine file should exist
        q_files = list((base / "quarantine").rglob("*.parquet"))
        assert len(q_files) == 1, f"Expected quarantine file, found {len(q_files)}"

        # Silver should have only the good record
        silver_files = list((base / "silver").rglob("*.parquet"))
        assert len(silver_files) == 1
        df = pl.read_parquet(silver_files[0])
        assert df.height == 1
        assert df["sample_id"].to_list()[0] == "clip_000001.wav"
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    pytest.main([__file__])