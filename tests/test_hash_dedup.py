"""Unit tests for SHA-256 record hashing and split assignment."""

import hashlib
import numpy as np

from src.ingest_wavefake_oci import assign_split, compute_sha256


def test_compute_sha256_deterministic():
    sample_id = "sample_001"
    signal = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    h1 = compute_sha256(sample_id, signal)
    h2 = compute_sha256(sample_id, signal)

    assert h1 == h2
    assert len(h1) == 64


def test_compute_sha256_different_signals():
    sample_id = "sample_001"
    sig1 = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    sig2 = np.array([0.1, -0.2, 0.4], dtype=np.float32)

    h1 = compute_sha256(sample_id, sig1)
    h2 = compute_sha256(sample_id, sig2)

    assert h1 != h2


def test_compute_sha256_matches_manual():
    sample_id = "manual_test"
    signal = np.array([0.5, 0.5], dtype=np.float32)

    expected = hashlib.sha256()
    expected.update(sample_id.encode("utf-8"))
    expected.update(signal.tobytes())

    assert compute_sha256(sample_id, signal) == expected.hexdigest()


def test_assign_split_returns_valid_split():
    result = assign_split("a" * 64)
    assert result in ("train", "test")


def test_assign_split_deterministic():
    h = "a" * 64
    assert assign_split(h) == assign_split(h)
    assert assign_split(h) in ("train", "test")


def test_assign_split_covers_both():
    """Across many different hashes, both splits should appear."""
    results = set()
    for i in range(1000):
        h = hashlib.sha256(f"{i}".encode()).hexdigest()
        results.add(assign_split(h))
    assert results == {"train", "test"}, f"Only got {results}"


def test_assign_split_custom_fraction():
    results = []
    for i in range(1000):
        h = hashlib.sha256(f"{i}".encode()).hexdigest()
        results.append(assign_split(h, test_frac=0.5))
    n_test = sum(1 for r in results if r == "test")
    n_train = sum(1 for r in results if r == "train")
    assert n_test > 0
    assert n_train > 0


def test_ensure_mono_and_resample():
    from src.ingest_wavefake_oci import ensure_mono, resample_if_needed

    rng = np.random.default_rng(1)

    # Mono conversion from stereo
    stereo = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    mono = ensure_mono(stereo)
    assert mono.ndim == 1

    # Resample from 8000 to 16000
    sr = 8000
    n = sr * 2
    signal = rng.standard_normal(n).astype(np.float32)
    signal_res, sr_res = resample_if_needed(signal, sr, 16000)
    assert sr_res == 16000
    assert signal_res.shape[0] > n  # More samples after upsampling

    # No resample needed
    signal16 = rng.standard_normal(16000 * 2).astype(np.float32)
    signal_16, sr_16 = resample_if_needed(signal16, 16000, 16000)
    assert sr_16 == 16000
    np.testing.assert_array_equal(signal_16, signal16)