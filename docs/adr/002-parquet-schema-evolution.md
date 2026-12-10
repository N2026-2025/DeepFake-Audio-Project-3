# ADR 002: Parquet Schema Evolution Policy

**Status**: Accepted  
**Date**: 2026-12-10  
**Context**: WaveFake QA Parquet schema governance (`WaveFakeQASchema`)

---

## Problem

The telemetry schema will evolve as new DSP metrics become relevant (e.g., MFCCs, perceptual quality scores, speaker embeddings). A rigid "freeze schema forever" policy blocks innovation; an unrestricted schema allows breaking changes that corrupt historical partitions.

---

## Decision

**Append-only evolution with backward-compatible additions:**

1. **Additive changes allowed**: New columns must be nullable in Pandera schema; existing Parquet files read with `include_missing_columns=True` in DuckDB/Polars
2. **No column removal**: Deprecated columns marked with comment, retained for ≥1 year before removal
3. **No type changes**: Changing `sampling_rate` from `Int32` to `Int64` requires new column name (`sampling_rate_hz`)
4. **No constraint tightening**: Existing constraints (e.g., `le=96000`) may only be loosened in same major version
5. **QA gate evolution**: Changes to `qa_passed` logic must document old vs new criteria and bump metrics version

---

## Consequences

### Positive

- **Backward compatible**: Historical partitions remain queryable with `*` in DuckDB
- **Forward compatible**: New columns ignored by old queries
- **Audit trail**: Every schema change documented in this ADR + Pandera `SchemaModel` diff

### Negative

- **Schema drift**: Old partitions have fewer columns → queries need `include_missing_columns`
- **Storage overhead**: Null columns in old partitions compress well (ZSTD) — negligible impact

---

## Current Schema (v1.0)

| Column | Type | Notes |
|--------|------|-------|
| `record_hash` | string(64) | SHA-256, unique |
| `sample_id` | string | Source path |
| `license_tag` | string | Always `"CC-BY-4.0"` |
| `source_type` | string | `bonafide` \| `spoof` |
| `vocoder_architecture` | string | MelGAN, HiFi-GAN, etc. |
| `sampling_rate` | int | 8000–96000 after resample to 16k |
| `duration_sec` | float | 0.1–300 |
| `integrated_lufs` | float | -70 to 0 |
| `peak_dbfs` | float | -120 to 0.5 |
| `crest_factor_db` | float | ≥ 0 |
| `clipped_samples_count` | int | ≥ 0 |
| `silence_ratio` | float | 0–1 |
| `high_freq_rolloff_hz` | float | 0–48000 |
| `spectral_centroid_hz` | float | 0–48000 |
| `spectral_flatness` | float | 0–1 |
| `qa_passed` | bool | QA gate result |
| `ingested_at_utc` | string | ISO 8601 |

---

## QA Gate v1.0

```python
qa_passed = (
    clipped_samples <= 5
    and silence_ratio < 0.40
    and -32.0 <= loudness_lufs <= -10.0
    and crest_factor_db >= 6.0
)
```

Changes to QA gate require new ADR version + metrics `qa_gate_version` field in run JSON.