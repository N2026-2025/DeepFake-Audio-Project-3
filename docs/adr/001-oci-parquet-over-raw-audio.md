# ADR 001: OCI + Parquet ZSTD over Raw Audio Storage

**Status**: Accepted  
**Date**: 2026-12-10  
**Context**: Ingestion pipeline for WaveFake audio QA lakehouse

---

## Problem

WaveFake contains 117k clips (~196 hours), each ~6 seconds of float32 audio. Storing raw WAV files in cloud object storage costs ~$0.023/GB-month. For 100k hours of audio, this extrapolates to ~$264/mo just for storage.

However, the downstream use case (voice authenticity verification, vocoder QA) requires:

1. Spectral features (centroid, rolloff, flatness)
2. Loudness metrics (LUFS, crest factor)
3. Quality flags (clipping, silence ratio)
4. Vocoder architecture + source type labels

Raw audio is **not** needed for analytics beyond these extracted features. Storing raw audio bloats costs and complicates querying.

---

## Decision

**Store extracted DSP telemetry in ZSTD-compressed Parquet on OCI Object Storage, discarding raw audio after processing.**

- **Cloud**: OCI Object Storage via S3-compatible API (region `sa-saopaulo-1`)
- **Format**: Parquet with ZSTD compression (ratio >500× vs raw float32)
- **Partitioning**: `silver/wavefake_audio_qa/date=YYYY-MM-DD/split=train|test/`
- **Deduplication**: SHA-256 hash of `(sample_id + signal_bytes)` checked against OCI on each run

---

## Consequences

### Positive

- **Storage cost**: 196h audio → <100 MB Parquet (99.8% reduction ~$0.50/mo)
- **Query performance**: DuckDB reads Parquet directly from OCI via S3 API (no data movement)
- **Compression**: ZSTD on tabular telemetry is highly effective (small integer/float columns + string enums)
- **Portability**: Parquet is ecosystem-standard (DuckDB, Spark, Polars, Snowflake)

### Negative

- **Raw audio lost**: Cannot re-extract features with different parameters without re-ingesting from HF
- **Feature lock-in**: Schema must evolve carefully (append-only, nullable new columns)
- **Re-ingestion cost**: Full backfill requires HF network + DSP compute (~2h for 117k clips)

### Neutral

- **OCI-specific**: S3-compatible API means minimal vendor lock-in (can migrate to S3/GCS)
- **Versioning**: OCI bucket versioning enabled for audit trail of pipeline overwrites

---

## Alternatives Considered

| Alternative | Rejected Because |
|-------------|------------------|
| **Store raw WAV in OCI** | Cost (~$264/mo per 100k hours), no SQL querying, needs audio library to read |
| **Store raw + telemetry** | Duplicative; raw provides no additional analytic value for QA use case |
| **Database (Postgres/ClickHouse)** | Overkill; Parquet + DuckDB matches batch analytics pattern |
| **Kafka streaming** | Unnecessary complexity for batch HF dataset |

---

## Implementation Notes

- Compression: `polars` `write_parquet(compression="zstd")`
- Partition scheme: `date=YYYY-MM-DD/split=train|test/` (partition pruning in DuckDB)
- Idempotency: `load_existing_hashes_from_oci()` scans all partitions `record_hash` column
- Bucket: `mlaad-audio-lakehouse` (provisioned via Terraform)