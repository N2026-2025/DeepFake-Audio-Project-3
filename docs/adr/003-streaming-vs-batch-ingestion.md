# ADR 003: Streaming vs Batch Ingestion

**Status**: Accepted  
**Date**: 2026-12-10  
**Context**: WaveFake has 117k clips (~196 hours) — too large for in-memory processing

---

## Problem

Full WaveFake (~117k clips × 6s each) cannot be loaded into memory in a single process. Options:

- **Batch**: download all, load in chunks → requires local disk (~1.2 GB float32)
- **Streaming**: `datasets.load_dataset(..., streaming=True)` → process rows one at a time

---

## Decision

**Stream from Hugging Face using `datasets` streaming mode.**

```python
dataset = load_dataset(dataset_id, split="train", streaming=True)
for idx, row in enumerate(dataset.take(max_records)):
    signal = np.array(row["audio"]["array"], dtype=np.float32)
    # process one row
```

---

## Consequences

### Positive

- **No local disk usage**: telemetry only (Parquet), audio never materialized locally
- **Memory bounded**: one clip in memory at a time
- **Resumable**: `take(max_records)` enables incremental runs (`--max-records N`)
- **Idempotent**: SHA-256 dedup + existing hash scan handles re-runs

### Negative

- **Latency per clip**: HTTP streaming per row; for 117k clips, total runtime ~2h (acceptable for nightly batch)
- **No parallelism**: single-threaded row processing; use Airflow workers for parallelism if needed
- **Ordering non-deterministic**: rows arrive in dataset order but without guaranteed index alignment

### Mitigations

- **Batch processing within a run**: accumulate `batch_size` records, then write Parquet per batch (bounded memory for Parquet writer)
- **Split assignment**: deterministic hash-based 80/20 split (`assign_split`) independent of row order
- **Retry**: Airflow `retries=3` for transient HF network failures

---

## Alternatives Considered

| Alternative | Rejected Because |
|-------------|------------------|
| **load_dataset non-streaming + filter** | Requires downloading all ~1.2 GB first; fails for large max_records |
| **PyArrow dataset + batch** | Still materializes data; no HF row-level access |
| **Parallel row workers (multiprocessing)** | Complexity for marginal gain; 196h total is small compared to batch sizes |