# WaveFake Audio Ingestion Plan

**Project:** DeepFake Audio Project 3  
**Date:** 2026-12-10  
**Author:** Kilo (planning agent)

---

## 1. Goal

Build a production-grade, idempotent, observable ingestion pipeline that:
- Streams WaveFake audio from Hugging Face (`ajaykarthick/wavefake-audio`)
- Extracts DSP quality-telemetry (LUFS, spectral features, clipping, silence, etc.)
- Validates against a strict Pandera-on-Polars schema (`WaveFakeQASchema`)
- Writes ZSTD-compressed Parquet to OCI Object Storage (S3-compatible) partitioned by ingestion date
- Emits JSON run metrics for observability
- Is reproducible, resumable, and schedulable via Airflow

---

## 2. Scope & Boundaries

| In Scope | Out of Scope |
|---|---|
| Download → telemetry → Parquet → OCI | Model training / downstream ML |
| Schema enforcement & QA gate | DVC data versioning (optional later) |
| Airflow DAG for daily incremental runs | Terraform for OCI bucket (separate infra repo) |
| Local dev run without OCI creds (dry-run) | Multi-dataset orchestration |
| Unit + integration tests for pipeline | Speaker-level deduplication (post-MVP) |

---

## 3. Data Flow (End-to-End)

```
Hugging Face (streaming)
      │
      ▼
Python ingest_wavefake_oci.py (refactored)
      │
      ├─▶ extract_audio_qa_telemetry()  [DSP: pyloudnorm + librosa]
      │
      ├─▶ WaveFakeQASchema validation (Pandera)
      │
      ├─▶ Polars LazyFrame → collect → write_parquet (ZSTD)
      │
      ├─▶ fsspec S3 (OCI) → s3://mlaad-audio-lakehouse/silver/wavefake_audio_qa/date=YYYY-MM-DD/
      │
      └─▶ JSON metrics → s3://.../observability/run_metrics_wavefake_<run_id>.json
```

---

## 4. Required Artifacts (per wavefake.md checklist + additions)

| # | Artifact | Path | Status | Notes |
|---|---|---|---|---|
| 1 | Terraform OCI bucket | `terraform/main.tf` | ❌ Missing | Provision bucket with versioning, no public access, lifecycle rules |
| 2 | Core ingestion script | `src/ingest_wavefake_oci.py` | ⚠️ Exists (root) | Move to `src/`, fix indentation bugs, add `__main__`, dry-run mode |
| 3 | Query/validation script | `src/query_wavefake_oci.py` | ❌ Missing | DuckDB-based: count, QA pass rate, date range, schema check |
| 4 | Unit tests | `tests/test_ingest.py` | ❌ Missing | Telemetry extraction, schema validation, hash dedup, QA gate |
| 5 | Integration test | `tests/test_integration.py` | ❌ Missing | End-to-end dry-run (no OCI) + mocked HF stream |
| 6 | Airflow DAG | `dags/ingest_wavefake_dag.py` | ❌ Missing | Daily schedule, retries, SLA, alerting via Slack/email |
| 7 | ADRs | `docs/adr/001-oci-storage.md`, `002-parquet-schema.md`, `003-streaming-vs-batch.md` | ❌ Missing | Document key decisions |
| 8 | README | `README.md` | ❌ Missing | Quickstart, env vars, run locally, run in Airflow, troubleshooting |
| 9 | Requirements | `requirements.txt` / `pyproject.toml` | ❌ Missing | Pin versions; separate dev/test deps |
| 10 | `.gitignore` | `.gitignore` | ❌ Missing | Exclude `.env`, `__pycache__`, `*.parquet`, `data/`, `.venv/` |

---

## 5. Key Design Decisions (Resolved)

| Decision | Resolution | Rationale |
|---|---|---|
| **Streaming vs batch** | Streaming (`datasets.load_dataset(..., streaming=True)`) | 117k clips × ~6s = 196h; no local disk pressure |
| **Resampling** | **Enforce 16 kHz mono** before DSP | Consistency across metrics; librosa resamples internally but explicit is safer |
| **Split strategy** | Single `train` split → deterministic 80/20 train/holdout by `record_hash` | WaveFake has no official splits; hash-based split is reproducible |
| **QA gate action** | Quarantine failed + log; **do not drop** | Allows manual review; downstream can filter `qa_passed=True` |
| **Idempotency** | SHA-256 per sample (`sample_id` + signal bytes) → skip if exists in OCI | Prevents duplicate ingestion on re-runs |
| **License tag** | Hardcoded `"CC-BY-4.0"` per dataset card | Verified on HF dataset page; no per-row variation |
| **Local dev mode** | `--dry-run` writes to `./data/silver/...` instead of OCI | Zero-cost iteration; no creds needed |
| **Orchestration** | Airflow DAG (per org stack) with `KubernetesPodOperator` or `PythonOperator` | Matches existing MLOps patterns in sister projects |

---

## 6. Implementation Tasks (Ordered)

### Phase 1: Foundation (no external deps)

- [ ] **T1.1** Create `requirements.txt` with pinned versions:
  ```
  datasets==2.19.0
  librosa==0.10.2
  numpy==1.26.4
  polars==1.9.0
  pyloudnorm==0.1.0
  pandera[polars]==0.19.0
  fsspec==2024.6.0
  s3fs==2024.6.0
  pytest==8.2.0
  duckdb==1.0.0
  python-dotenv==1.0.1
  ```
- [ ] **T1.2** Add `.gitignore` (Python, data, env, IDE)
- [ ] **T1.3** Create `README.md` with quickstart, env vars table, run examples
- [ ] **T1.4** Move `ingest_wavefake_oci.py` → `src/ingest_wavefake_oci.py`; fix indentation; add `__main__` guard; add `--dry-run`, `--target-sr 16000`, `--split train/test`

### Phase 2: Core Pipeline Hardening

- [ ] **T2.1** Refactor `extract_audio_qa_telemetry()`:
  - Enforce mono: `signal = signal.mean(axis=0) if signal.ndim > 1 else signal`
  - Resample to `target_sr` via `librosa.resample` if `sr != target_sr`
  - Return `dict` matching schema (no mutation of global state)
- [ ] **T2.2** Strengthen `WaveFakeQASchema`:
  - Add `Check.in_range(-32, -10)` for `integrated_lufs`
  - Add `Check.ge(6)` for `crest_factor_db`
  - Add `Check.le(0.40)` for `silence_ratio`
  - Add `Check.le(5)` for `clipped_samples_count`
  - Add `Check.str_length(64, 64)` for `record_hash`
- [ ] **T2.3** Implement hash-based 80/20 split:
  ```python
  def assign_split(record_hash: str, test_frac: float = 0.2) -> str:
      return "test" if int(record_hash[:8], 16) % 100 < test_frac * 100 else "train"
  ```
  Write to partition `date=YYYY-MM-DD/split=train|test/`
- [ ] **T2.4** Dry-run mode: write to `./data/silver/...` (local fs) when `--dry-run`; skip OCI auth

### Phase 3: OCI Integration & Observability

- [ ] **T3.1** Add `python-dotenv` load at top of script; document required env vars in README
- [ ] **T3.2** Implement `scan_existing_hashes(oci_fs, bucket, prefix)` with pagination (list objects → read parquet metadata only via `polars.scan_parquet(...).select('record_hash').collect()`)
- [ ] **T3.3** Write run metrics JSON with:
  ```json
  {
    "run_id": "uuid",
    "started_at": "ISO8601",
    "finished_at": "ISO8601",
    "records_read": 12345,
    "records_valid": 11800,
    "records_quarantined": 545,
    "records_duplicate_skipped": 200,
    "qa_pass_rate": 0.956,
    "bytes_written": 12345678,
    "partitions": ["date=2026-12-10/split=train", "date=2026-12-10/split=test"]
  }
  ```

### Phase 4: Testing

- [ ] **T4.1** `tests/test_telemetry.py`:
  - Synthetic sine wave → verify LUFS, centroid, rolloff, flatness within expected bounds
  - Silence clip → silence_ratio ≈ 1.0
  - Clipped signal → clipped_samples_count > 0
- [ ] **T4.2** `tests/test_schema.py`:
  - Valid row passes; each constraint violation raises `SchemaError`
- [ ] **T4.3** `tests/test_hash_dedup.py`:
  - Same signal + sample_id → identical hash
  - Different signal → different hash
- [ ] **T4.4** `tests/test_integration_dryrun.py`:
  - Mock HF dataset with 10 rows (5 bonafide, 5 spoof)
  - Run `--dry-run --max-records 10`
  - Assert output parquet exists, schema valid, metrics JSON written

### Phase 5: Query & Validation Tool

- [ ] **T5.1** Create `src/query_wavefake_oci.py`:
  - `--date YYYY-MM-DD` filter
  - `--split train|test|all`
  - Commands: `count`, `qa-summary`, `schema-check`, `duplicates`, `export-csv`
  - Uses DuckDB `read_parquet('s3://.../date=*/**/*.parquet')`

### Phase 6: Airflow DAG

- [ ] **T6.1** `dags/ingest_wavefake_dag.py`:
  - `schedule_interval="@daily"` (or `@hourly` for backfill)
  - `default_args`: retries=3, retry_delay=5min, execution_timeout=2h
  - Task: `KubernetesPodOperator` running `python -m src.ingest_wavefake_oci --max-records 50000`
  - SLA: 90 min; on_failure_callback → Slack webhook
  - `params`: `max_records`, `batch_size`, `target_sr`, `dry_run` (default False)

### Phase 7: Documentation (ADRs)

- [ ] **T7.1** `docs/adr/001-oci-storage.md`: Why OCI S3-compatible, partitioning strategy, lifecycle
- [ ] **T7.2** `docs/adr/002-parquet-schema.md`: Schema evolution policy (append-only, new columns nullable)
- [ ] **T7.3** `docs/adr/003-streaming-vs-batch.md`: Why streaming from HF, memory profile, backfill strategy

---

## 7. Validation / Acceptance Criteria

| Criterion | How to Verify |
|---|---|
| **Pipeline runs locally without OCI creds** | `python -m src.ingest_wavefake_oci --dry-run --max-records 100` → `data/silver/.../*.parquet` + `run_metrics_*.json` |
| **Schema enforced** | `pytest tests/test_schema.py` passes; invalid row raises |
| **Idempotent re-run** | Run twice with same `--max-records`; second run `records_duplicate_skipped > 0` |
| **QA gate quarantines** | Inject clipped/silent audio in test → row lands in quarantine parquet |
| **Split reproducible** | Same hash always → same split; `pytest tests/test_hash_dedup.py` |
| **Airflow DAG deploys** | `airflow dags trigger ingest_wavefake` → task succeeds in UI |
| **Query tool works** | `python -m src.query_wavefake_oci --date 2026-12-10 count` → returns integer |

---

## 8. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| HF dataset schema changes | Medium | High | Pin HF dataset revision; add schema assertion on first batch |
| OCI creds rotation | Medium | Medium | Use OCI config file + instance principal; document rotation runbook |
| Class imbalance (spoof ≫ bonafide) | High | Medium | Log class counts in metrics; downstream sampling handles |
| Speaker leakage across splits | Medium | Medium | Post-MVP: add speaker_id extraction; stratified split by speaker |
| Large backfill (117k records) | High | Medium | Chunk via `--max-records 50000` per DAG run; monitor OCI egress costs |
| PyLoudnorm dependency on C lib | Low | High | Vendor `libloudnorm` or containerize; test in CI |

---

## 9. Open Questions (Decide Before Phase 2)

1. **Terraform ownership** — This repo or central infra repo? (Affects T1.4 scope)
2. **HF dataset revision** — Pin to specific commit hash? (Add to script as constant)
3. **Quarantine retention** — Auto-delete after N days via OCI lifecycle? (Add to ADR 001)
4. **Metrics destination** — Also push to Prometheus/Grafana? (Current: JSON to OCI only)
5. **Backfill strategy** — One-time full load vs. incremental daily from now? (Affects DAG start_date)

---

## 10. Next Steps

1. **User confirms/answers open questions** (Section 9)
2. **Implement Phase 1–2** (foundation + core pipeline)
3. **Run local dry-run validation**
4. **Proceed to Phase 3–6** (OCI, tests, query, Airflow)
5. **Document ADRs** (Phase 7)

---

*Plan saved to `.kilo/plans/1796918672970-wavefake-ingestion-plan.md`*