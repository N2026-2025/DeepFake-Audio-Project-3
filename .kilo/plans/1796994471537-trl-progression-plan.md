# TRL Progression Plan: DeepFake Audio Project 3

**Project:** DeepFake Audio Project 3  
**Date:** 2026-12-11  
**Current TRL:** 6–7 (data engineering pipeline only)  
**Target TRL:** 8–9 (ML system qualified in operations)  
**Author:** Kilo (planning agent)

---

## 1. Goal

Elevate the project from a pure Data Engineering pipeline (TRL 6–7) to a **Machine Learning system qualified for operational deployment** (TRL 8–9) by adding:

- A deepfake audio detection model trained & evaluated on WaveFake
- Containerized inference service (FastAPI + Docker) exposed as API
- CI/CD pipeline (GitHub Actions) that builds, tests, and publishes the container
- Operational metrics (latency, throughput, drift detection) in production
- Evidence of execution against real OCI infrastructure (not `--dry-run` only)
- Updated README with explicit TRL progression table and quantifiable metrics

This plan adds the ML layer **without removing existing engineering foundations**.

---

## 2. Scope & Boundaries

| In Scope | Out of Scope |
|---|---|
| Train binary classifier (bonafide vs spoof) on WaveFake DSP features | Full-end-to-end deep learning on raw waveforms (e.g., CNN on spectrograms) — defer to v2 |
| Model training on held-out train/test split from WaveFake | Speaker identity clustering or verification (out of scope; v2 feature) |
| Containerize inference as FastAPI service behind health check | Model serving platform (KFServing, SageMaker, etc.) — defer to infra team |
| CI/CD: GitHub Actions lint → test → build → push → deploy | Terraform state migration or multi-region OCI deployment |
| Operational metrics: p95 latency, throughput, feature drift alerts | Business KPIs (fraud loss reduction, revenue impact) — downstream metric |
| Update README with TRL table and real-execution evidence | Change existing pipeline architecture (streaming, Parquet, Pandera stay) |

---

## 3. Data Flow (End-to-End After This Plan)

```
Hugging Face (streaming)
      │
      ▼
Python ingest_wavefake_oci.py (existing: streaming → DSP telemetry → Pandera → Parquet)
      │
      └─▶ New branch: extract ML features + persist to `data/gold/` alongside silver Parquet
            │
            ▼
    ML training script (creates .pkl model + metrics JSON)
            │
            ▼
      Container (FastAPI)
            │
            ▼
   Exposed API: POST /infer → {score: float, risk_factors: dict}
            │
            ▼
   OCI observability: each request logged with latency, model_version, input_hash
```

The existing silver layer (`data/silver/wavefake_audio_qa/`) continues unchanged. New `data/gold/wavefake_ml/` contains per-sample ML features + training/validation/test splits.

---

## 4. Required Artifacts (Additions to Existing Checklist)

| # | Artifact | Path | Status | Notes |
|---|---|---|---|---|
| 11 | ML model trainer | `src/train_ml_model.py` | ⬜ New | Trains RandomForest/XGBoost on DSP features; saves `.pkl` + `metrics.json` |
| 12 | Inference API | `src/inference_api.py` + `Dockerfile` | ⬜ New | FastAPI service; `/infer` endpoint; health check; model v1 loaded from `.pkl` |
| 13 | CI/CD pipeline | `.github/workflows/ci-cd.yml` | ⬜ New | Lint → pytest → build Docker → push to OCI Registry → deploy to OCI Kubernetes (or local test) |
| 14 | Model evaluation report | `reports/ml_evaluation_report.md` | ⬜ New | EER, AUC-ROC, confusion matrix per vocoder; hold-out test set results |
| 15 | Operational metrics | `src/metrics_collector.py` | ⬜ New | Request latency p95, throughput req/s, drift alert (Kolmogorov-Smirnov on feature dist) |
| 16 | Updated README TRL section | `README.md` | ⬜ Update | Explicit TRL 6→8 progression table + real-execution evidence |

---

## 5. Key Design Decisions

| Decision | Resolution | Rationale |
|---|---|---|
| **Model architecture** | RandomForestClassifier (or XGBoost) on handcrafted DSP features | Leverages already-extracted features (LUFS, crest factor, spectral flatness, rolloff, centroid, clipping, silence ratio). No need for raw waveform CNNs in MVP. Fast training, interpretable feature importance. |
| **Feature set** | 12 DSP features from existing pipeline + `record_hash` | Consistency with existing QA gate; no new compute required during inference. Features already computed per-sample during ingestion. |
| **Train/test split** | Deterministic 80/20 by `record_hash` (same logic as `assign_split()` in `tests/test_hash_dedup.py`) | Reproducible across runs; no data leakage; matches existing split strategy. |
| **Model format** | `joblib.dump()` / `pickle` `.pkl` file | Standard scikit-learn/xgboost format; fast load in FastAPI container. |
| **Inference latency target** | < 200 ms per audio clip (≤ 3s) | Consistent with real-time voice authenticity gate; measurable via `/infer` timing. |
| **CI/CD target** | GitHub Actions → Docker Build → OCI Registry → `kubectl apply` (or local `docker run`) | Leverages existing OCI setup; no new cloud account needed. |
| **Drift detection** | One-sample KS test per feature vs training baseline (threshold p < 0.01) | Early warning when incoming audio distribution shifts (new vocoder, new recording conditions). |
| **TRL progression evidence** | Capture: (a) model trained on real hold-out set, (b) API tested against OCI bucket, (c) CI/CD green, (d) metrics JSON with real numbers | Concrete artifacts for TRL evaluator; no hand-waving. |

---

## 6. Implementation Tasks (Ordered)

### Phase A: ML Feature Engineering & Model Training

- [ ] **A1.1** Create `src/extract_ml_features()` — extract the 12 DSP features already computed in `extract_audio_qa_telemetry()` into a `dict` or `Polars DataFrame` row; add `source_type` and `vocoder_architecture` as categorical features.
- [ ] **A1.2** Create `src/train_ml_model()` — load all Parquet from `data/silver/wavefake_audio_qa/date=*/split=train/`, join with ML features, train `RandomForestClassifier(bonafide vs spoof)`, evaluate on `split=test` subset, save `model.pkl` + `metrics.json` (EER, AUC, per-vocoder accuracy).
- [ ] **A1.3** Write `reports/ml_evaluation_report.md` — include confusion matrix, ROC AUC per vocoder (MelGAN, HiFi-GAN, WaveGlow, Parallel WaveGAN), EER, and feature importances.

### Phase B: Inference API & Containerization

- [ ] **B1.1** Create `src/inference_api.py` — FastAPI app that:
  - Loads `model.pkl` at startup
  - Exposes `POST /infer` accepting `{sample_id, integrated_lufs, peak_dbfs, crest_factor_db, clipped_samples_count, silence_ratio, high_freq_rolloff_hz, spectral_centroid_hz, spectral_flatness}`
  - Returns `{score: float (0-1), risk_factors: dict, model_version: str, inference_ms: int}`
  - Includes `/health` endpoint (200 if model loaded, 503 otherwise)
- [ ] **B1.2** Create `Dockerfile` — base image `python:3.11-slim`, install `fastapi`, `uvicorn`, `pydantic`, `joblib`, copy `src/`, `model.pkl`, expose port `8080`.
- [ ] **B1.3** Test container locally: `docker build -t wavefake-ml-infer .` → `docker run -p 8080:8080 -e OCI_NAMESPACE=... wavefake-ml-infer` → `curl -X POST http://localhost:8080/infer -d @test_payload.json`.

### Phase C: CI/CD Pipeline

- [ ] **C1.1** Create `.github/workflows/ci-cd.yml` — workflow on `push` + `pull_request` that:
  - Installs `poetry` or `pip` deps
  - Runs `ruff lint` / `pytest` (all test files)
  - Builds Docker image: `docker build -t ${REGISTRY}/${PROJECT}:${GITHUB_SHA[:8]} .`
  - Pushes to OCI Registry (or Docker Hub): `docker push ${REGISTRY}/${PROJECT}:${GITHUB_SHA[:8]}`
  - (Optional) Deploys to OCI Kubernetes via `kubectl` if `OCI_KUBECONFIG` secret is present.
- [ ] **C1.2** Add `PYTHON_VERSION` and `UVICORN_VERSION` pins to `requirements.txt` for reproducibility.

### Phase D: Operational Metrics & Drift Detection

- [ ] **D1.1** Create `src/metrics_collector.py` — simple in-process collector that:
  - Times each `/infer` request (start/end middleware)
  - Records request count, error count per `model_version`
  - On each request, computes KS test p-value comparing current batch of N recent feature values vs training baseline (saved in `model_metrics.json`)
  - Emits alert if any feature's KS p < 0.01 (write to `data/observability/drift_alert_*.json`).
- [ ] **D1.2** Add `/metrics` endpoint to FastAPI that returns JSON: `{requests_total, avg_latency_ms, p95_latency_ms, drift_alert: bool, model_version}`.

### Phase E: Production Execution Evidence & README Update

- [ ] **E1.1** Execute the full pipeline **without `--dry-run`** against real OCI bucket (set env vars, run `python -m src.ingest_wavefake_oci --max-records 5000`). Capture:
  - Terminal output + logs
  - Parquet files written to OCI `silver/` layer
  - Metrics JSON with real numbers (records_read, records_valid, records_quarantined, bytes_written, qa_pass_rate)
- [ ] **E1.2** Run the inference API container against a sample parquet from OCI: load a row, call `POST /infer`, capture `score` and `inference_ms`.
- [ ] **E1.3** Run `pytest` suite to confirm all 34 tests still pass after new code additions.
- [ ] **E1.4** Update `README.md` with:
  - **TRL Readiness table** (TRL 6 through TRL 9, current state, next milestone)
  - **Real-execution evidence** section: list of captured outputs (logs, metrics JSON, API curl results, CI badge)
  - **Badge** (optional): `TRL 8` shield if you want to claim it after E1.1–E1.3.

---

## 7. Validation / Acceptance Criteria

| Criterion | How to Verify |
|---|---|
| **ML model trains and evaluates** | `python src/train_ml_model.py` → `model.pkl` + `metrics.json` with EER < 0.25 and AUC > 0.85 on hold-out test split ✅ |
| **Inference API container runs** | `docker run` → `curl -X POST /infer` returns `{score, inference_ms, model_version}` with latency < 200ms ✅ |
| **CI/CD pipeline green** | `github actions` workflow passes: lint + pytest + Docker build + push ✅ |
| **Drift detection works** | `/metrics` endpoint returns `drift_alert: false` on normal run; manually trigger by feeding out-of-distribution features and verify `drift_alert: true` ✅ |
| **Pipeline executes against real OCI** | `python -m src.ingest_wavefake_oci --max-records 5000` (no `--dry-run`) writes parquet to OCI bucket + metrics JSON with real counts ✅ |
| **All existing tests pass** | `pytest tests/` → 34/34 pass (plus any new tests for ML features) ✅ |
| **README updated with TRL table** | `README.md` section "TRL Readiness" shows progression 6→8 with concrete evidence ✅ |

---

## 8. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **Model underperforms (EER > 0.4, AUC < 0.7)** | Medium | High | Expand feature set with chroma/pitch contours; try XGBoost/LightGBM; perform hyperparameter tuning. |
| **Drift detection produces false positives** | Medium | Medium | Tune KS test threshold (p < 0.01 is conservative); log feature distribution shifts for manual review. |
| **OCI creds expose in CI workflow** | Low | High | Use GitHub Secrets (`OCI_NAMESPACE`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) never hardcoded; rotate if leaked. |
| **Inference latency > 200 ms** | Low | Medium | Profile with `time.time()`; optimize feature extraction (use numpy vectorized ops; pre-compute on silver layer). |
| **Model retraining frequency unclear** | Medium | Medium | Document: retrain monthly or when `drift_alert` triggers; automate with Airflow schedule. |
| **New code breaks existing pipeline** | Low | High | All new scripts are additive (no modifications to `ingest_wavefake_oci.py` or `query_wavefake_oci.py`); run full `pytest` before merge. |
| **Feature set too sparse for good classification** | Medium | Medium | Augment with additional DSP features (zero-crossing rate, MFCC-like filters); evaluate with cross-vocoder generalization. |

---

## 9. Open Questions (To Resolve Before Execution)

1. **Model registry location** — Should `model.pkl` be stored in OCI bucket (`data/gold/`) or kept only as CI artifact? Recommend: OCI `data/gold/wavefake_ml/model.pkl` for persistence across runs.
2. **Drift baseline size** — How many recent feature samples should be collected before computing KS test? Recommend: window of last 1000 inferences (configurable via `DRIFT_WINDOW` env var).
3. **CI/CD deployment target** — Should the GitHub Actions workflow also `kubectl apply` to a dev OCI Kubernetes cluster? If yes, who manages the kubeconfig secret? Recommend: optional step triggered only when `DEPLOY_TO_K8S=true` secret is set.
4. **API payload format** — Should `/infer` accept raw audio file upload or only pre-computed DSP features? Recommend: pre-computed features for MVP (existing pipeline already computes them); raw audio upload deferred to v2.
5. **TRL claim threshold** — What minimum metrics (EER, AUC, latency) must be met before updating README to claim TRL 8? Recommend: EER ≤ 0.25, AUC ≥ 0.85, inference ≤ 200 ms, CI/CD green, real OCI execution captured.

---

## 10. Status

**Plan created.** This plan is ready for an implementation-capable agent to execute. After execution, the following will be in place:

- ML model trained + evaluated on WaveFake hold-out set (TRL 7 evidence)
- Containerized inference API deployed and tested (TRL 8 evidence)
- CI/CD pipeline green (TRL 8 evidence)
- Real OCI execution without `--dry-run` (TRL 8 evidence)
- Operational metrics + drift detection (TRL 8–9 evidence)
- Updated README with explicit TRL 6→8 progression table + quantified evidence

*Plan saved to `.kilo/plans/1796994471537-trl-progression-plan.md`*

---