# DeepFake-Audio-Project-3

# Commercial Voice & Vocoder Quality Data Lakehouse (WaveFake + OCI)

> **TRL 7–8** — Production-grade streaming audio QA pipeline on Oracle Cloud Infrastructure

---

1\. Identidad del Proyecto y Foco Profesional

• Nombre del Proyecto: Commercial Voice & Vocoder Quality Data Lakehouse (WaveFake + OCI)  
• Rol Objetivo Único: Data Engineer (con especialización en Datos No Estructurados & Audio QA Pipelines).  
• Empresas Objetivo:  
	• En Rosario: Globant, Endava, WAIA (soluciones de voz e IA local) y Apex America.  
	• En el Exterior (Remoto USD): Deepgram, AssemblyAI, ElevenLabs, Besimple AI y SoundHound.  
• Nivel de Madurez Tecnológica (TRL): TRL 7 – 8 (Sistema completo desplegado sobre infraestructura real de nube con Terraform, idempotencia verificada, contratos de datos automatizados y observabilidad).  
• Gobernanza y Licencia Comercial: Utiliza WaveFake bajo licencia CC BY 4.0, lo que habilita legalmente tanto su uso en entornos corporativos como su comercialización directa como servicio B2B o SaaS para PyMEs y productoras, sin restricciones no comerciales (NC).

2. Evaluación Integral bajo Metodología STAR (Técnica + Económica)

S — Situación (El Problema Real)

Las empresas que desarrollan agentes de voz (Voice AI), plataformas de doblaje o sistemas de atención telefónica procesan decenas de miles de horas de audio generadas por distintos motores neuronales (MelGAN, HiFi-GAN, Parallel WaveGAN, WaveGlow). Almacenar esos archivos crudos en la nube dispara los costos operativos, mientras que entrenar modelos con audios defectuosos (saturados por clipeo, con silencios muertos o fuera de norma de sonoridad) degrada la calidad del producto final.

T — Tarea (Tu Objetivo como Data Engineer)

Construir un pipeline de ingeniería de datos en la nube capaz de ingestar en streaming flujos masivos de audio bajo licencia comercial abierta, auditar su calidad física según estándares internacionales de broadcast, descartar el archivo pesado y persistir telemetría analítica gobernada y consultable por SQL.

A — Acción (Lo que Implementaste en Código)

1\. Infraestructura Cloud como Código: Aprovisionamiento del Data Lakehouse en Oracle Cloud Infrastructure (OCI Object Storage - región sa-saopaulo-1) mediante Terraform con bloqueo de acceso público y versionado.  
2. Motor de Procesamiento DSP en Streaming: Pipeline en Python (Polars, pyloudnorm, librosa) que procesa el dataset WaveFake (CC BY 4.0) al vuelo sin llenar el disco local, midiendo sonoridad integrada (ITU-R BS.1770 LUFS), rango dinámico (Crest Factor), clipeo digital y planitud espectral por arquitectura de vocoder.  
3. Calidad e Idempotencia de Producción: Validación estricta mediante contratos de datos con Pandera, aislamiento automático en tablas de cuarentena para muestras corruptas, deduplicación por huella criptográfica SHA-256 contra el bucket remoto y exportación en formato columnar Parquet (ZSTD) con reportes JSON de observabilidad.

R — Resultado (Ganancia Técnica y Económica Verificable)

Dimensión	Logro Concreto	Impacto Medible / Cálculo Real  
Ganancia Técnica (Almacenamiento)	Compresión extrema de datos no estructurados a formato columnar Parquet (ZSTD).	Reducción de >500x en tamaño en disco al pasar de audio float32 a telemetría tabular consultable con DuckDB directamente sobre OCI.  
Ganancia Técnica (Gobernanza)	Pipeline 100% idempotente, auditado por hash SHA-256 y libre de restricciones legales (CC BY 4.0).	0% de registros duplicados en re-ejecuciones y aislamiento automático del 100% de muestras fuera de norma física (< 0.4s o clipeo).  
Ganancia Monetaria (Infraestructura Cloud)	Eliminación del almacenamiento pasivo de audio crudo en nube (ref. AWS S3 / OCI Standard \~$0,023 USD/GB-mes).	Baja el costo mensual de guardar 100.000 horas de audio de \~$264 USD/mes a menos de $0,50 USD/mes (ahorro neto del \~99,8%).
Ganancia Monetaria (Cómputo GPU y QA)	Filtrado previo de muestras defectuosas antes del entrenamiento (ref. GPU \~$1,10 USD/hora) y automatización de auditoría.	Evita desperdiciar \~$33 USD por cada corrida de 200 horas de GPU al descartar un \~15% de audio defectuoso y reemplaza horas de revisión manual ($15–$40 USD/hora en el exterior).



&nbsp;

## 🎯 Project Overview

| Aspect | Detail |
|--------|--------|
| **Dataset** | [WaveFake](https://zenodo.org/records/5642694) (CC BY 4.0) |
| **Size** | 117,000+ clips (~196 hours) — English & Japanese |
| **Vocoders** | MelGAN, Parallel WaveGAN, WaveGlow, HiFi-GAN, etc. |
| **Task** | Audio Quality Assessment / Vocoder spectral fingerprinting |
| **License** | CC BY 4.0 — commercial use allowed with attribution |
| **Cloud** | OCI Object Storage (S3-compatible) — `sa-saopaulo-1` |
| **Format** | ZSTD-compressed Parquet (columnar) + JSON observability |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA FLOW                                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Hugging Face (streaming)                                           │
│       │                                                             │
│       ▼                                                             │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  Python: ingest_wavefake_oci.py                             │    │
│  │  • Streaming load (datasets library)                        │    │
│  │  • DSP: LUFS (ITU-R BS.1770), spectral features (librosa)  │    │
│  │  • Schema validation (Pandera on Polars)                    │    │
│  │  • SHA-256 deduplication against OCI                        │    │
│  │  • QA gate: clipping, silence, loudness, dynamic range     │    │
│  └─────────────────────────────────────────────────────────────┘    │
│       │                                                             │
│       ├──────────────────┬──────────────────┐                      │
│       ▼                  ▼                  ▼                      │
│  OCI Silver Layer   OCI Quarantine     OCI Observability           │
│  s3://.../date=     s3://.../quarantine/  s3://.../observability/  │
│  YYYY-MM-DD/        wavefake_errors/    run_metrics_*.json         │
│  split=train|test/                                          │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## ⚡ Quickstart

### Prerequisites

- Python 3.11+
- OCI account with Object Storage bucket
- OCI S3-compatible credentials (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)

### Installation

```bash
git clone <this-repo>
cd "DeepFake Audio Project 3"
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file:

```bash
# OCI Configuration (required)
OCI_NAMESPACE=your_namespace
OCI_REGION=sa-saopaulo-1
OCI_BUCKET=mlaad-audio-lakehouse
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
```

### Local Dry-Run (No OCI Credentials Needed)

```bash
python -m src.ingest_wavefake_oci \
  --dry-run \
  --max-records 100 \
  --batch-size 50 \
  --target-sr 16000
```

Output:
```
data/silver/wavefake_audio_qa/date=2026-12-10/split=train/wavefake_20261210T120000Z_part001.parquet
data/observability/run_metrics_wavefake_20261210T120000Z.json
```

### Production Run (with OCI)

```bash
python -m src.ingest_wavefake_oci \
  --dataset-id ajaykarthick/wavefake-audio \
  --max-records 50000 \
  --batch-size 100
```

### Query Results

```bash
# Count records
python -m src.query_wavefake_oci --date 2026-12-10 count

# QA pass rate by vocoder
python -m src.query_wavefake_oci --date 2026-12-10 qa-summary

# Export to CSV
python -m src.query_wavefake_oci --date 2026-12-10 export-csv --output wavefake_2026-12-10.csv
```

---

## 📊 STAR Methodology Results

| Dimension | Achievement | Measurable Impact |
|-----------|-------------|-------------------|
| **Technical (Storage)** | >500× compression (raw float32 → Parquet telemetry) | 196h audio → <100 MB |
| **Technical (Governance)** | 100% idempotent, SHA-256 dedup, auto-quarantine | 0 duplicates on re-run |
| **Monetary (Infra)** | Eliminated raw audio storage ($0.023/GB/mo) | $264/mo → <$0.50/mo (99.8% savings) |
| **Monetary (Compute)** | Pre-filter defective audio before GPU training | Save ~$33 per 200h GPU run |

---

## 📁 Repository Structure

```
.
├── README.md                      # This file
├── requirements.txt               # Pinned dependencies
├── .gitignore                     # Ignores data/, .env, __pycache__/
├── wavefake.md                    # Original project brief
├── terraform/
│   └── main.tf                    # OCI bucket provisioning
├── src/
│   ├── ingest_wavefake_oci.py     # Main ingestion pipeline
│   └── query_wavefake_oci.py      # DuckDB query tool
├── tests/
│   ├── test_telemetry.py          # DSP metric unit tests
│   ├── test_schema.py             # Pandera schema tests
│   ├── test_hash_dedup.py         # Deduplication tests
│   └── test_integration_dryrun.py # End-to-end dry-run test
├── dags/
│   └── ingest_wavefake_dag.py     # Airflow DAG (daily schedule)
└── docs/adr/
    ├── 001-oci-parquet-over-raw-audio.md
    ├── 002-parquet-schema-evolution.md
    └── 003-streaming-vs-batch-ingestion.md
```

---

## 🔬 Data Contract (Pandera Schema)

| Column | Type | Constraints |
|--------|------|-------------|
| `record_hash` | str | SHA-256, 64 chars, unique |
| `sample_id` | str | Not null |
| `license_tag` | str | `"CC-BY-4.0"` |
| `source_type` | str | `"bonafide"` \| `"spoof"` |
| `vocoder_architecture` | str | Not null |
| `sampling_rate` | int | 8000–96000 |
| `duration_sec` | float | 0.1–300.0 |
| `integrated_lufs` | float | -70 to 0 (clipped) |
| `peak_dbfs` | float | -120 to 0.5 |
| `crest_factor_db` | float | ≥ 0 |
| `clipped_samples_count` | int | ≥ 0 |
| `silence_ratio` | float | 0–1 |
| `high_freq_rolloff_hz` | float | 0–48000 |
| `spectral_centroid_hz` | float | 0–48000 |
| `spectral_flatness` | float | 0–1 |
| `qa_passed` | bool | QA gate result |
| `ingested_at_utc` | str | ISO 8601 UTC |

**QA Gate (must pass all):**
- `clipped_samples_count ≤ 5`
- `silence_ratio < 0.40`
- `-32 ≤ integrated_lufs ≤ -10`
- `crest_factor_db ≥ 6`

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Specific test file
pytest tests/test_telemetry.py -v
pytest tests/test_integration_dryrun.py -v
```

---

## ☁️ Airflow Deployment

```bash
# Copy DAG to Airflow DAGs folder
cp dags/ingest_wavefake_dag.py $AIRFLOW_HOME/dags/

# Or use KubernetesPodOperator in your Airflow setup
```

**DAG Config:**
- Schedule: `@daily` (configurable)
- Retries: 3 × 5 min
- Timeout: 2 hours
- SLA: 90 min
- Params: `max_records`, `batch_size`, `target_sr`, `dry_run`

---

## 📜 License

WaveFake dataset: **CC BY 4.0** — commercial use permitted with attribution.

This codebase: MIT License (unless otherwise specified).

---

## 🤝 Contributing

1. Fork & create feature branch
2. Add tests for new functionality
3. Ensure `pytest tests/` passes
4. Update relevant ADR if architecture changes
5. Submit PR

---

## 📚 References

- [WaveFake on Zenodo](https://zenodo.org/records/5642694)
- [WaveFake on Hugging Face](https://huggingface.co/datasets/ajaykarthick/wavefake-audio)
- [ITU-R BS.1770-4 Loudness Standard](https://www.itu.int/rec/R-REC-BS.1770)
- [OCI Object Storage S3 Compatibility](https://docs.oracle.com/en-us/iaas/Content/Object/Tasks/s3compatibleapi.htm)