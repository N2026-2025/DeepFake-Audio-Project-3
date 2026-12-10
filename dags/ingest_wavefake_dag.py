"""
Airflow DAG for WaveFake Audio QA ingestion pipeline.

Runs daily incremental ingestion from Hugging Face WaveFake dataset
to OCI Object Storage via S3-compatible API.

Schedule: @daily (configurable)
Operator: KubernetesPodOperator
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.kubernetes.pod import KubernetesPodOperator
from airflow.models.param import Param
from airflow.utils.trigger_rule import TriggerRule

default_args = {
    "owner": "data-engineering",
    "depends_on_past": False,
    "retries": 3,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=2),
    "email_on_failure": True,
    "email_on_retry": False,
}

dag = DAG(
    dag_id="ingest_wavefake_oci",
    description="WaveFake streaming audio QA ingestion to OCI Object Storage",
    schedule_interval="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    default_args=default_args,
    params={
        "max_records": Param(50000, type="integer", title="Max records per run"),
        "batch_size": Param(100, type="integer", title="Batch size"),
        "target_sr": Param(16000, type="integer", title="Target sample rate (Hz)"),
        "dry_run": Param(False, type="boolean", title="Dry-run mode (no OCI writes)"),
        "split_test_frac": Param(0.2, type="number", title="Test split fraction"),
    },
    tags=["ingestion", "audio", "wavefake", "oci", "qa"],
)


def make_env_vars(context):
    """Build environment variables for the pod from Airflow context + env."""
    import os

    p = context["params"]
    return {
        "OCI_NAMESPACE": os.environ["OCI_NAMESPACE"],
        "OCI_REGION": os.environ.get("OCI_REGION", "sa-saopaulo-1"),
        "OCI_BUCKET": os.environ.get("OCI_BUCKET", "mlaad-audio-lakehouse"),
        "AWS_ACCESS_KEY_ID": os.environ["AWS_ACCESS_KEY_ID"],
        "AWS_SECRET_ACCESS_KEY": os.environ["AWS_SECRET_ACCESS_KEY"],
        "MAX_RECORDS": str(p["max_records"]),
        "BATCH_SIZE": str(p["batch_size"]),
        "TARGET_SR": str(p["target_sr"]),
        "DRY_RUN": str(p["dry_run"]).lower(),
        "SPLIT_TEST_FRAC": str(p["split_test_frac"]),
    }


ingest_wavefake = KubernetesPodOperator(
    task_id="ingest_wavefake_oci",
    namespace="data-pipelines",
    image="your-registry.com/wavefake-ingest:latest",
    image_pull_policy="Always",
    name="wavefake-ingest",
    cmds=["python", "-m", "src.ingest_wavefake_oci"],
    arguments=[
        "--dataset-id", "ajaykarthick/wavefake-audio",
        "--max-records", "{{ params.max_records }}",
        "--batch-size", "{{ params.batch_size }}",
        "--target-sr", "{{ params.target_sr }}",
        "--split-test-frac", "{{ params.split_test_frac }}",
    ],
    env_vars=make_env_vars({}),
    is_delete_operator_pod=True,
    in_cluster=True,
    get_logs=True,
    startup_timeout_seconds=180,
    execution_timeout=timedelta(hours=2),
    trigger_rule=TriggerRule.ALL_SUCCESS,
    sla_miss_callback=lambda context, *args, **kwargs: None,
    do_xcom_push=False,
    dag=dag,
)

ingest_wavefake.doc_md = """
# WaveFake OCI Ingestion Task

Streams audio from Hugging Face WaveFake dataset, extracts DSP QA telemetry,
validates with Pandera schema, writes ZSTD Parquet to OCI Object Storage.
"""

if __name__ == "__main__":
    dag.cli()