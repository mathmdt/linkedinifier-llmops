"""Check that the local environment can reach the project's GCP resources.

Adapted from the course script: also checks the BigQuery dataset.

Usage:
    uv run python scripts/validate_gcp_setup.py
"""

import sys
from pathlib import Path

from google.cloud import aiplatform, bigquery, storage

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from constants import BQ_DATASET, GCP_BUCKET_NAME, GCP_PROJECT_ID, GCP_REGION  # noqa: E402

missing = [
    name
    for name, value in {
        "GCP_PROJECT_ID": GCP_PROJECT_ID,
        "GCP_REGION": GCP_REGION,
        "GCP_BUCKET_NAME": GCP_BUCKET_NAME,
        "BQ_DATASET": BQ_DATASET,
    }.items()
    if not value
]
assert not missing, f"Missing in .env: {', '.join(missing)}"

aiplatform.init(project=GCP_PROJECT_ID, location=GCP_REGION)
print(f"Vertex AI OK: project={GCP_PROJECT_ID} location={GCP_REGION}")

storage_client = storage.Client(project=GCP_PROJECT_ID)
bucket = storage_client.get_bucket(GCP_BUCKET_NAME)
blobs = list(storage_client.list_blobs(GCP_BUCKET_NAME, max_results=10))
print(f"GCS OK: gs://{GCP_BUCKET_NAME} (location={bucket.location}, {len(blobs)} object(s) shown)")

bq_client = bigquery.Client(project=GCP_PROJECT_ID)
dataset = bq_client.get_dataset(f"{GCP_PROJECT_ID}.{BQ_DATASET}")
print(f"BigQuery OK: {dataset.dataset_id} (location={dataset.location})")

if bucket.location.upper() != dataset.location.upper():
    print(f"Warning: bucket ({bucket.location}) and dataset ({dataset.location}) are in different locations")
