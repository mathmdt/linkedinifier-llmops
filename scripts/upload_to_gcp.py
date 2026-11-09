"""Upload the LinkedIn pairs to Cloud Storage, then load them into BigQuery.

Sends data/processed/linkedin_pairs.csv to gs://<bucket>/linkedinifier/linkedin_pairs.csv
and (re)creates the table <dataset>.linkedin_pairs from that file with an explicit schema.

Usage:
    uv run python scripts/upload_to_gcp.py
"""

import sys
from pathlib import Path

import pandas as pd
from google.cloud import bigquery, storage

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from constants import (  # noqa: E402
    BQ_DATASET,
    BQ_PAIRS_TABLE,
    GCP_BUCKET_NAME,
    GCP_PROJECT_ID,
    GCS_PAIRS_BLOB,
    PAIRS_CSV_PATH,
)

SCHEMA = [
    bigquery.SchemaField("input", "STRING", mode="REQUIRED", description="Banal everyday fact (model input)"),
    bigquery.SchemaField("output", "STRING", mode="REQUIRED", description="Real LinkedIn post (model output)"),
    bigquery.SchemaField("post_id", "STRING", mode="REQUIRED", description="Row id in the Kaggle source file"),
    bigquery.SchemaField("author", "STRING", mode="REQUIRED", description="LinkedIn influencer who wrote the post"),
]


def upload_to_gcs(local_path: Path) -> str:
    bucket = storage.Client(project=GCP_PROJECT_ID).bucket(GCP_BUCKET_NAME)
    bucket.blob(GCS_PAIRS_BLOB).upload_from_filename(local_path, content_type="text/csv")
    uri = f"gs://{GCP_BUCKET_NAME}/{GCS_PAIRS_BLOB}"
    print(f"Uploaded {local_path.relative_to(ROOT)} to {uri}")
    return uri


def load_into_bigquery(client: bigquery.Client, uri: str, table_id: str) -> None:
    job_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.CSV,
        schema=SCHEMA,
        skip_leading_rows=1,
        allow_quoted_newlines=True,
        encoding="UTF-8",
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,  # rerunnable
    )
    client.load_table_from_uri(uri, table_id, job_config=job_config).result()
    table = client.get_table(table_id)
    print(f"Loaded {table.num_rows:,} rows into {table_id}")


def main() -> None:
    local_path = ROOT / PAIRS_CSV_PATH
    expected_rows = len(pd.read_csv(local_path))

    uri = upload_to_gcs(local_path)
    client = bigquery.Client(project=GCP_PROJECT_ID)
    table_id = f"{GCP_PROJECT_ID}.{BQ_DATASET}.{BQ_PAIRS_TABLE}"
    load_into_bigquery(client, uri, table_id)

    stats = client.query(f"""
        SELECT
          COUNT(*) AS n_rows,
          COUNT(DISTINCT post_id) AS n_posts,
          COUNT(DISTINCT author) AS n_authors,
          ROUND(AVG(ARRAY_LENGTH(SPLIT(input, ' '))), 1) AS avg_input_words,
          ROUND(AVG(LENGTH(output))) AS avg_output_chars
        FROM `{table_id}`
    """).result()
    stats = dict(next(iter(stats)).items())
    print("\nControl query:")
    for name, value in stats.items():
        print(f"  {name:<17} {value}")
    assert stats["n_rows"] == expected_rows, f"expected {expected_rows} rows, got {stats['n_rows']}"

    sample = client.query(f"SELECT input, SUBSTR(output, 1, 80) AS output FROM `{table_id}` LIMIT 3").result()
    print("\nSample rows:")
    for row in sample:
        print(f"  {row.input}\n    -> {row.output}…")


if __name__ == "__main__":
    main()
