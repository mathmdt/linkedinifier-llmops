"""Real-world test of the v2 model on Colab: prepare the inputs on GCS, then analyze the results.

    uv run python -m scripts.real_world_test prepare    # uploads handler.py, the facts and the baseline prompts (a few KB, free)
    # ... run notebooks/real_world_test_colab.ipynb on Colab (free T4; ~0.90 $ to download the 7.65 GB model from GCS)
    uv run python -m scripts.real_world_test analyze    # downloads the latest results, scores them, writes a readable report
    uv run python -m scripts.real_world_test analyze --file ~/Downloads/results_v2.csv   # same, from a CSV downloaded from Colab

No endpoint, no Vertex AI job. Outputs in data/processed/real_world/ (not versioned).
"""

import argparse
import io
import json
from pathlib import Path

import pandas as pd
from google.cloud import storage

from src.constants import GCP_BUCKET_NAME, GCP_PROJECT_ID
from src.gcp_auth import get_credentials
from src.real_world import GCS_PREFIX, baseline_messages, load_facts, score_results, summary

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/processed/real_world"
HANDLER_PATH = ROOT / "src/handler.py"


def bucket() -> storage.Bucket:
    client = storage.Client(project=GCP_PROJECT_ID, credentials=get_credentials(GCP_PROJECT_ID))
    return client.bucket(GCP_BUCKET_NAME)


def prepare() -> None:
    facts = load_facts()
    prompts = {row.id: baseline_messages(row.fact) for row in facts.itertuples()}
    b = bucket()
    b.blob(f"{GCS_PREFIX}/inputs/handler.py").upload_from_filename(str(HANDLER_PATH))
    b.blob(f"{GCS_PREFIX}/inputs/facts.csv").upload_from_string(facts.to_csv(index=False), content_type="text/csv")
    b.blob(f"{GCS_PREFIX}/inputs/baseline_messages.json").upload_from_string(
        json.dumps(prompts, ensure_ascii=False), content_type="application/json"
    )
    print(f"✓ {len(facts)} facts, handler.py and baseline prompts uploaded to gs://{GCP_BUCKET_NAME}/{GCS_PREFIX}/inputs/")
    print("  Next: open notebooks/real_world_test_colab.ipynb in Colab (Runtime > Change runtime type > T4 GPU).")


def latest_results() -> tuple[str, pd.DataFrame]:
    blobs = sorted(bucket().list_blobs(prefix=f"{GCS_PREFIX}/results/"), key=lambda blob: blob.name)
    blobs = [blob for blob in blobs if blob.name.endswith(".csv")]
    if not blobs:
        raise SystemExit(f"No results in gs://{GCP_BUCKET_NAME}/{GCS_PREFIX}/results/: run the Colab notebook first.")
    return blobs[-1].name, pd.read_csv(io.BytesIO(blobs[-1].download_as_bytes())).fillna("")


def report(scored: pd.DataFrame, source: str) -> str:
    lines = [f"# Tests réels du modèle v2\n\nSource : `{source}`\n", "## Indicateurs automatiques\n"]
    lines.append(summary(scored).to_markdown(index=False, floatfmt=".2f"))
    lines.append("\n## Posts, fait par fait\n")
    for fact_id, group in scored.groupby("id", sort=False):
        first = group.iloc[0]
        lines.append(f"### {fact_id} · {first['group']}\n\n**Fait** : {first['fact']}  \n**Attendu** : {first['expectation']}\n")
        for _, row in group.iterrows():
            post = row["post"] or f"*(pas de post : {row.get('error', '') or 'vide'})*"
            quoted = "\n".join(f"> {line}" if line.strip() else ">" for line in str(post).split("\n"))
            lines.append(f"**{row['model']}** (mots du fait repris : {row['keyword_overlap']:.0%})\n\n{quoted}\n")
    return "\n".join(lines)


def analyze(file: Path | None = None) -> None:
    if file:
        source, results = file.name, pd.read_csv(file).fillna("")
    else:
        source, results = latest_results()
    facts = load_facts()[["id", "expectation"]]
    scored = score_results(results.drop(columns=["expectation"], errors="ignore").merge(facts, on="id", how="left"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scored.to_csv(OUT_DIR / "results_scored.csv", index=False)
    (OUT_DIR / "report.md").write_text(report(scored, source))
    print(summary(scored).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\n✓ Report: {OUT_DIR / 'report.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["prepare", "analyze"])
    parser.add_argument("--file", type=Path, help="analyze: local results CSV (downloaded from Colab) instead of GCS")
    args = parser.parse_args()
    prepare() if args.action == "prepare" else analyze(args.file.expanduser() if args.file else None)
