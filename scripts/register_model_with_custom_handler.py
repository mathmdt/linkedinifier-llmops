"""Session 4 - Upload handler.py next to the fine-tuned model and register it in Vertex AI.

Usage:
    uv run python -m scripts.register_model_with_custom_handler --model-uri gs://.../fine-tuning-component_<id>/model

    # New version of an existing model:
    uv run python -m scripts.register_model_with_custom_handler --model-uri gs://... \\
        --parent-model projects/<num>/locations/europe-west2/models/<model-id>
"""

import argparse
from pathlib import Path

from google.cloud import aiplatform, storage

from src.constants import GCP_PROJECT_ID, GCP_REGION, MODEL_DISPLAY_NAME, SERVING_CONTAINER_IMAGE_URI
from src.gcp_auth import get_credentials

HANDLER_PATH = Path(__file__).parents[1] / "src" / "handler.py"


def split_gcs_uri(uri: str) -> tuple[str, str]:
    """gs://bucket/a/b/ -> ("bucket", "a/b")."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected a gs:// URI, got {uri}")
    bucket, _, prefix = uri.removeprefix("gs://").partition("/")
    return bucket, prefix.rstrip("/")


def upload_handler(model_uri: str) -> str:
    """Upload src/handler.py as <model_uri>/handler.py."""
    bucket_name, prefix = split_gcs_uri(model_uri)
    client = storage.Client(project=GCP_PROJECT_ID, credentials=get_credentials(GCP_PROJECT_ID))
    blob = client.bucket(bucket_name).blob(f"{prefix}/handler.py")
    blob.upload_from_filename(str(HANDLER_PATH))
    destination = f"gs://{bucket_name}/{blob.name}"
    print(f"✓ handler.py uploaded to {destination}")
    return destination


def register_model(
    model_uri: str, model_name: str, description: str, parent_model: str | None = None
) -> aiplatform.Model:
    """Register the model directory in Vertex AI Model Registry."""
    aiplatform.init(project=GCP_PROJECT_ID, location=GCP_REGION, credentials=get_credentials(GCP_PROJECT_ID))
    model = aiplatform.Model.upload(
        display_name=model_name,
        description=description,
        artifact_uri=model_uri.rstrip("/"),
        serving_container_image_uri=SERVING_CONTAINER_IMAGE_URI,
        serving_container_ports=[8080],
        parent_model=parent_model,
        is_default_version=True,
        labels={"base_model": "phi-3-mini-4k-instruct", "project": "linkedinifier"},
    )
    model.wait()
    print(f"✓ Model registered: {model.resource_name} (version {model.version_id})")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-uri", required=True, help="gs:// URI of the model artifact directory")
    parser.add_argument("--model-name", default=MODEL_DISPLAY_NAME, help="Display name in the Model Registry")
    parser.add_argument("--description", default="Phi-3-mini fine-tuned with QLoRA to write LinkedIn posts")
    parser.add_argument("--parent-model", default=None, help="Resource name of an existing model (new version)")
    args = parser.parse_args()

    upload_handler(args.model_uri)
    register_model(args.model_uri, args.model_name, args.description, args.parent_model)


if __name__ == "__main__":
    main()
