"""Session 4 - Deploy the registered model to a Vertex AI endpoint on a T4 GPU, or tear it down.

An endpoint is billed every hour a model is deployed on it, even without requests:
~0.84 USD/h for n1-standard-8 (~0.44 USD/h) + T4 (~0.40 USD/h). Estimate from the public prices,
to check in the GCP billing reports. Delete it right after the demo.

Usage:
    uv run python -m scripts.deploy_endpoint                    # deploy the default version of the model
    uv run python -m scripts.deploy_endpoint --model <resource> # deploy a given model / version
    uv run python -m scripts.deploy_endpoint --delete           # undeploy and delete the endpoint (GCP_ENDPOINT_ID)
"""

import argparse

from google.cloud import aiplatform

from src.constants import (
    ENDPOINT_DISPLAY_NAME,
    GCP_ENDPOINT_ID,
    GCP_PROJECT_ID,
    GCP_REGION,
    MODEL_DISPLAY_NAME,
    SERVING_ACCELERATOR_TYPE,
    SERVING_MACHINE_TYPE,
)
from src.gcp_auth import get_credentials


def latest_model(display_name: str) -> aiplatform.Model:
    """Most recently created model with this display name (its default version)."""
    models = aiplatform.Model.list(filter=f'display_name="{display_name}"', order_by="create_time desc")
    if not models:
        raise SystemExit(f"No model named {display_name}: run scripts/register_model_with_custom_handler.py first")
    return models[0]


def deploy(model: aiplatform.Model) -> aiplatform.Endpoint:
    endpoint = aiplatform.Endpoint.create(display_name=ENDPOINT_DISPLAY_NAME)
    print(f"✓ Endpoint created: {endpoint.resource_name}")
    print(f"  Deploying {model.resource_name} (version {model.version_id}), this takes 15-30 min...")
    model.deploy(
        endpoint=endpoint,
        machine_type=SERVING_MACHINE_TYPE,
        accelerator_type=SERVING_ACCELERATOR_TYPE,
        accelerator_count=1,
        min_replica_count=1,
        max_replica_count=1,
        traffic_percentage=100,
        deploy_request_timeout=3600,
    )
    print("✓ Model deployed. Add this line to .env:")
    print(f'GCP_ENDPOINT_ID="{endpoint.name}"')
    return endpoint


def delete(endpoint_id: str) -> None:
    endpoint = aiplatform.Endpoint(endpoint_id)
    endpoint.undeploy_all()
    endpoint.delete()
    print(f"✓ Endpoint {endpoint_id} undeployed and deleted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help="Model resource name (default: latest registered model)")
    parser.add_argument("--delete", action="store_true", help="Undeploy and delete the endpoint GCP_ENDPOINT_ID")
    args = parser.parse_args()

    aiplatform.init(project=GCP_PROJECT_ID, location=GCP_REGION, credentials=get_credentials(GCP_PROJECT_ID))
    if args.delete:
        if not GCP_ENDPOINT_ID:
            raise SystemExit("GCP_ENDPOINT_ID is empty in .env")
        delete(GCP_ENDPOINT_ID)
        return
    model = aiplatform.Model(args.model) if args.model else latest_model(MODEL_DISPLAY_NAME)
    deploy(model)


if __name__ == "__main__":
    main()
