"""Compile the Kubeflow pipeline and submit it to Vertex AI Pipelines.

Usage:
    uv run python -m scripts.pipeline_runner                  # submit and return
    uv run python -m scripts.pipeline_runner --wait           # submit and wait for the end
    uv run python -m scripts.pipeline_runner --compile-only   # only write the JSON spec
    uv run python -m scripts.pipeline_runner --epochs 1 --max-train-samples 200 --max-samples 5 --wait  # quick run
"""

import argparse

from google.cloud import aiplatform
from kfp import compiler

from src.constants import (
    GCP_PROJECT_ID,
    GCP_REGION,
    PIPELINE_NAME,
    PIPELINE_ROOT_PATH,
    RAW_DATASET_URI,
    TRAIN_TEST_SPLIT_RATIO,
)
from src.gcp_auth import get_credentials
from src.pipelines.model_training_pipeline import model_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-ratio", type=float, default=TRAIN_TEST_SPLIT_RATIO, help="Test share")
    parser.add_argument("--epochs", type=int, default=3, help="Fine-tuning epochs")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-train-samples", type=int, default=-1, help="Training rows (-1 = all)")
    parser.add_argument("--max-samples", type=int, default=-1, help="Test rows for inference (-1 = all)")
    parser.add_argument("--no-cache", action="store_true", help="Disable step caching")
    parser.add_argument("--compile-only", action="store_true", help="Only write the JSON spec")
    parser.add_argument("--wait", action="store_true", help="Wait for the run to finish")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    package_path = f"{PIPELINE_NAME}.json"
    compiler.Compiler().compile(pipeline_func=model_training_pipeline, package_path=package_path)
    print(f"✓ Pipeline compiled to {package_path}")
    if args.compile_only:
        return

    aiplatform.init(project=GCP_PROJECT_ID, location=GCP_REGION, credentials=get_credentials(GCP_PROJECT_ID))
    job = aiplatform.PipelineJob(
        display_name=PIPELINE_NAME,
        template_path=package_path,
        pipeline_root=PIPELINE_ROOT_PATH,
        parameter_values={
            "raw_dataset_uri": RAW_DATASET_URI,
            "train_test_split_ratio": args.split_ratio,
            "num_train_epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "max_train_samples": args.max_train_samples,
            "inference_max_samples": args.max_samples,
        },
        enable_caching=not args.no_cache,
    )
    job.submit()
    # `submit()` logs the console link: follow it to watch the run.
    print(f"✓ Pipeline submitted: {job.resource_name}")
    if args.wait:
        job.wait()
        print(f"✓ Pipeline finished: {job.state.name}")


if __name__ == "__main__":
    main()
