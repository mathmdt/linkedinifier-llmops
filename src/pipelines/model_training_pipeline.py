"""Model training pipeline. Session 2: data transformation (fine-tuning, inference and evaluation come in session 3)."""

from kfp.dsl import pipeline

from src.pipeline_components.data_transformation_component import data_transformation_component


@pipeline(name="linkedinifier-training-pipeline")
def model_training_pipeline(
    raw_dataset_uri: str,
    train_test_split_ratio: float = 0.1,
) -> None:
    """Turn banal facts into LinkedIn posts: prepare the data for Phi-3 fine-tuning."""
    # Session 2 - data
    data_task = data_transformation_component(
        raw_dataset_uri=raw_dataset_uri,
        train_test_split_ratio=train_test_split_ratio,
    )
    data_task.set_display_name("data-transformation")
