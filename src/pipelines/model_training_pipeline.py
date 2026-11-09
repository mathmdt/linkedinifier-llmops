"""Model training pipeline: data -> fine-tuning -> inference -> evaluation."""

from kfp.dsl import pipeline

from src.pipeline_components.data_transformation_component import data_transformation_component
from src.pipeline_components.evaluation_component import evaluation_component
from src.pipeline_components.fine_tuning_component import fine_tuning_component
from src.pipeline_components.inference_component import inference_component

GPU_TYPE = "NVIDIA_TESLA_T4"  # the only GPU with quota in europe-west2 for this project


@pipeline(name="linkedinifier-training-pipeline")
def model_training_pipeline(
    raw_dataset_uri: str,
    train_test_split_ratio: float = 0.1,
    num_train_epochs: int = 3,
    learning_rate: float = 2e-4,
    max_train_samples: int = -1,
    inference_max_samples: int = -1,
) -> None:
    """Fine-tune Phi-3 to turn banal facts into LinkedIn posts, then predict and evaluate on the test set."""
    # Session 2 - data
    data_task = data_transformation_component(
        raw_dataset_uri=raw_dataset_uri,
        train_test_split_ratio=train_test_split_ratio,
    )
    data_task.set_display_name("data-transformation")

    # Session 3 - fine-tuning on GPU
    fine_tuning_task = fine_tuning_component(
        train_dataset=data_task.outputs["train_dataset"],
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        max_train_samples=max_train_samples,
    )
    fine_tuning_task.set_display_name("fine-tuning")
    fine_tuning_task.set_accelerator_type(GPU_TYPE).set_accelerator_limit(1)
    fine_tuning_task.set_cpu_limit("16")
    fine_tuning_task.set_memory_limit("50G")

    # Session 3 - inference on GPU
    inference_task = inference_component(
        model=fine_tuning_task.outputs["model"],
        test_dataset=data_task.outputs["test_dataset"],
        max_samples=inference_max_samples,
    )
    inference_task.set_display_name("inference")
    inference_task.set_accelerator_type(GPU_TYPE).set_accelerator_limit(1)
    inference_task.set_cpu_limit("8")
    inference_task.set_memory_limit("32G")

    # Session 3 - evaluation (CPU)
    evaluation_task = evaluation_component(
        predictions=inference_task.outputs["predictions"],
    )
    evaluation_task.set_display_name("evaluation")
