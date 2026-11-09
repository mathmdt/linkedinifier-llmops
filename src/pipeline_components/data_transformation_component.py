"""Session 2 - Data transformation component.

Reads the LinkedIn pairs CSV from GCS (input = banal fact, output = LinkedIn post),
converts each row to the Phi-3 conversational format, splits train/test and writes
both splits as CSV.

The `messages` column is written as a JSON string so that downstream
components can reliably parse it back with `json.loads`.
"""

from kfp.dsl import Dataset, Output, component


@component(
    base_image="python:3.11-slim",
    packages_to_install=[
        "pandas>=2.2.0,<3",  # pandas 3 needs fsspec>=2025.7, datasets 4.0.0 pins fsspec<=2025.3.0
        "datasets==4.0.0",
        "gcsfs",
    ],
)
def data_transformation_component(
    raw_dataset_uri: str,
    train_test_split_ratio: float,
    train_dataset: Output[Dataset],
    test_dataset: Output[Dataset],
    seed: int = 42,
) -> None:
    """Format and split the LinkedIn pairs for Phi-3 fine-tuning.

    Args:
        raw_dataset_uri: gs:// URI (or local path) of the pairs CSV (columns input, output).
        train_test_split_ratio: share of the data kept for the test set.
        train_dataset: output artifact for the training split (CSV).
        test_dataset: output artifact for the test split (CSV).
        seed: random seed for a reproducible split.
    """
    import json
    import logging

    import pandas as pd
    from datasets import Dataset as HFDataset

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("data_transformation")

    def to_messages(example: dict) -> dict:
        """Convert one pair to the conversational format expected by SFTTrainer."""
        return {
            "messages": [
                {"role": "user", "content": example["input"]},
                {"role": "assistant", "content": example["output"]},
            ]
        }

    def write_split(split: HFDataset, path: str) -> None:
        """Write a split to CSV, serialising `messages` as JSON."""
        rows = [{"messages": json.dumps(m, ensure_ascii=False)} for m in split["messages"]]
        pd.DataFrame(rows).to_csv(path, index=False)

    logger.info("Reading raw dataset from %s", raw_dataset_uri)
    df = pd.read_csv(raw_dataset_uri, usecols=["input", "output"]).dropna()
    logger.info("Loaded %d rows", len(df))

    dataset = HFDataset.from_pandas(df, preserve_index=False)
    formatted = dataset.map(to_messages, remove_columns=dataset.column_names)
    splits = formatted.train_test_split(test_size=train_test_split_ratio, seed=seed)
    logger.info("Train size: %d | Test size: %d", len(splits["train"]), len(splits["test"]))
    logger.info("Example: %s", splits["train"][0]["messages"])

    logger.info("Writing train dataset to %s", train_dataset.path)
    write_split(splits["train"], train_dataset.path)
    logger.info("Writing test dataset to %s", test_dataset.path)
    write_split(splits["test"], test_dataset.path)

    train_dataset.metadata["num_rows"] = len(splits["train"])
    test_dataset.metadata["num_rows"] = len(splits["test"])
    logger.info("Data transformation completed successfully")
