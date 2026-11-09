"""Unit tests of the Kubeflow components, run locally through `.python_func`."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.pipeline_components.data_transformation_component import data_transformation_component


class FakeArtifact(SimpleNamespace):
    """Minimal stand-in for a KFP Output[Dataset] artifact."""

    def __init__(self, path: str) -> None:
        super().__init__(path=path, metadata={})


@pytest.fixture
def pairs_csv(tmp_path) -> str:
    path = tmp_path / "pairs.csv"
    pd.DataFrame(
        {
            "input": [f"I missed train {i}." for i in range(20)],
            "output": [f"Post {i}: missing a train taught me everything. 🚆 #mindset" for i in range(20)],
            "post_id": [f"post_{i:05d}" for i in range(20)],
            "author": ["someone"] * 20,
        }
    ).to_csv(path, index=False)
    return str(path)


def run_component(pairs_csv: str, tmp_path, name: str = "") -> tuple[FakeArtifact, FakeArtifact]:
    train = FakeArtifact(str(tmp_path / f"train{name}.csv"))
    test = FakeArtifact(str(tmp_path / f"test{name}.csv"))
    data_transformation_component.python_func(
        raw_dataset_uri=pairs_csv, train_test_split_ratio=0.2, train_dataset=train, test_dataset=test
    )
    return train, test


def test_data_transformation_split_and_format(pairs_csv, tmp_path):
    train, test = run_component(pairs_csv, tmp_path)

    train_df, test_df = pd.read_csv(train.path), pd.read_csv(test.path)
    assert (len(train_df), len(test_df)) == (16, 4)
    assert (train.metadata["num_rows"], test.metadata["num_rows"]) == (16, 4)
    assert list(train_df.columns) == ["messages"]

    messages = json.loads(train_df["messages"].iloc[0])
    assert [m["role"] for m in messages] == ["user", "assistant"]
    index = messages[0]["content"].removeprefix("I missed train ").removesuffix(".")
    assert messages[1]["content"] == f"Post {index}: missing a train taught me everything. 🚆 #mindset"


def test_data_transformation_is_reproducible(pairs_csv, tmp_path):
    first = pd.read_csv(run_component(pairs_csv, tmp_path, "a")[1].path)
    second = pd.read_csv(run_component(pairs_csv, tmp_path, "b")[1].path)
    assert first["messages"].tolist() == second["messages"].tolist()


def test_train_and_test_do_not_overlap(pairs_csv, tmp_path):
    train, test = run_component(pairs_csv, tmp_path)
    train_msgs = set(pd.read_csv(train.path)["messages"])
    assert train_msgs.isdisjoint(pd.read_csv(test.path)["messages"])
