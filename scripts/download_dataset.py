"""Download the LinkedIn influencers dataset from Kaggle into data/raw/.

Requires Kaggle credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY).

Usage:
    uv run python scripts/download_dataset.py
"""

import sys
from pathlib import Path

import kagglehub
from kagglehub import KaggleDatasetAdapter

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from constants import KAGGLE_DATASET, KAGGLE_FILE  # noqa: E402

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        KAGGLE_DATASET,
        KAGGLE_FILE,
        pandas_kwargs={"low_memory": False},
    )
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / KAGGLE_FILE
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows x {df.shape[1]} columns to {out}")


if __name__ == "__main__":
    main()
