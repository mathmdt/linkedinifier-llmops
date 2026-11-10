"""Shared paths and helpers of the dataset quality scripts (local, free: no LLM, no GCP)."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAIRS_PATH = ROOT / "data/processed/absurd_pairs.csv"
V1_PAIRS_PATH = ROOT / "data/processed/linkedin_pairs.csv"
SAMPLE_POSTS_PATH = ROOT / "app/sample_posts.json"
OUT_DIR = ROOT / "data/processed/quality"


def load_pairs() -> pd.DataFrame:
    if not PAIRS_PATH.exists():
        sys.exit(
            f"{PAIRS_PATH} is missing. Download it (read-only, < 1 cent):\n"
            "  gsutil cp gs://sanluma-llmops/linkedinifier/absurd_pairs.csv data/processed/"
        )
    return pd.read_csv(PAIRS_PATH)


def out_path(name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR / name


def save_json(name: str, data) -> Path:
    path = out_path(name)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=float))
    return path


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f} %"


def short(text: str, limit: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
