"""Real-world test of the v2 model on new facts (own facts, brief facts, edge cases), run on Colab.

The notebook notebooks/real_world_test_colab.ipynb loads the fine-tuned model with src/handler.py
(the exact endpoint code) and compares it with Phi-3 without fine-tuning, prompted with the brief
(system instruction + 3 brief examples). This module holds the parts that are tested locally:
the facts file, the few-shot messages of the baseline, and the scoring of the outputs.
"""

import re
from pathlib import Path

import pandas as pd

from src.absurd_generation import POSITIVE_EXAMPLES, POST_SYSTEM_INSTRUCTION, keyword_overlap, opening_key
from src.dataset_quality import emojis, ending_type, hashtags, post_body, starts_with_time, word_count

FACTS_PATH = Path(__file__).resolve().parents[1] / "data" / "real_world_facts.csv"
GCS_PREFIX = "linkedinifier/real_world"
V2_MODEL_URI = (
    "gs://sanluma-llmops/linkedinifier/vertexai-pipeline-root/123905721265/"
    "linkedinifier-training-pipeline-20261109192149/fine-tuning-component_-9105584517267062784/model"
)
BASE_MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"
N_SHOTS = 3


def load_facts(path: Path = FACTS_PATH) -> pd.DataFrame:
    facts = pd.read_csv(path, dtype=str).fillna("")
    if facts["id"].duplicated().any():
        raise ValueError(f"Duplicate ids in {path}")
    return facts


def baseline_messages(fact: str, n_shots: int = N_SHOTS) -> list[dict[str, str]]:
    """Chat messages for Phi-3 without fine-tuning: brief instruction, n brief examples, then the fact.

    The instruction goes in the first user turn (the handler only checks the length of the LAST user
    turn, which is the fact itself). An example whose fact is the one tested is skipped, so the
    baseline never sees the answer.
    """
    shots = [(f, p) for f, p in POSITIVE_EXAMPLES if f.strip().lower() != fact.strip().lower()][:n_shots]
    messages: list[dict[str, str]] = []
    for i, (example_fact, example_post) in enumerate(shots):
        content = f"{POST_SYSTEM_INSTRUCTION}\n\nINPUT: {example_fact}" if i == 0 else f"INPUT: {example_fact}"
        messages += [{"role": "user", "content": content}, {"role": "assistant", "content": example_post}]
    messages.append({"role": "user", "content": f"INPUT: {fact}"})
    return messages


def score(fact: str, post: str) -> dict:
    """Automatic indicators of one generated post (the human reading stays the real test)."""
    post = str(post or "")
    body = post_body(post)
    return {
        "empty": not post.strip(),
        "keyword_overlap": keyword_overlap(fact, post) if post.strip() else 0.0,
        "words": word_count(post),
        "hashtags": len(hashtags(post)),
        "emojis": len(emojis(post)),
        "time_opening": starts_with_time(body),
        "ending": ending_type(body) if body else "",
        "opening": opening_key(body),
        "french_output": bool(re.search(r"\b(je|j'|mon|ma|mes|nous|est|une|les|des)\b", body.lower())),
    }


def score_results(results: pd.DataFrame) -> pd.DataFrame:
    """results: one row per (fact, model) with columns id, group, fact, model, post."""
    scores = pd.DataFrame([score(f, p) for f, p in zip(results["fact"], results["post"])], index=results.index)
    return pd.concat([results, scores], axis=1)


def summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Means per model and group of facts."""
    table = scored.groupby(["model", "group"]).agg(
        n=("fact", "size"),
        empty=("empty", "mean"),
        keyword_overlap=("keyword_overlap", "mean"),
        words=("words", "mean"),
        hashtags=("hashtags", "mean"),
        time_opening=("time_opening", "mean"),
    )
    return table.reset_index()
