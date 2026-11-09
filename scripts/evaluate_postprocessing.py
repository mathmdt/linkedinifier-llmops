"""Measure the effect of the post-processing on existing predictions (free: no new generation).

Downloads (read-only) the predictions CSV of a pipeline run, applies `postprocess_post` to
`extracted_response`, and prints a before / after / real posts table. Writes 3 examples to
data/processed/postprocessing_examples.md.

It cannot measure the decoding-time anti-loop (GeneratedOnlyRepetitionPenalty): that needs a
new generation.

Usage:
    uv run python -m scripts.evaluate_postprocessing
    uv run python -m scripts.evaluate_postprocessing --run-id linkedinifier-training-pipeline-<...>
"""

import argparse
import io
import re
import unicodedata
from collections import Counter

import pandas as pd
from google.cloud import aiplatform, storage

from src.constants import GCP_BUCKET_NAME, GCP_PROJECT_ID, GCP_REGION
from src.gcp_auth import get_credentials
from src.post_processing import postprocess_post

DEFAULT_RUN_ID = "linkedinifier-training-pipeline-20261109132533"
EXAMPLES_PATH = "data/processed/postprocessing_examples.md"
SHORT_POST_CHARS = 150


def download_predictions(run_id: str) -> pd.DataFrame:
    """Read-only download of the `predictions` artifact of the inference step of a run."""
    credentials = get_credentials(GCP_PROJECT_ID)
    aiplatform.init(project=GCP_PROJECT_ID, location=GCP_REGION, credentials=credentials)
    job = aiplatform.PipelineJob.get(run_id).gca_resource
    uri = next(
        artifact.uri
        for task in job.job_detail.task_details
        for name, output in task.outputs.items()
        if name == "predictions"
        for artifact in output.artifacts
    )
    blob_name = uri.removeprefix(f"gs://{GCP_BUCKET_NAME}/")
    client = storage.Client(project=GCP_PROJECT_ID, credentials=credentials)
    data = client.bucket(GCP_BUCKET_NAME).blob(blob_name).download_as_bytes()
    print(f"✓ Predictions downloaded from {uri}")
    return pd.read_csv(io.BytesIO(data)).fillna("")


def max_opening_repeats(text: str) -> int:
    """Highest number of sentences sharing the same opening (3 first words)."""
    sentences = [s for s in re.split(r"(?<=[.!?…])\s+|\n+", text) if len(s.split()) >= 3]
    openings = Counter(" ".join(re.sub(r"[^\w\s']", " ", s.lower()).split()[:3]) for s in sentences)
    return max(openings.values(), default=0)


def is_cut(text: str) -> bool:
    """Ends neither with final punctuation, a hashtag nor an emoji."""
    stripped = text.strip().rstrip("️‍")
    if not stripped:
        return False
    return not (re.search(r"[.!?…)\"”’]$|#\w+$", stripped) or unicodedata.category(stripped[-1]) == "So")


def describe(texts: pd.Series) -> dict[str, str]:
    hashtags = texts.apply(lambda t: len(re.findall(r"#\w+", t)))
    pct = lambda mask: f"{100 * mask.mean():.0f} %"  # noqa: E731
    return {
        "Posts en boucle (même ouverture ≥ 4 fois)": pct(texts.apply(max_opening_repeats) >= 4),
        "Posts coupés en pleine phrase": pct(texts.apply(is_cut)),
        "Longueur moyenne": f"{texts.str.len().mean():.0f} car.",
        f"Posts vides ou < {SHORT_POST_CHARS} car.": pct(texts.str.strip().str.len() < SHORT_POST_CHARS),
        "Posts avec hashtag": pct(hashtags > 0),
        "Hashtags par post": f"{hashtags.mean():.1f}",
        "Posts avec emoji": pct(texts.apply(lambda t: any(unicodedata.category(c) == "So" for c in t))),
        "Posts avec un saut de paragraphe": pct(texts.str.contains("\n\n")),
        "Posts avec puces": pct(texts.str.contains(r"(?m)^• ")),
    }


def write_examples(df: pd.DataFrame, after: pd.Series, path: str) -> None:
    """3 examples: the loopiest one, a cut one, a list-like one (or the next ones)."""
    loops = df["extracted_response"].apply(max_opening_repeats)
    picks = [int(loops.idxmax())]
    picks += [i for i in df.index if is_cut(df.at[i, "extracted_response"]) and i not in picks][:1]
    picks += [i for i in df.index if "\n\n• " in after[i] and i not in picks][:1]
    picks += [i for i in df.index if i not in picks][: 3 - len(picks)]
    lines = ["# Post-traitement : exemples avant / après", ""]
    for n, i in enumerate(picks[:3], 1):
        lines += [
            f"## Exemple {n}",
            "",
            f"**Fait** : {df.at[i, 'user_input']}",
            "",
            "**Avant**",
            "",
            "```text",
            df.at[i, "extracted_response"],
            "```",
            "",
            "**Après**",
            "",
            "```text",
            after[i],
            "```",
            "",
        ]
    with open(path, "w") as file:
        file.write("\n".join(lines))
    print(f"✓ Examples written to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID, help="Pipeline run holding the predictions")
    args = parser.parse_args()

    df = download_predictions(args.run_id)
    after = df["extracted_response"].apply(postprocess_post)
    table = pd.DataFrame(
        {
            "Avant": describe(df["extracted_response"]),
            "Après": describe(after),
            "Vrais posts": describe(df["reference"]),
        }
    )
    print(f"\n{len(df)} predictions of {args.run_id}\n")
    print(table.to_markdown())
    write_examples(df, after, EXAMPLES_PATH)


if __name__ == "__main__":
    main()
