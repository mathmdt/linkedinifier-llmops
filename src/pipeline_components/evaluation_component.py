"""Session 3 - Evaluation component: ragas metrics + LinkedIn style metrics on the test predictions.

There is no single right post for a banal fact, so overlap metrics (ROUGE, BLEU, string
similarity) stay low by nature: they are mostly useful to compare runs. Exact match is dropped
(always 0 on long free text). Style metrics check that the generated posts look like the real
ones: length, hashtags, emojis.

The model output is first cleaned with `clean_hashtags` (runaway hashtag lists), the same
post-processing as in serving. The raw output is kept in the CSV and its hashtag count logged.
"""

from kfp.dsl import Dataset, Input, Metrics, Output, component


@component(
    base_image="cicirello/pyaction:3.11",  # ships with git, needed by ragas
    packages_to_install=[
        "ragas==0.2.15",
        "langchain<1",
        "langchain-core<1",
        "langchain-community<0.4",
        "langchain-openai<1",
        "rouge-score>=0.1.2",
        "sacrebleu>=2.4.3",
        "rapidfuzz>=3.10.0",
        "pandas>=2.2.0,<3",
    ],
)
def evaluation_component(
    predictions: Input[Dataset],
    evaluation_results: Output[Dataset],
    metrics: Output[Metrics],
) -> None:
    """Compute per-sample metrics (CSV) and aggregated metrics (Kubeflow)."""
    import logging
    import re
    import unicodedata

    import pandas as pd
    from ragas import SingleTurnSample
    from ragas.metrics import BleuScore, NonLLMStringSimilarity, RougeScore

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("evaluation")

    metric_definitions = [RougeScore(), BleuScore(), NonLLMStringSimilarity()]
    overlap_names = [m.name for m in metric_definitions]

    # Copy of src/post_processing.clean_hashtags (components cannot import src/);
    # tests/test_post_processing.py checks that both stay identical.
    def clean_hashtags(text: str, max_trailing: int = 5) -> str:
        hashtag_re = re.compile(r"#\w+")
        trailing_block = re.search(r"(?:\s*#\w+)+\s*$", text)
        body, tail = (text[: trailing_block.start()], trailing_block.group()) if trailing_block else (text, "")
        seen = {tag.lower() for tag in hashtag_re.findall(body)}
        kept = []
        for tag in hashtag_re.findall(tail):
            if tag.lower() not in seen and len(kept) < max_trailing:
                seen.add(tag.lower())
                kept.append(tag)
        return " ".join(part for part in [body.strip(), " ".join(kept)] if part)

    def compute_metrics(user_input: str, response: str, reference: str) -> dict:
        sample = SingleTurnSample(
            user_input=str(user_input), response=str(response), reference=str(reference)
        )
        return {m.name: m.single_turn_score(sample) for m in metric_definitions}

    def style(text: str, prefix: str) -> dict:
        text = str(text)
        return {
            f"{prefix}_chars": len(text),
            f"{prefix}_has_hashtag": int(bool(re.search(r"#\w+", text))),
            f"{prefix}_hashtags": len(re.findall(r"#\w+", text)),
            f"{prefix}_has_emoji": int(any(unicodedata.category(ch) == "So" for ch in text)),
        }

    df = pd.read_csv(predictions.path).fillna("")
    df["raw_response"] = df["extracted_response"]
    df["extracted_response"] = df["raw_response"].apply(clean_hashtags)
    logger.info("Evaluating %d predictions with %s + style metrics", len(df), overlap_names)

    scores = [
        compute_metrics(row.user_input, row.extracted_response, row.reference)
        | style(row.extracted_response, "response")
        | style(row.reference, "reference")
        | {"raw_response_hashtags": len(re.findall(r"#\w+", row.raw_response))}
        for row in df.itertuples()
    ]
    results = pd.concat([df.reset_index(drop=True), pd.DataFrame(scores)], axis=1)
    results.to_csv(evaluation_results.path, index=False)
    logger.info("Per-sample results written to %s", evaluation_results.path)

    for name in overlap_names:
        metrics.log_metric(f"{name}_mean", round(float(results[name].mean()), 4))
        metrics.log_metric(f"{name}_min", round(float(results[name].min()), 4))
    for name in ["chars", "has_hashtag", "hashtags", "has_emoji"]:
        for prefix in ["response", "reference"]:
            metrics.log_metric(f"{prefix}_{name}_mean", round(float(results[f"{prefix}_{name}"].mean()), 4))
    metrics.log_metric("raw_response_hashtags_mean", round(float(results["raw_response_hashtags"].mean()), 4))
    metrics.log_metric("num_samples", len(results))
    logger.info("Aggregated: %s", results.select_dtypes("number").mean().round(4).to_dict())
