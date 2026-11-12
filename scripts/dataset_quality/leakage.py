"""Part 3 - Train/test leakage: are the test facts (and posts) near-copies of training ones?

Reproduces the exact pipeline split (data_transformation_component), checks it against the 150 test
facts of app/sample_posts.json, finds the closest train fact of each test fact, and measures the
v2 model's keyword_overlap separately on new and on leaked facts.

Usage: uv run python -m scripts.dataset_quality.leakage
"""

import json
import sys

import numpy as np
import pandas as pd
from datasets import Dataset

from scripts.dataset_quality.common import PAIRS_PATH, SAMPLE_POSTS_PATH, out_path, pct, save_json, short
from src.absurd_generation import keyword_overlap
from src.dataset_quality import (
    CLOSE_COSINE,
    NEAR_COSINE,
    NEAR_JACCARD,
    SEED,
    cross_jaccard,
    nearest_neighbours,
    post_body,
    shingles,
    tfidf_cosine,
)

TEST_SIZE = 0.1


def pipeline_split(path=PAIRS_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exactly the split of src/pipeline_components/data_transformation_component.py."""
    df = pd.read_csv(path, usecols=["input", "output"]).dropna()
    splits = Dataset.from_pandas(df, preserve_index=False).train_test_split(test_size=TEST_SIZE, seed=SEED)
    return splits["train"].to_pandas(), splits["test"].to_pandas()


def threshold_examples(nn: pd.DataFrame, column: str, pair_column: str, threshold: float, k: int = 3) -> dict:
    """k pairs just above and k just below a threshold, to judge whether it is well placed."""
    above = nn[nn[column] >= threshold].nsmallest(k, column)
    below = nn[nn[column] < threshold].nlargest(k, column)
    as_rows = lambda frame: [{"score": float(r[column]), "test": r["test"], "train": r[pair_column]} for _, r in frame.iterrows()]
    return {"threshold": threshold, "above": as_rows(above), "below": as_rows(below)}


def run() -> dict:
    train, test = pipeline_split()
    samples = json.loads(SAMPLE_POSTS_PATH.read_text())
    sample_facts = [s["fact"] for s in samples]
    if set(test["input"]) != set(sample_facts) or len(test) != len(samples):
        missing = set(sample_facts) - set(test["input"])
        sys.exit(
            f"Split mismatch: {len(test)} test facts, {len(samples)} in sample_posts.json, "
            f"{len(missing)} sample facts not in the reproduced test split. Stop: leakage numbers would be wrong."
        )

    train_facts, test_facts = train["input"].tolist(), test["input"].tolist()
    nn = nearest_neighbours(test_facts, train_facts)
    counts = nn["leak"].value_counts().to_dict()
    nn.sort_values(["cosine", "keyword_jaccard"], ascending=False).to_csv(out_path("leakage_facts.csv"), index=False)

    # Posts: test reference post vs closest train post (word TF-IDF cosine and 5-gram Jaccard, on the body)
    train_bodies, test_bodies = [post_body(p) for p in train["output"]], [post_body(p) for p in test["output"]]
    post_cos = tfidf_cosine(test_bodies, analyzer="word", other_texts=train_bodies)
    post_jac = cross_jaccard([shingles(b) for b in test_bodies], [shingles(b) for b in train_bodies])
    best = post_cos.argmax(axis=1)
    posts = pd.DataFrame(
        {
            "test_fact": test_facts,
            "cosine": post_cos.max(axis=1),
            "jaccard_5gram": post_jac.max(axis=1),
            "test_post": test_bodies,
            "train_post": [train_bodies[j] for j in best],
        }
    ).sort_values("cosine", ascending=False)
    posts.to_csv(out_path("leakage_posts.csv"), index=False)

    # Impact on the v2 model results (posts generated on the test facts)
    model = pd.DataFrame(samples).rename(columns={"fact": "test", "post": "model_post"})
    model["model_overlap"] = [keyword_overlap(f, p) for f, p in zip(model["test"], model["model_post"])]
    ref = dict(zip(test["input"], test["output"]))
    model["reference_overlap"] = [keyword_overlap(f, ref[f]) for f in model["test"]]
    model = model.merge(nn[["test", "leak", "cosine", "keyword_jaccard"]], on="test")
    model["group"] = np.where(model["leak"] == "new", "new", "near-identical or close")
    impact = {
        group: {
            "n": int(len(frame)),
            "model_overlap": float(frame["model_overlap"].mean()),
            "reference_overlap": float(frame["reference_overlap"].mean()),
        }
        for group, frame in [("all", model), *model.groupby("group")]
    }
    impact["by_leak"] = {k: {"n": int(len(f)), "model_overlap": float(f["model_overlap"].mean())} for k, f in model.groupby("leak")}
    model.to_csv(out_path("leakage_model_impact.csv"), index=False)

    results = {
        "n_train": len(train),
        "n_test": len(test),
        "split_matches_sample_posts": True,
        "thresholds": {"near_cosine": NEAR_COSINE, "near_jaccard": NEAR_JACCARD, "close_cosine": CLOSE_COSINE},
        "fact_counts": {k: int(counts.get(k, 0)) for k in ("near-identical", "close", "new")},
        "fact_cosine": nn["cosine"].describe().to_dict(),
        "fact_jaccard": nn["keyword_jaccard"].describe().to_dict(),
        "top20_facts": nn.sort_values(["cosine", "keyword_jaccard"], ascending=False).head(20).to_dict("records"),
        "posts": {
            "cosine": posts["cosine"].describe().to_dict(),
            "jaccard_5gram": posts["jaccard_5gram"].describe().to_dict(),
            "above_cosine_0.8": int((posts["cosine"] >= 0.8).sum()),
            "above_jaccard_0.5": int((posts["jaccard_5gram"] >= 0.5).sum()),
            "top5": posts.head(5).to_dict("records"),
        },
        "impact": impact,
        "threshold_examples": {
            "cosine_0.8": threshold_examples(nn, "cosine", "train_by_cosine", NEAR_COSINE),
            "cosine_0.6": threshold_examples(nn, "cosine", "train_by_cosine", CLOSE_COSINE),
            "jaccard_0.6": threshold_examples(nn, "keyword_jaccard", "train_by_jaccard", NEAR_JACCARD),
        },
    }
    save_json("leakage.json", results)
    return results


def print_summary(r: dict) -> None:
    print("== Part 3 · Train/test leakage ==")
    print(f"split: {r['n_train']} train / {r['n_test']} test, matches app/sample_posts.json: {r['split_matches_sample_posts']}")
    print(f"test facts: {r['fact_counts']}")
    for row in r["top20_facts"][:5]:
        print(f"   cos {row['cosine']:.2f} jac {row['keyword_jaccard']:.2f} | {row['test']} || {row['train_by_cosine']}")
    p = r["posts"]
    print(f"posts: max cosine mean {p['cosine']['mean']:.3f} max {p['cosine']['max']:.3f} | "
          f"max 5-gram Jaccard {p['jaccard_5gram']['max']:.3f} | >= thresholds: {p['above_cosine_0.8']}, {p['above_jaccard_0.5']}")
    for group, x in r["impact"].items():
        if group != "by_leak":
            print(f"keyword_overlap v2 [{group}] n={x['n']}: model {pct(x['model_overlap'])}, reference {pct(x['reference_overlap'])}")
    print("by leak class: " + ", ".join(f"{k} n={v['n']} {pct(v['model_overlap'])}" for k, v in r["impact"]["by_leak"].items()))
    for name, ex in r["threshold_examples"].items():
        print(f"-- threshold {name}")
        for side in ("above", "below"):
            for e in ex[side]:
                print(f"   {side} {e['score']:.2f} | {short(e['test'], 70)} || {short(e['train'], 70)}")


if __name__ == "__main__":
    print_summary(run())
