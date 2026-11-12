"""Part 1 - Structure checks: validity, missing values, duplicates, distributions, balance.

Usage: uv run python -m scripts.dataset_quality.structure
"""

from collections import Counter

import pandas as pd

from scripts.dataset_quality.common import load_pairs, out_path, pct, save_json
from src.absurd_generation import keyword_overlap, post_errors
from src.dataset_quality import emojis, hashtags, normalize_for_dedup, percentile_summary, word_count


def error_type(error: str) -> str:
    """'134 words' -> 'words': group post_errors messages by type."""
    return error.split(" ", 1)[1] if error[0].isdigit() else error


def run(df: pd.DataFrame | None = None) -> dict:
    df = load_pairs() if df is None else df
    errors = Counter()
    invalid_rows = []
    for i, row in df.iterrows():
        try:
            found = post_errors(str(row["input"]), str(row["output"]))
        except Exception as exc:  # report, do not hide
            found = [f"exception {type(exc).__name__}: {exc}"]
        errors.update(error_type(e) for e in found)
        if found:
            invalid_rows.append({"row": int(i), "errors": found, "input": row["input"]})

    facts, posts = df["input"].astype(str), df["output"].astype(str)
    stats = pd.DataFrame(
        {
            "words": posts.map(word_count),
            "hashtags": posts.map(lambda p: len(hashtags(p))),
            "has_emoji": posts.map(lambda p: bool(emojis(p))),
            "overlap": [keyword_overlap(f, p) for f, p in zip(facts, posts)],
        }
    )
    balance = {}
    for column in ("category", "structure", "mechanism"):
        grouped = pd.concat([df[column], stats], axis=1).groupby(column)
        table = grouped.agg(n=("words", "size"), overlap=("overlap", "mean"), words=("words", "mean"))
        table = table.sort_values("n", ascending=False)
        table.to_csv(out_path(f"structure_balance_{column}.csv"))
        balance[column] = {
            "groups": len(table),
            "min": int(table["n"].min()),
            "max": int(table["n"].max()),
            "table": table.round(3).reset_index().to_dict("records"),
        }

    results = {
        "n_pairs": len(df),
        "post_errors": dict(errors),
        "invalid_rows": invalid_rows,
        "missing": {c: int(v) for c, v in df.isna().sum().items()},
        "empty_strings": {c: int((df[c].astype(str).str.strip() == "").sum()) for c in ("input", "output")},
        "duplicates": {
            "facts_exact": int(facts.duplicated().sum()),
            "posts_exact": int(posts.duplicated().sum()),
            "pairs_exact": int(df.duplicated(["input", "output"]).sum()),
            "facts_normalized": int(facts.map(normalize_for_dedup).duplicated().sum()),
            "posts_normalized": int(posts.map(normalize_for_dedup).duplicated().sum()),
        },
        "words": percentile_summary(stats["words"]),
        "hashtags": {**percentile_summary(stats["hashtags"]), "distribution": stats["hashtags"].value_counts().sort_index().to_dict()},
        "emoji_share": float(stats["has_emoji"].mean()),
        "keyword_overlap_mean": float(stats["overlap"].mean()),
        "keyword_overlap_zero_share": float((stats["overlap"] == 0).mean()),
        "balance": balance,
    }
    save_json("structure.json", results)
    return results


def print_summary(r: dict) -> None:
    print("== Part 1 · Structure ==")
    print(f"pairs: {r['n_pairs']} | post_errors: {r['post_errors'] or 'none'}")
    print(f"missing: {r['missing']} | duplicates: {r['duplicates']}")
    w = r["words"]
    print(f"words/post: mean {w['mean']:.0f}, p5 {w['p5']:.0f}, p95 {w['p95']:.0f}")
    print(f"hashtags/post: mean {r['hashtags']['mean']:.2f} | posts with emoji: {pct(r['emoji_share'])}")
    print(f"keyword_overlap: {pct(r['keyword_overlap_mean'])} | posts at 0: {pct(r['keyword_overlap_zero_share'])}")
    for column, b in r["balance"].items():
        print(f"{column}: {b['groups']} groups, {b['min']} to {b['max']} pairs")


if __name__ == "__main__":
    print_summary(run())
