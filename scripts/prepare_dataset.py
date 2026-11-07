"""Clean the raw LinkedIn posts and keep the most engaging ones.

Reads data/raw/influencers_data.csv, writes data/processed/posts_clean.csv
(columns: post_id, author, output, reactions, comments).

Usage:
    uv run python scripts/prepare_dataset.py
"""

import sys
import textwrap
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from constants import (  # noqa: E402
    CLEAN_POSTS_PATH,
    MAX_AUTHOR_SHARE,
    MAX_POST_CHARS,
    MIN_POST_CHARS,
    N_POSTS,
    RAW_POSTS_PATH,
)
from data_processing import (  # noqa: E402
    clean_text,
    dedup_key,
    ends_cleanly,
    has_broken_chars,
    is_translated,
    select_top_posts,
)


def log(step: str, df: pd.DataFrame) -> None:
    print(f"  {step:<45} {len(df):>7,}")


def main() -> None:
    raw = pd.read_csv(ROOT / RAW_POSTS_PATH, low_memory=False)
    print("Posts kept after each filter:")
    log("raw rows", raw)

    df = raw.rename(columns={"Unnamed: 0": "source_row", "name": "author", "content": "output"})
    df = df[["source_row", "author", "output", "reactions", "comments"]]
    df = df[df["output"].notna() & (df["output"].str.strip() != "")]
    log("non-empty content", df)

    df = df[~df["output"].map(is_translated)]
    log("not flagged 'See translation' (non-English)", df)

    df = df[~df["output"].map(has_broken_chars)]
    log("no corrupted emoji (U+FFFD)", df)

    df = df.assign(output=df["output"].map(clean_text))
    df = df[df["output"] != ""]
    log("cleaned ('…see more', URLs, whitespace)", df)

    # Keep the most engaging copy of each duplicate.
    df = df.sort_values(["reactions", "comments"], ascending=False, kind="stable")
    df = df[~df["output"].map(dedup_key).duplicated()]
    log("deduplicated", df)

    lengths = df["output"].str.len()
    df = df[lengths.between(MIN_POST_CHARS, MAX_POST_CHARS)]
    log(f"length {MIN_POST_CHARS}-{MAX_POST_CHARS} chars", df)

    df = df[df["output"].map(ends_cleanly)]
    log("ends cleanly (punctuation, hashtag, emoji)", df)

    max_per_author = int(N_POSTS * MAX_AUTHOR_SHARE)
    df = select_top_posts(df, N_POSTS, max_per_author)
    log(f"top {N_POSTS} by engagement (<= {max_per_author}/author)", df)

    df.insert(0, "post_id", df["source_row"].map(lambda i: f"post_{i:05d}"))
    df = df[["post_id", "author", "output", "reactions", "comments"]]
    out = ROOT / CLEAN_POSTS_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved {len(df):,} posts to {out.relative_to(ROOT)}")

    print("\nLength (chars):")
    print(df["output"].str.len().describe().round(0).to_string())
    print("\nEngagement (reactions + comments):")
    print((df["reactions"] + df["comments"]).describe().round(0).to_string())
    print(f"\nAuthors: {df['author'].nunique()} | top 10:")
    print(df["author"].value_counts().head(10).to_string())

    print("\nExamples:")
    for _, row in df.sample(3, random_state=42).iterrows():
        print(f"\n[{row.post_id}] {row.author} ({row.reactions:,} reactions, {row.comments:,} comments)")
        print(textwrap.fill(row.output, width=100, initial_indent="  ", subsequent_indent="  "))


if __name__ == "__main__":
    main()
