"""Generate the 'banal fact' (model input) for each cleaned LinkedIn post with Gemini on Vertex AI.

Reads data/processed/posts_clean.csv, appends one JSON line per post to data/processed/pairs.jsonl
(resumable: posts that already have a valid fact are skipped), then exports
data/processed/linkedin_pairs.csv (columns: input, output, post_id, author).

Usage:
    uv run python scripts/generate_inputs.py --limit 20   # pilot
    uv run python scripts/generate_inputs.py              # all posts
"""

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import google.auth
import httpx
import pandas as pd
from google import genai
from google.genai import errors, types

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from constants import (  # noqa: E402
    CLEAN_POSTS_PATH,
    GCP_PROJECT_ID,
    GEMINI_LOCATION,
    GEMINI_MODEL,
    GEMINI_PRICE_INPUT_PER_M,
    GEMINI_PRICE_OUTPUT_PER_M,
    GEMINI_TEMPERATURE,
    PAIRS_CSV_PATH,
    PAIRS_JSONL_PATH,
)
from input_generation import SYSTEM_INSTRUCTION, build_prompt, fact_errors, normalize_fact  # noqa: E402

MAX_ATTEMPTS = 3  # generations per post when the fact breaks a constraint
MAX_API_RETRIES = 6  # retries per call on quota / server / network errors
RETRYABLE_CODES = {429, 500, 502, 503, 504}
REQUEST_TIMEOUT_MS = 60_000


def make_client() -> genai.Client:
    # Force the quota project: the local ADC may point to another project.
    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"], quota_project_id=GCP_PROJECT_ID
    )
    return genai.Client(
        vertexai=True,
        project=GCP_PROJECT_ID,
        location=GEMINI_LOCATION,
        credentials=credentials,
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),  # a hung call is retried, not waited on forever
    )


def call_gemini(client: genai.Client, prompt: str) -> types.GenerateContentResponse:
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=GEMINI_TEMPERATURE,
        max_output_tokens=200,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )
    for retry in range(MAX_API_RETRIES + 1):
        try:
            return client.models.generate_content(model=GEMINI_MODEL, contents=prompt, config=config)
        except (errors.APIError, httpx.TransportError) as exc:
            code = getattr(exc, "code", None)
            if retry == MAX_API_RETRIES or (code is not None and code not in RETRYABLE_CODES):
                raise
            delay = min(60, 2**retry) + random.uniform(0, 1)
            print(f"    API error {code or type(exc).__name__}, retry {retry + 1} in {delay:.0f}s")
            time.sleep(delay)
    raise RuntimeError("unreachable")


def generate_fact(client: genai.Client, post: pd.Series) -> dict:
    """Generate a fact for one post, regenerating if it breaks a constraint."""
    record = {"post_id": post.post_id, "author": post.author, "model": GEMINI_MODEL}
    tokens = {"prompt_tokens": 0, "output_tokens": 0, "thought_tokens": 0}
    prompt = build_prompt(post.output)
    fact, problems = "", ["not generated"]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = call_gemini(client, prompt)
        except Exception as exc:  # keep the batch alive, the post will be retried on the next run
            problems = [f"api error: {type(exc).__name__}: {str(exc)[:200]}"]
            break
        usage = response.usage_metadata
        tokens["prompt_tokens"] += usage.prompt_token_count or 0
        tokens["output_tokens"] += usage.candidates_token_count or 0
        tokens["thought_tokens"] += usage.thoughts_token_count or 0
        fact = normalize_fact(response.text or "")
        problems = fact_errors(fact)
        if not problems:
            break
    return record | tokens | {"input": fact, "attempts": attempt, "valid": not problems, "errors": problems}


def load_records(path: Path) -> dict[str, dict]:
    """Last record per post_id (a post can be retried on a later run)."""
    if not path.exists():
        return {}
    with path.open() as f:
        return {r["post_id"]: r for r in map(json.loads, f)}


def cost_usd(records: list[dict]) -> float:
    input_tokens = sum(r["prompt_tokens"] for r in records)
    output_tokens = sum(r["output_tokens"] + r["thought_tokens"] for r in records)
    return (input_tokens * GEMINI_PRICE_INPUT_PER_M + output_tokens * GEMINI_PRICE_OUTPUT_PER_M) / 1e6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="process at most this many posts in total (pilot)")
    parser.add_argument("--batch-size", type=int, default=16, help="concurrent requests per batch")
    args = parser.parse_args()

    # Shuffle with a fixed seed so a pilot covers various authors and engagement levels.
    posts = pd.read_csv(ROOT / CLEAN_POSTS_PATH).sample(frac=1, random_state=42)
    if args.limit:
        posts = posts.head(args.limit)

    jsonl = ROOT / PAIRS_JSONL_PATH
    done = {pid for pid, r in load_records(jsonl).items() if r["valid"]}
    todo = posts[~posts["post_id"].isin(done)]
    print(f"Model {GEMINI_MODEL} ({GEMINI_LOCATION}) | {len(posts)} posts selected, "
          f"{len(posts) - len(todo)} already done, {len(todo)} to generate")

    client = make_client()
    new_records = []
    with ThreadPoolExecutor(max_workers=args.batch_size) as pool:
        for start in range(0, len(todo), args.batch_size):
            batch = todo.iloc[start : start + args.batch_size]
            records = list(pool.map(lambda p: generate_fact(client, p), [row for _, row in batch.iterrows()]))
            with jsonl.open("a") as f:  # incremental save after each batch
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
            new_records += records
            print(f"  {start + len(batch):>5}/{len(todo)} done, "
                  f"{sum(not r['valid'] for r in new_records)} invalid so far")

    records = load_records(jsonl)
    valid = [r for r in records.values() if r["valid"]]
    invalid = [r for r in records.values() if not r["valid"]]
    if new_records:
        print(f"\nThis run: {len(new_records)} posts, cost ≈ ${cost_usd(new_records):.4f}, "
              f"{sum(r['attempts'] for r in new_records)} calls")
    print(f"Total in {jsonl.relative_to(ROOT)}: {len(valid)} valid, {len(invalid)} invalid")
    for r in invalid[:10]:
        print(f"  invalid {r['post_id']}: {r['errors']} -> {r['input']!r}")

    # Export the valid pairs, in the order of posts_clean.csv.
    all_posts = pd.read_csv(ROOT / CLEAN_POSTS_PATH)
    facts = pd.DataFrame(valid, columns=["post_id", "input"])
    pairs = all_posts.merge(facts, on="post_id")[["input", "output", "post_id", "author"]]
    pairs.to_csv(ROOT / PAIRS_CSV_PATH, index=False)
    print(f"Saved {len(pairs)} pairs to {PAIRS_CSV_PATH}")


if __name__ == "__main__":
    main()
