"""Data v2 - generate (banal fact -> absurd LinkedIn post) pairs with Gemini on Vertex AI.

1. Facts: N concrete everyday facts, spread over FACT_CATEGORIES -> data/processed/absurd_facts.jsonl
2. Posts: one post per fact with the brief's prompt, few-shot examples and a random exaggeration
   mechanism -> data/processed/absurd_pairs.jsonl, exported to data/processed/absurd_pairs.csv
   (columns: input, output, category, mechanism).

Both steps are resumable (already valid items are skipped) and print their cost.

Usage:
    uv run python -m scripts.generate_absurd_dataset --n-facts 20     # pilot
    uv run python -m scripts.generate_absurd_dataset --n-facts 1500   # full dataset
"""

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd
from google import genai
from google.genai import errors, types

from src.absurd_generation import (
    FACT_CATEGORIES,
    FACT_EXAMPLES,
    FACT_SYSTEM_INSTRUCTION,
    POSITIVE_EXAMPLES,
    POST_SYSTEM_INSTRUCTION,
    build_fact_prompt,
    build_post_prompt,
    draw_style,
    fact_errors,
    keyword_overlap,
    normalize_fact,
    normalize_post,
    opening_key,
    post_errors,
    rebalance_hashtag,
)
from src.constants import (
    ABSURD_FACTS_JSONL_PATH,
    ABSURD_FEW_SHOT,
    ABSURD_PAIRS_CSV_PATH,
    ABSURD_PAIRS_JSONL_PATH,
    ABSURD_TEMPERATURE,
    GCP_PROJECT_ID,
    GEMINI_LOCATION,
    GEMINI_MODEL,
    GEMINI_PRICE_INPUT_PER_M,
    GEMINI_PRICE_OUTPUT_PER_M,
)
from src.gcp_auth import get_credentials

ROOT = Path(__file__).resolve().parents[1]
FACTS_PER_CALL = 10
PROMPT_VERSION = 2  # v1: mechanism only; v2: + structure, length, emojis, opening, ending, overused patterns
MAX_ATTEMPTS = 3  # generations per post when it breaks a constraint
MAX_API_RETRIES = 6
RETRYABLE_CODES = {429, 500, 502, 503, 504}
REQUEST_TIMEOUT_MS = 60_000


def make_client() -> genai.Client:
    return genai.Client(
        vertexai=True,
        project=GCP_PROJECT_ID,
        location=GEMINI_LOCATION,
        credentials=get_credentials(GCP_PROJECT_ID),
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
    )


def call_gemini(client: genai.Client, prompt: str, system: str, max_tokens: int, as_json: bool = False):
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=ABSURD_TEMPERATURE,
        max_output_tokens=max_tokens,
        response_mime_type="application/json" if as_json else None,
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


def usage(response) -> dict:
    meta = response.usage_metadata
    return {
        "prompt_tokens": meta.prompt_token_count or 0,
        "output_tokens": (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0),
    }


def cost_usd(records: list[dict]) -> float:
    tokens_in = sum(r.get("prompt_tokens", 0) for r in records)
    tokens_out = sum(r.get("output_tokens", 0) for r in records)
    return (tokens_in * GEMINI_PRICE_INPUT_PER_M + tokens_out * GEMINI_PRICE_OUTPUT_PER_M) / 1e6


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


# ---- 1. Facts --------------------------------------------------------------------------------


def generate_facts(client: genai.Client, n_facts: int) -> list[dict]:
    path = ROOT / ABSURD_FACTS_JSONL_PATH
    facts = read_jsonl(path)
    seen = {f["fact"].lower() for f in facts} | {f.lower() for f in FACT_EXAMPLES}  # brief facts kept for the test set
    calls = []
    while len(facts) < n_facts:
        missing = n_facts - len(facts)
        # Spread over categories: the least represented first
        counts = {c: sum(f["category"] == c for f in facts) for c in FACT_CATEGORIES}
        category = min(FACT_CATEGORIES, key=lambda c: (counts[c], random.random()))
        # small calls for small runs, so that a pilot covers many categories
        per_call = min(FACTS_PER_CALL, max(2, n_facts // len(FACT_CATEGORIES)), missing)
        avoid = [f["fact"] for f in facts if f["category"] == category]
        response = call_gemini(client, build_fact_prompt(category, per_call, avoid), FACT_SYSTEM_INSTRUCTION, 1024, True)
        calls.append(usage(response))
        try:
            candidates = json.loads(response.text or "[]")
        except json.JSONDecodeError:
            candidates = []
        new = []
        for raw in candidates if isinstance(candidates, list) else []:
            fact = normalize_fact(raw)
            if fact.lower() in seen or fact_errors(fact):
                continue
            seen.add(fact.lower())
            new.append({"fact": fact, "category": category})
        new = new[:missing]
        append_jsonl(path, new)
        facts += new
        print(f"  facts: {len(facts)}/{n_facts} ({category}: +{len(new)})")
    if calls:
        print(f"✓ Facts: {len(calls)} calls, cost ≈ ${cost_usd(calls):.4f}")
    return facts[:n_facts]


# ---- 2. Posts --------------------------------------------------------------------------------


def generate_post(client: genai.Client, item: dict) -> dict:
    fact = item["fact"]
    rng = random.Random(int(hashlib.sha256(fact.encode()).hexdigest()[:8], 16))  # reproducible per fact
    style = draw_style(rng)
    positives = rng.sample(POSITIVE_EXAMPLES, ABSURD_FEW_SHOT)
    tokens = {"prompt_tokens": 0, "output_tokens": 0}
    post, problems = "", ["not generated"]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = call_gemini(client, build_post_prompt(fact, style, positives), POST_SYSTEM_INSTRUCTION, 2048)
        except Exception as exc:  # keep the batch alive, the fact is retried on the next run
            problems = [f"api error: {type(exc).__name__}: {str(exc)[:200]}"]
            break
        for key, value in usage(response).items():
            tokens[key] += value
        post = normalize_post(response.text or "")
        problems = post_errors(fact, post)
        if not problems:
            break
    return {
        **item,
        "post": post,
        "mechanism": style["mechanism"][0],
        "structure": style["structure"][0],
        "length": style["length"][0],
        "emojis": style["emojis"][0],
        "prompt_version": PROMPT_VERSION,
        "overlap": round(keyword_overlap(fact, post), 3),
        "attempts": attempt,
        "valid": not problems,
        "errors": problems,
        **tokens,
    }


def generate_posts(client: genai.Client, facts: list[dict], batch_size: int, regenerate_outdated: bool) -> None:
    path = ROOT / ABSURD_PAIRS_JSONL_PATH
    done = {
        r["fact"]
        for r in read_jsonl(path)
        if r["valid"] and (not regenerate_outdated or r.get("prompt_version", 1) == PROMPT_VERSION)
    }
    todo = [f for f in facts if f["fact"] not in done]
    print(f"Posts: {len(facts)} facts, {len(facts) - len(todo)} already done, {len(todo)} to generate")
    new_records = []
    with ThreadPoolExecutor(max_workers=batch_size) as pool:
        for start in range(0, len(todo), batch_size):
            records = list(pool.map(lambda f: generate_post(client, f), todo[start : start + batch_size]))
            append_jsonl(path, records)
            new_records += records
            print(f"  posts: {start + len(records)}/{len(todo)}, {sum(not r['valid'] for r in new_records)} invalid so far")
    if new_records:
        print(f"✓ Posts: {sum(r['attempts'] for r in new_records)} calls, cost ≈ ${cost_usd(new_records):.4f}")


def export_csv(facts: list[dict]) -> pd.DataFrame:
    wanted = {f["fact"] for f in facts}
    last = {r["fact"]: r for r in read_jsonl(ROOT / ABSURD_PAIRS_JSONL_PATH) if r["fact"] in wanted}
    valid = [r for r in last.values() if r["valid"]]
    invalid = [r for r in last.values() if not r["valid"]]
    pairs = pd.DataFrame(
        [
            {
                "input": r["fact"],
                "output": rebalance_hashtag(r["post"]),
                "category": r["category"],
                "mechanism": r["mechanism"],
                "structure": r.get("structure", ""),
                "prompt_version": r.get("prompt_version", 1),
            }
            for r in valid
        ]
    )
    pairs.to_csv(ROOT / ABSURD_PAIRS_CSV_PATH, index=False)
    print(f"✓ {len(pairs)} valid pairs saved to {ABSURD_PAIRS_CSV_PATH} ({len(invalid)} invalid)")
    for r in invalid[:10]:
        print(f"  invalid: {r['errors']} | {r['fact']!r}")
    print_diversity(pairs)
    return pairs


def print_diversity(pairs: pd.DataFrame) -> None:
    """Dataset-level checks of the brief's checklist (varied openings, endings, no overused pattern)."""
    if pairs.empty:
        return
    posts = pairs["output"]
    body = posts.str.replace(r"(\s*#\w+)+\s*$", "", regex=True).str.strip()
    top_opening = posts.apply(opening_key).value_counts(normalize=True)
    print("Diversity:")
    print(f"  most frequent opening: {top_opening.index[0]!r} ({top_opening.iloc[0]:.0%})")
    print(f"  ends with a question: {body.str.endswith(('?', '? 👇', '👇')).mean():.0%}")
    clock_time = posts.str.contains(r"^\W*\d{1,2}:\d{2}", regex=True).mean()
    print(f"  starts with a clock time: {clock_time:.0%}")
    for pattern in ["most people", "masterclass", "untrained eye", "#leadershipmindset"]:
        print(f"  contains {pattern!r}: {posts.str.lower().str.contains(pattern, regex=False).mean():.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-facts", type=int, required=True, help="number of facts (and posts) to generate")
    parser.add_argument("--export-only", action="store_true", help="only rebuild the CSV from the JSONL (no API call)")
    parser.add_argument("--batch-size", type=int, default=16, help="concurrent post requests")
    parser.add_argument(
        "--regenerate-outdated", action="store_true", help="regenerate posts made with an older prompt version"
    )
    args = parser.parse_args()

    if args.export_only:
        export_csv(read_jsonl(ROOT / ABSURD_FACTS_JSONL_PATH)[: args.n_facts])
        return
    print(f"Model {GEMINI_MODEL} ({GEMINI_LOCATION})")
    client = make_client()
    facts = generate_facts(client, args.n_facts)
    generate_posts(client, facts, args.batch_size, args.regenerate_outdated)
    export_csv(facts)


if __name__ == "__main__":
    main()
