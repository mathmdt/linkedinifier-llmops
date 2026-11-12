"""Session 5 - LLM as a judge on the posts traced in Langfuse.

Reads the generations of the app (observations "phi3-v2") from Langfuse, has Gemini rate each post with the
human annotation grid (docs/annotation_guide.md), and writes the scores back on the same trace:
judge_pertinence, judge_humour, judge_serieux_total, judge_coherence, judge_style_linkedin (1-5),
judge_overall (mean, with the judge's comment) and judge_exclude (boolean).
Posts already judged are skipped, so the script can be run again after each demo.

    uv run python -m scripts.llm_judge --dry-run                 # lists the posts to judge, no Gemini call
    uv run python -m scripts.llm_judge                           # environment "endpoint" (the real demo)
    uv run python -m scripts.llm_judge --environment mock        # the free tests in demo mode

Cost: Gemini on Vertex AI, about 0.003 USD per post (estimate, printed at the end).
"""

import argparse
import time

from google.genai import types

from app import monitoring
from scripts.generate_absurd_dataset import cost_usd, make_client, usage
from src.constants import GEMINI_MODEL
from src.llm_judge import CRITERIA, JUDGE_SYSTEM, fact_of, judge_prompt, parse_verdict

JUDGE_TEMPERATURE = 0.0  # the most stable rating possible
PAGE_SIZE = 100


def already_judged(lf, environment: str) -> set[str]:
    """Trace ids that already have a judge_overall score."""
    judged, cursor = set(), None
    while True:
        page = lf.api.scores.get_many(name="judge_overall", environment=environment, fields="subject",
                                      limit=PAGE_SIZE, cursor=cursor)
        for score in page.data:
            subject = getattr(score, "subject", None)
            trace_id = getattr(subject, "trace_id", None) or getattr(subject, "id", None)
            if trace_id:
                judged.add(trace_id)
        cursor = getattr(page.meta, "cursor", None)
        if not page.data or not cursor:
            return judged


def generations(lf, environment: str, limit: int) -> list:
    """Successful phi3-v2 generations, most recent first."""
    found, cursor = [], None
    while len(found) < limit:
        page = lf.api.observations.get_many(name="phi3-v2", type="GENERATION", environment=environment,
                                            fields="core,basic,io,metadata", limit=PAGE_SIZE, cursor=cursor)
        found += [o for o in page.data if o.output and o.level != "ERROR"]
        cursor = getattr(page.meta, "cursor", None)
        if not page.data or not cursor:
            break
    return found[:limit]


def written_from(observation) -> str:
    """The fact the post was written from: in mock mode, the closest test fact (metadata shown_fact)."""
    metadata = observation.metadata if isinstance(observation.metadata, dict) else {}
    return str(metadata.get("shown_fact") or fact_of(observation.input))


def ask_judge(client, fact: str, post: str):
    config = types.GenerateContentConfig(
        system_instruction=JUDGE_SYSTEM,
        temperature=JUDGE_TEMPERATURE,
        max_output_tokens=1024,
        response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )
    return client.models.generate_content(model=GEMINI_MODEL, contents=judge_prompt(fact, post), config=config)


def write_scores(lf, observation, verdict: dict) -> None:
    # Same environment as the post (the Langfuse client defaults to the mode of the app, i.e. "endpoint")
    common = {"trace_id": observation.trace_id, "observation_id": observation.id, "environment": observation.environment}
    for name in CRITERIA:
        lf.create_score(name=f"judge_{name}", value=verdict[name], data_type="NUMERIC", **common)
    lf.create_score(name="judge_overall", value=verdict["overall"], data_type="NUMERIC",
                    comment=verdict["comment"], **common)
    lf.create_score(name="judge_exclude", value=1 if verdict["exclude"] else 0, data_type="BOOLEAN", **common)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--environment", default="endpoint", choices=["endpoint", "mock", "echo"])
    parser.add_argument("--limit", type=int, default=50, help="maximum number of posts to judge (cost control)")
    parser.add_argument("--dry-run", action="store_true", help="list the posts to judge, without calling Gemini")
    args = parser.parse_args()

    lf = monitoring.client()
    if lf is None:
        raise SystemExit("Langfuse keys missing: set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env")
    judged = already_judged(lf, args.environment)
    todo = [o for o in generations(lf, args.environment, args.limit + len(judged)) if o.trace_id not in judged]
    todo = todo[: args.limit]
    print(f"{len(todo)} post(s) to judge in '{args.environment}' ({len(judged)} already judged)")
    if args.dry_run or not todo:
        for o in todo:
            print(f"  {o.trace_id[:8]}  {written_from(o)[:70]}")
        return

    client, records, results = make_client(), [], []
    for i, observation in enumerate(todo, 1):
        fact, post = written_from(observation), str(observation.output)
        try:
            response = ask_judge(client, fact, post)
            records.append(usage(response))
            verdict = parse_verdict(response.text or "")
        except Exception as error:  # noqa: BLE001 - one bad answer must not stop the batch
            print(f"  [{i}/{len(todo)}] {observation.trace_id[:8]} skipped: {error}")
            continue
        write_scores(lf, observation, verdict)
        results.append(verdict)
        print(f"  [{i}/{len(todo)}] {verdict['overall']:.1f}/5  {fact[:55]:55s}  {verdict['comment'][:70]}")
        time.sleep(0.2)
    lf.flush()

    if results:
        print("\nMeans:", {name: round(sum(r[name] for r in results) / len(results), 2) for name in [*CRITERIA, "overall"]},
              f"| excluded: {sum(r['exclude'] for r in results)}")
    print(f"Gemini cost: ~{cost_usd(records):.4f} USD for {len(records)} call(s). Scores visible in Langfuse.")


if __name__ == "__main__":
    main()
