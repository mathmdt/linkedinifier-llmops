"""Session 5 - Monitoring of the app with Langfuse (Langfuse Cloud, free Hobby plan).

Enabled only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (.env); otherwise every
function falls back to plain generation and nothing is sent. One generation = 1 trace, 1 generation
observation and 1 or 2 scores, i.e. about 4 Langfuse units (Hobby plan: 50,000 units per month).

What is recorded:
- each generation: typed fact, post, interface (page or chat), mode, latency, words, hashtags,
  demo flag (mock mode shows the closest test fact), errors;
- scores: "hype" (0-100, presentation.hype_score), "remixed" (the user asked for another
  version: implicit thumbs-down) and "copied" (the user copied the post: implicit thumbs-up);
- rejected inputs (empty or too long: the model is not called), as WARNING events.
"""

import os
import re
import time

from app import generation
from app.presentation import hype_score
from src.constants import MAX_NEW_TOKENS, MODEL_DISPLAY_NAME

MODEL_NAME = f"{MODEL_DISPLAY_NAME}-v2"  # Phi-3-mini + LoRA trained on the v2 (absurd) dataset
FEEDBACK_SCORES = {"copied", "remixed"}

_client = None


def enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def client():
    """Langfuse client, created on first use (reads LANGFUSE_* from the environment)."""
    global _client
    if _client is None and enabled():
        from langfuse import Langfuse

        _client = Langfuse(environment=generation.mode())  # endpoint / mock / echo kept apart
    return _client


def post_metadata(post: str) -> dict:
    return {"words": len(post.split()), "hashtags": len(re.findall(r"#\w+", post))}


def traced_generate(fact: str, interface: str, session_id: str | None = None) -> tuple[str, str, str | None]:
    """generation.generate + a Langfuse trace. Returns (shown fact, post, trace id or None)."""
    lf = client()
    if lf is None:
        return (*generation.generate(fact), None)

    from langfuse import propagate_attributes

    with propagate_attributes(session_id=session_id, tags=[interface, generation.mode()], trace_name="linkedin-post"):
        with lf.start_as_current_observation(
            name="phi3-v2",
            as_type="generation",
            input={"fact": fact},
            model=MODEL_NAME,
            model_parameters={"max_new_tokens": MAX_NEW_TOKENS, "temperature": 0.7, "top_p": 0.9},
            metadata={"interface": interface, "mode": generation.mode()},
        ) as observation:
            start = time.perf_counter()
            try:
                shown_fact, post = generation.generate(fact)
            except Exception as error:
                observation.update(level="ERROR", status_message=str(error)[:500],
                                   metadata={"latency_s": round(time.perf_counter() - start, 2)})
                raise
            observation.update(
                output=post,
                metadata={"latency_s": round(time.perf_counter() - start, 2), "shown_fact": shown_fact,
                          "demo": shown_fact != fact, **post_metadata(post)},
            )
            trace_id = lf.get_current_trace_id()
    lf.create_score(name="hype", value=hype_score(post), trace_id=trace_id, data_type="NUMERIC")
    return shown_fact, post, trace_id


def record_feedback(trace_id: str | None, name: str) -> bool:
    """Implicit feedback on a post: 'copied' or 'remixed'. Returns True if sent."""
    lf = client()
    if lf is None or not trace_id or name not in FEEDBACK_SCORES:
        return False
    lf.create_score(name=name, value=1, trace_id=trace_id, data_type="BOOLEAN")
    return True


def record_rejected(text: str, interface: str) -> None:
    """An input refused before calling the model (empty or too long)."""
    lf = client()
    if lf is None:
        return
    with lf.start_as_current_observation(
        name="rejected-input", as_type="guardrail", input={"text": text[:500]}, level="WARNING",
        metadata={"interface": interface, "words": len(text.split()), "chars": len(text)},
    ):
        pass
