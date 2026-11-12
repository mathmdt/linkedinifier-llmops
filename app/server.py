"""LinkedOut Loud: translator page + the Chainlit chat, in one web server.

Run (same modes as the Chainlit app):
    MOCK_MODE=1 uv run uvicorn app.server:app --reload   # free: real v2 posts on the closest test fact
    ECHO_MODE=1 uv run uvicorn app.server:app --reload   # free: echoes the fact
    uv run uvicorn app.server:app --reload               # deployed endpoint (GCP_ENDPOINT_ID in .env)

Then open http://localhost:8000 (page) or http://localhost:8000/chat (Chainlit chat).
"""

import random
import sys
from pathlib import Path

import requests
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import monitoring  # noqa: E402
from app.generation import INVALID_INPUT_MESSAGE, SAMPLE_POSTS, is_valid_fact, mode, starters  # noqa: E402
from app.presentation import card_props, split_hashtags  # noqa: E402

HOME = ROOT / "public" / "home"

app = FastAPI(title="LinkedOut Loud", docs_url=None, redoc_url=None)


class FactIn(BaseModel):
    fact: str
    session: str | None = None  # random id kept by the page, groups the posts of one visit in Langfuse


class FeedbackIn(BaseModel):
    traceId: str
    kind: str  # "copied" or "remixed"


def post_payload(fact: str, shown_fact: str, post: str) -> dict:
    body, tags = split_hashtags(post)
    return {**card_props(shown_fact, post), "typedFact": fact, "body": body, "tags": tags, "demo": shown_fact != fact}


@app.get("/api/config")
def config() -> dict:
    """Mode, example facts and a real v2 post to show on load."""
    first = random.choice(SAMPLE_POSTS)
    return {
        "mode": mode(),
        "starters": [{"label": label, "fact": fact} for label, fact in starters()],
        "initial": post_payload(first["fact"], first["fact"], first["post"]),
        "monitoring": monitoring.enabled(),
    }


@app.post("/api/generate")
async def generate_post(item: FactIn):
    fact = item.fact.strip()
    if not is_valid_fact(fact):  # do not pay for a generation that would go off the rails
        await run_in_threadpool(monitoring.record_rejected, item.fact, "page")
        return JSONResponse({"error": INVALID_INPUT_MESSAGE}, status_code=422)
    try:
        shown_fact, post, trace_id = await run_in_threadpool(monitoring.traced_generate, fact, "page", item.session)
    except requests.HTTPError as error:
        return JSONResponse({"error": f"Endpoint error {error.response.status_code}."}, status_code=502)
    except Exception as error:  # noqa: BLE001 - surface any error in the page
        return JSONResponse({"error": f"Could not reach the model: {error}"}, status_code=502)
    return {**post_payload(fact, shown_fact, post), "traceId": trace_id}


@app.post("/api/feedback")
async def feedback(item: FeedbackIn) -> dict:
    """Implicit feedback from the page: the post was copied, or remixed (another version asked)."""
    if item.kind not in monitoring.FEEDBACK_SCORES:
        return JSONResponse({"error": "unknown feedback"}, status_code=422)
    return {"recorded": await run_in_threadpool(monitoring.record_feedback, item.traceId, item.kind)}


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(HOME / "index.html")


app.mount("/home", StaticFiles(directory=HOME), name="home")

# The Chainlit chat (session 4) stays available at /chat
from chainlit.utils import mount_chainlit  # noqa: E402

mount_chainlit(app=app, target=str(ROOT / "app" / "main.py"), path="/chat")
