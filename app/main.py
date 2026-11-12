"""Session 4 - Chainlit app: type a banal fact, get an inspirational LinkedIn post.

Run:
    uv run chainlit run app/main.py -w

Modes without a deployed endpoint (free):
    MOCK_MODE=1 uv run chainlit run app/main.py -w   # real posts of the v2 model on its 150 test facts
    ECHO_MODE=1 uv run chainlit run app/main.py -w   # echoes the fact (plumbing test)

UI: theme in public/theme.json + public/style.css, post card in public/elements/PostCard.jsx.
The same app is also served at /chat by app/server.py, next to the LinkedOut Loud page.
"""

import sys
from pathlib import Path

import chainlit as cl
import requests

# Make `src.` and `app.` importable when launched with `chainlit run app/main.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.generation import (  # noqa: E402
    INVALID_INPUT_MESSAGE,
    MOCK_STARTERS,  # noqa: F401 - re-exported for tests
    STARTERS,  # noqa: F401
    is_valid_fact,
    starters,
)
from app import monitoring  # noqa: E402
from app.presentation import card_props  # noqa: E402


async def get_post(fact: str) -> tuple[str, str, str | None]:
    """Call the endpoint (or a free mode): (fact shown on the card, generated post, Langfuse trace id)."""
    return await cl.make_async(monitoring.traced_generate)(fact, "chat", cl.user_session.get("id"))


async def send_post(fact: str) -> None:
    """Show a writing indicator, generate, then display the post card."""
    loader = cl.Message(content="💡 *Turning your banal fact into thought leadership…*")
    await loader.send()
    try:
        shown_fact, post, trace_id = await get_post(fact)
    except requests.HTTPError as error:
        loader.content = f"⚠️ Endpoint error {error.response.status_code}: {error.response.text[:300]}"
        await loader.update()
        return
    except Exception as error:  # noqa: BLE001 - surface any error in the UI
        loader.content = f"⚠️ Could not reach the model: {error}"
        await loader.update()
        return
    await loader.remove()
    note = "" if shown_fact == fact else f"🧪 *Demo mode: closest test fact* — {shown_fact}"
    card = cl.CustomElement(name="PostCard", props={**card_props(shown_fact, post), "traceId": trace_id}, display="inline")
    await cl.Message(content=note, elements=[card]).send()


@cl.set_starters
async def set_starters() -> list[cl.Starter]:
    return [cl.Starter(label=label, message=message) for label, message in starters()]


@cl.on_message
async def on_message(message: cl.Message) -> None:
    if not is_valid_fact(message.content):  # do not pay for a generation that would go off the rails
        await cl.make_async(monitoring.record_rejected)(message.content, "chat")
        await cl.Message(content=f"**{INVALID_INPUT_MESSAGE}**").send()
        return
    await send_post(message.content.strip())


@cl.action_callback("regenerate")
async def on_regenerate(action: cl.Action) -> None:
    await cl.make_async(monitoring.record_feedback)(action.payload.get("traceId"), "remixed")
    await send_post(action.payload["fact"])


@cl.action_callback("copied")
async def on_copied(action: cl.Action) -> None:
    await cl.make_async(monitoring.record_feedback)(action.payload.get("traceId"), "copied")
