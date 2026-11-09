"""Session 4 - Chainlit app: type a banal fact, get an inspirational LinkedIn post.

Run:
    uv run chainlit run app/main.py -w

Modes without a deployed endpoint (free):
    MOCK_MODE=1 uv run chainlit run app/main.py -w   # real posts of the v2 model on its 150 test facts
    ECHO_MODE=1 uv run chainlit run app/main.py -w   # echoes the fact (plumbing test)

UI: theme in public/theme.json + public/style.css, post card in public/elements/PostCard.jsx.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import chainlit as cl
import requests

# Make `src.` and `app.` importable when launched with `chainlit run app/main.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.endpoint_client import predict  # noqa: E402
from app.presentation import card_props, closest_sample  # noqa: E402
from src.constants import MAX_INPUT_CHARS, MAX_INPUT_WORDS  # noqa: E402

ECHO_MODE = os.getenv("ECHO_MODE", "0") == "1"
MOCK_MODE = os.getenv("MOCK_MODE", "0") == "1"
SAMPLE_POSTS = json.loads((Path(__file__).parent / "sample_posts.json").read_text())

INVALID_INPUT_MESSAGE = (
    f"Please send **one short sentence** about something banal that happened to you "
    f"({MAX_INPUT_WORDS} words max), e.g. *I missed my train this morning.*"
)

STARTERS = [
    ("🚆 Missed my train", "I missed my train this morning."),
    ("☕ Broken coffee machine", "The coffee machine at my office has been broken since Monday."),
    ("🥐 Croissants at the meeting", "My colleague brought croissants to the meeting."),
    ("🌧️ Forgot my umbrella", "I forgot my umbrella and got wet on the way home."),
]
MOCK_STARTERS = [  # facts of the test set, so that mock mode shows their real post
    ("🪥 Last drop of toothpaste", "I squeezed the exact last drop of toothpaste onto my brush."),
    ("🧈 New butter knife", "I bought a stainless steel butter knife at the cookware shop."),
    ("🐕 Dog and pinecone", "My dog carried a dry pinecone onto the living room rug."),
    ("🛒 Groceries in one trip", "I carried all my grocery bags from the car inside in one trip."),
]


def is_valid_fact(text: str) -> bool:
    """A fact is one short sentence: not empty, at most MAX_INPUT_WORDS words / MAX_INPUT_CHARS chars."""
    stripped = text.strip()
    return bool(stripped) and len(stripped.split()) <= MAX_INPUT_WORDS and len(stripped) <= MAX_INPUT_CHARS


async def get_post(fact: str) -> tuple[str, str]:
    """Call the endpoint (or a free mode) and return (fact shown on the card, generated post)."""
    if ECHO_MODE:
        return fact, f"[echo] {fact}"
    if MOCK_MODE:  # real post of the v2 model on the closest test fact
        await asyncio.sleep(1.2)  # feel of a real generation
        sample = closest_sample(fact, SAMPLE_POSTS)
        return sample["fact"], sample["post"]
    return fact, await cl.make_async(predict)(fact)


async def send_post(fact: str) -> None:
    """Show a writing indicator, generate, then display the post card."""
    loader = cl.Message(content="💡 *Turning your banal fact into thought leadership…*")
    await loader.send()
    try:
        shown_fact, post = await get_post(fact)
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
    card = cl.CustomElement(name="PostCard", props=card_props(shown_fact, post), display="inline")
    await cl.Message(content=note, elements=[card]).send()


@cl.set_starters
async def set_starters() -> list[cl.Starter]:
    return [cl.Starter(label=label, message=message) for label, message in (MOCK_STARTERS if MOCK_MODE else STARTERS)]


@cl.on_message
async def on_message(message: cl.Message) -> None:
    if not is_valid_fact(message.content):  # do not pay for a generation that would go off the rails
        await cl.Message(content=INVALID_INPUT_MESSAGE).send()
        return
    await send_post(message.content.strip())


@cl.action_callback("regenerate")
async def on_regenerate(action: cl.Action) -> None:
    await send_post(action.payload["fact"])
