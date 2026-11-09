"""Session 4 - Chainlit app: type a banal fact, get an inspirational LinkedIn post.

Run:
    uv run chainlit run app/main.py -w

Set ECHO_MODE=1 to test the app without a deployed endpoint.
"""

import os
import sys
from pathlib import Path

import chainlit as cl
import requests

# Make `src.` and `app.` importable when launched with `chainlit run app/main.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.endpoint_client import predict  # noqa: E402
from src.constants import MAX_INPUT_CHARS, MAX_INPUT_WORDS  # noqa: E402

ECHO_MODE = os.getenv("ECHO_MODE", "0") == "1"
INVALID_INPUT_MESSAGE = (
    f"Please send one short sentence about something banal that happened to you "
    f"({MAX_INPUT_WORDS} words max), e.g. *I missed my train this morning.*"
)


def is_valid_fact(text: str) -> bool:
    """A fact is one short sentence: not empty, at most MAX_INPUT_WORDS words / MAX_INPUT_CHARS chars."""
    stripped = text.strip()
    return bool(stripped) and len(stripped.split()) <= MAX_INPUT_WORDS and len(stripped) <= MAX_INPUT_CHARS


@cl.on_chat_start
async def on_chat_start() -> None:
    await cl.Message(
        content=(
            "Tell me something banal that happened to you today "
            "(e.g. *I missed my train this morning.*), "
            "and I'll turn it into an inspirational LinkedIn post. 🚀"
        )
    ).send()


async def get_post(message: cl.Message) -> str:
    """Call the endpoint (or echo) and return the generated post."""
    if ECHO_MODE:
        return f"[echo] {message.content}"
    return await cl.make_async(predict)(message.content)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    if not is_valid_fact(message.content):  # do not pay for a generation that would go off the rails
        await cl.Message(content=INVALID_INPUT_MESSAGE).send()
        return
    try:
        answer = await get_post(message)
    except requests.HTTPError as error:
        answer = f"⚠️ Endpoint error {error.response.status_code}: {error.response.text[:300]}"
    except Exception as error:  # noqa: BLE001 - surface any error in the UI
        answer = f"⚠️ Could not reach the model: {error}"
    await cl.Message(content=answer).send()
