"""Generation shared by the two interfaces (LinkedOut Loud page and Chainlit chat), without Chainlit.

Modes without a deployed endpoint (free):
    MOCK_MODE=1   real posts of the v2 model on its 150 test facts (closest fact to the one typed)
    ECHO_MODE=1   echoes the fact (plumbing test)
"""

import json
import os
import time
from pathlib import Path

from app.presentation import closest_sample
from src.constants import MAX_INPUT_CHARS, MAX_INPUT_WORDS

ECHO_MODE = os.getenv("ECHO_MODE", "0") == "1"
MOCK_MODE = os.getenv("MOCK_MODE", "0") == "1"
SAMPLE_POSTS: list[dict] = json.loads((Path(__file__).parent / "sample_posts.json").read_text())
MOCK_DELAY_SECONDS = 1.2  # feel of a real generation

INVALID_INPUT_MESSAGE = (
    f"Please send one short sentence about something banal that happened to you "
    f"({MAX_INPUT_WORDS} words max), e.g. I missed my train this morning."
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


def mode() -> str:
    return "echo" if ECHO_MODE else "mock" if MOCK_MODE else "endpoint"


def starters() -> list[tuple[str, str]]:
    return MOCK_STARTERS if MOCK_MODE else STARTERS


def is_valid_fact(text: str) -> bool:
    """A fact is one short sentence: not empty, at most MAX_INPUT_WORDS words / MAX_INPUT_CHARS chars."""
    stripped = text.strip()
    return bool(stripped) and len(stripped.split()) <= MAX_INPUT_WORDS and len(stripped) <= MAX_INPUT_CHARS


def generate(fact: str) -> tuple[str, str]:
    """Blocking call to the endpoint (or a free mode). Returns (fact shown on the card, generated post)."""
    if ECHO_MODE:
        return fact, f"[echo] {fact}"
    if MOCK_MODE:  # real post of the v2 model on the closest test fact
        time.sleep(MOCK_DELAY_SECONDS)
        sample = closest_sample(fact, SAMPLE_POSTS)
        return sample["fact"], sample["post"]
    from app.endpoint_client import predict  # needs GCP credentials, only in endpoint mode

    return fact, predict(fact)
