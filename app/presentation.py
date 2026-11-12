"""Session 4 - Presentation of a generated post in the Chainlit app (pure functions, no Chainlit import).

Everything here is cosmetic and deterministic (same post -> same numbers), so that a post
does not change when the page re-renders.
"""

import hashlib
import re
import unicodedata

HEADLINES = [
    "Chief Inspiration Officer | Ex-Intern | Coffee Evangelist",
    "Visionary • Disruptor • Keynote Speaker (pending)",
    "Thought Leader in Thinking | 500+ connections",
    "Helping people help people help people",
    "Serial Optimist | Building the future, one post at a time",
    "Growth Mindset Architect | Humbled. Grateful. Blessed.",
    "Passionate about Passion | Opinions are my employer's",
    "Lifelong Learner | Unlearning | Relearning",
]

BUZZWORDS = (
    "learn", "lesson", "journey", "grateful", "humbled", "leader", "growth", "mindset",
    "success", "vulnerab", "passion", "inspir", "mentor", "impact", "authentic", "excited",
    "proud", "purpose", "resilien", "believe", "dream", "opportunit",
    # corporate jargon of the v2 (absurd) posts
    "synerg", "strateg", "operation", "optimi", "efficien", "scal", "disrupt", "stakeholder",
    "visionar", "execut", "framework", "kpi", "roi", "leverag", "alignment", "excellence",
)

HYPE_LEVELS = [
    (40, "Mildly inspired"),
    (70, "Thought leader"),
    (90, "Keynote material"),
    (101, "Visionary 🚀"),
]


def _stable_int(text: str, salt: str) -> int:
    return int(hashlib.sha256(f"{salt}:{text}".encode()).hexdigest()[:8], 16)


def pick_headline(fact: str) -> str:
    """Same fact -> same fake author headline (also across regenerations)."""
    return HEADLINES[_stable_int(fact, "headline") % len(HEADLINES)]


def hype_score(post: str) -> int:
    """Tongue-in-cheek 'thought-leadership level' from 0 to 100."""
    text = post.lower()
    buzz = sum(text.count(word) for word in BUZZWORDS)
    hashtags = len(re.findall(r"#\w+", post))
    emojis = sum(unicodedata.category(char) == "So" for char in post)
    exclamations = post.count("!")
    bullets = len(re.findall(r"(?m)^• ", post))
    score = 15 + 7 * buzz + 5 * hashtags + 5 * emojis + 4 * exclamations + 4 * bullets
    return max(0, min(100, score))


def hype_label(score: int) -> str:
    return next(label for threshold, label in HYPE_LEVELS if score < threshold)


def fake_reactions(post: str) -> dict[str, int]:
    """Plausible engagement numbers, bigger for hyped posts."""
    boost = 1 + hype_score(post) / 25
    return {
        "likes": int((40 + _stable_int(post, "likes") % 900) * boost),
        "comments": int((2 + _stable_int(post, "comments") % 60) * boost),
        "reposts": int((_stable_int(post, "reposts") % 25) * boost),
    }


def card_props(fact: str, post: str) -> dict:
    """Props of the PostCard custom element (public/elements/PostCard.jsx)."""
    score = hype_score(post)
    return {
        "fact": fact,
        "post": post,
        "author": "You",
        "headline": pick_headline(fact),
        "hype": score,
        "hypeLabel": hype_label(score),
        **fake_reactions(post),
    }


def _words(text: str) -> set[str]:
    """Content words of a fact (4+ letters)."""
    return set(re.findall(r"[a-z]{4,}", text.lower())) - {"this", "that", "with", "today", "from", "have"}


def closest_sample(fact: str, samples: list[dict]) -> dict:
    """Mock mode: the sample whose fact shares the most words with `fact` (stable choice on ties).

    Exact words count double; 5-letter stems also match ('train' / 'trains').
    """
    words = _words(fact)
    stems = {word[:5] for word in words}

    def score(sample: dict) -> tuple[int, int]:
        other = _words(sample["fact"])
        shared = 2 * len(words & other) + len(stems & {word[:5] for word in other})
        return shared, _stable_int(fact + sample["fact"], "mock")

    return max(samples, key=score)


def split_hashtags(post: str) -> tuple[str, str]:
    """LinkedOut Loud page: (body, final hashtag line). Only a last block made only of hashtags is split."""
    blocks = post.rstrip().split("\n")
    last = blocks[-1].strip()
    if len(blocks) > 1 and last and all(word.startswith("#") for word in last.split()):
        return "\n".join(blocks[:-1]).rstrip(), last
    return post.strip(), ""
