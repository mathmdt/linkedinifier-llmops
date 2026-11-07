"""Pure functions to clean the LinkedIn influencers posts (session 1)."""

import re
import unicodedata

import pandas as pd

SEE_MORE_RE = re.compile(r"\s*…\s*see more\s*$", flags=re.IGNORECASE)
SEE_TRANSLATION_RE = re.compile(r"see translation\s*$", flags=re.IGNORECASE)
URL_RE = re.compile(r"(https?://\S+|\blnkd\.in/\S+|\bwww\.\S+)", flags=re.IGNORECASE)
INVISIBLE_RE = re.compile(r"[​-‏‪-‮⁠-⁤﻿]")
WHITESPACE_RE = re.compile(r"\s+")
HASHTAG_END_RE = re.compile(r"#\w+$")

# Characters that end a complete sentence.
CLEAN_END_PUNCTUATION = set(".!?…)\"”’'»")
# Trailing modifiers that can follow an emoji (variation selector, ZWJ, skin tones).
EMOJI_MODIFIERS_RE = re.compile(r"[️‍\U0001f3fb-\U0001f3ff]+$")


def is_translated(text: str) -> bool:
    """LinkedIn adds 'See translation' under non-English posts."""
    return bool(SEE_TRANSLATION_RE.search(text.strip()))


def has_broken_chars(text: str) -> bool:
    """Emojis lost at scraping time are replaced by U+FFFD ('��')."""
    return "�" in text


def clean_text(text: str) -> str:
    """Remove the scraping artefacts: '…see more', URLs, invisible chars, extra whitespace."""
    text = INVISIBLE_RE.sub("", text)
    text = SEE_MORE_RE.sub("", text)
    text = URL_RE.sub("", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def is_emoji(char: str) -> bool:
    return unicodedata.category(char) == "So"


def ends_cleanly(text: str) -> bool:
    """True if the post ends with sentence punctuation, a hashtag or an emoji."""
    text = EMOJI_MODIFIERS_RE.sub("", text.rstrip())
    if not text:
        return False
    return text[-1] in CLEAN_END_PUNCTUATION or is_emoji(text[-1]) or bool(HASHTAG_END_RE.search(text))


def dedup_key(text: str) -> str:
    """Normalised text used to detect duplicates (case and whitespace insensitive)."""
    return WHITESPACE_RE.sub(" ", text).strip().lower()


def select_top_posts(df: pd.DataFrame, n_posts: int, max_per_author: int) -> pd.DataFrame:
    """Keep the n most engaging posts (reactions + comments), at most max_per_author per author."""
    ranked = df.assign(engagement=df["reactions"] + df["comments"]).sort_values(
        "engagement", ascending=False, kind="stable"
    )
    capped = ranked[ranked.groupby("author").cumcount() < max_per_author]
    return capped.head(n_posts).drop(columns="engagement").reset_index(drop=True)
