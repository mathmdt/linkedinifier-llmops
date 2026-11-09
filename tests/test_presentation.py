"""Tests of the cosmetic presentation of a post in the app."""

import json
from pathlib import Path

from app.presentation import (
    HEADLINES,
    card_props,
    closest_sample,
    fake_reactions,
    hype_label,
    hype_score,
    pick_headline,
)


def test_headline_is_stable_per_fact():
    assert pick_headline("I missed my train.") == pick_headline("I missed my train.")
    assert pick_headline("I missed my train.") in HEADLINES


def test_hype_score_bounds_and_order():
    calm = "I went to the shop."
    hyped = "Humbled and grateful! 🚀 Lessons from my journey. Growth mindset! #leadership #growth #success"
    assert 0 <= hype_score(calm) < hype_score(hyped) <= 100
    assert hype_score("learn " * 100) == 100


def test_hype_label():
    assert hype_label(10) == "Mildly inspired"
    assert hype_label(100) == "Visionary 🚀"


def test_reactions_are_deterministic_and_positive():
    post = "Missing my train taught me patience. #mindset"
    assert fake_reactions(post) == fake_reactions(post)
    assert all(value >= 0 for value in fake_reactions(post).values())


def test_card_props_keys():
    props = card_props("I missed my train.", "A post. #mindset")
    assert {"fact", "post", "author", "headline", "hype", "hypeLabel", "likes", "comments", "reposts"} <= set(props)


def test_sample_posts_for_mock_mode():
    samples = json.loads(Path("app/sample_posts.json").read_text())
    assert len(samples) >= 5
    assert all(sample["fact"] and sample["post"] for sample in samples)


def test_closest_sample_exact_and_partial_match():
    samples = json.loads(Path("app/sample_posts.json").read_text())
    for sample in samples[:10]:
        assert closest_sample(sample["fact"], samples) is sample
    toothpaste = closest_sample("toothpaste is finished", samples)
    assert "toothpaste" in toothpaste["fact"].lower()
    assert closest_sample("xyz", samples) is closest_sample("xyz", samples)  # stable when nothing matches


def test_mock_starters_are_test_facts():
    from app.main import MOCK_STARTERS

    facts = {sample["fact"] for sample in json.loads(Path("app/sample_posts.json").read_text())}
    assert all(message in facts for _, message in MOCK_STARTERS)
