"""Tests of the data v2 generation helpers (no Gemini call)."""

import random

import pytest

from src.absurd_generation import (
    FACT_EXAMPLES,
    NEGATIVE_EXAMPLES,
    POSITIVE_EXAMPLES,
    build_fact_prompt,
    build_post_prompt,
    draw_style,
    fact_errors,
    keyword_overlap,
    normalize_fact,
    normalize_post,
    opening_key,
    post_errors,
)


@pytest.mark.parametrize("fact", FACT_EXAMPLES)
def test_brief_facts_are_valid(fact):
    assert fact_errors(fact) == []


@pytest.mark.parametrize(
    "fact, error",
    [
        ("Ate pasta.", "not first person"),
        ("I ate pasta #food.", "hashtag or emoji"),
        ("I " + "really " * 20 + "ate pasta.", "words"),
    ],
)
def test_invalid_facts(fact, error):
    assert any(error in e for e in fact_errors(fact))


def test_normalize_fact():
    assert normalize_fact('  "I lost a sock"  ') == "I lost a sock."


@pytest.mark.parametrize("fact, post", POSITIVE_EXAMPLES)
def test_brief_positive_examples_are_valid(fact, post):
    assert post_errors(fact, post) == []


@pytest.mark.parametrize("fact, post, why", NEGATIVE_EXAMPLES)
def test_brief_negative_examples_are_rejected(fact, post, why):
    assert post_errors(fact, post) != []


def test_post_announcing_the_joke_is_rejected():
    fact, post = POSITIVE_EXAMPLES[0]
    assert "announces the joke" in post_errors(fact, post + " (This is satire.)")


def test_unrelated_post_is_rejected():
    fact, _ = POSITIVE_EXAMPLES[0]  # pasta
    _, unrelated = POSITIVE_EXAMPLES[9]  # pigeon
    assert "fact not recognizable" in post_errors(fact, unrelated)


def test_keyword_overlap():
    assert keyword_overlap("I spilled my coffee.", "Spilled coffee is a strategic pivot.") == 1.0
    assert keyword_overlap("I spilled my coffee.", "Leadership is a journey.") == 0.0


def test_normalize_post_strips_label():
    assert normalize_post("LINKEDIN OUTPUT: 🚀 Post.") == "🚀 Post."


def test_draw_style_is_reproducible_and_complete():
    style = draw_style(random.Random(42))
    assert style == draw_style(random.Random(42))
    assert set(style) == {"mechanism", "structure", "length", "emojis", "opening", "ending"}


def test_post_prompt_contains_fact_style_and_examples():
    style = draw_style(random.Random(1))
    prompt = build_post_prompt("I lost a sock.", style, POSITIVE_EXAMPLES[:2])
    assert prompt.rstrip().endswith("INPUT: I lost a sock.\nLINKEDIN OUTPUT:")
    assert style["structure"][0] in prompt and style["mechanism"][0] in prompt
    assert POSITIVE_EXAMPLES[0][0] in prompt and NEGATIVE_EXAMPLES[0][1] in prompt


def test_fact_prompt_lists_facts_to_avoid():
    prompt = build_fact_prompt("weather", 5, ["I saw rain."])
    assert "5 different everyday facts about: weather" in prompt and "I saw rain." in prompt


def test_opening_key():
    assert opening_key("🚇 8:42 AM. The doors closed.") == "8 42 am"
