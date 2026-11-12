"""Session 5 - LLM as a judge: grid, prompt and validation of the judge's answer (no network)."""

import json

import pytest

from src.llm_judge import CRITERIA, JUDGE_SYSTEM, fact_of, judge_prompt, parse_verdict

GOOD = {"pertinence": 5, "humour": 4, "serieux_total": 5, "coherence": 4, "style_linkedin": 5, "exclude": False,
        "comment": "Escalates from the pinecone."}


def test_grid_matches_the_human_annotation_columns():
    assert list(CRITERIA) == ["pertinence", "humour", "serieux_total", "coherence", "style_linkedin"]
    assert all(name in JUDGE_SYSTEM for name in CRITERIA) and "JSON" in JUDGE_SYSTEM


def test_prompt_contains_fact_and_post():
    prompt = judge_prompt("I missed my train.", "🚆 Delays are data.")
    assert "FACT: I missed my train." in prompt and "🚆 Delays are data." in prompt


def test_parse_verdict_computes_the_overall_mean():
    verdict = parse_verdict(json.dumps(GOOD))
    assert verdict["overall"] == 4.6 and verdict["exclude"] is False and verdict["comment"]


def test_parse_verdict_accepts_a_fenced_answer():
    assert parse_verdict("```json\n" + json.dumps(GOOD) + "\n```")["humour"] == 4


@pytest.mark.parametrize("bad", [{"humour": 6}, {"humour": 0}, {"humour": 3.5}, {"humour": "4"}, {"humour": True},
                                 {"exclude": "no"}])
def test_parse_verdict_rejects_invalid_scores(bad):
    with pytest.raises(ValueError):
        parse_verdict(json.dumps({**GOOD, **bad}))


def test_parse_verdict_rejects_a_missing_criterion():
    with pytest.raises(ValueError):
        parse_verdict(json.dumps({k: v for k, v in GOOD.items() if k != "coherence"}))


def test_fact_of_reads_the_observation_input():
    assert fact_of('{"fact": "I ate pasta."}') == "I ate pasta."
    assert fact_of({"fact": "I ate pasta."}) == "I ate pasta."
    assert fact_of("plain text") == "plain text" and fact_of(None) == ""
