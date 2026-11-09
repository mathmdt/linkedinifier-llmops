import pytest

from input_generation import FEW_SHOT_EXAMPLES, build_prompt, fact_errors, normalize_fact


class TestNormalizeFact:
    def test_strips_quotes_and_whitespace(self):
        assert normalize_fact('  "I missed my train this morning."\n') == "I missed my train this morning."

    def test_strips_echoed_label(self):
        assert normalize_fact("FACT: I burnt my toast.") == "I burnt my toast."


class TestFactErrors:
    @pytest.mark.parametrize(
        "fact",
        [
            "I missed my train this morning.",
            "My coffee machine broke today.",
            "I'm out of milk again.",
            "A colleague asked me where the stapler was.",
            "We pushed a software update today.",
            "I went to the gym at 6 a.m. today instead of after work.",
            "I noticed on my calendar that today is St. Patrick's Day.",
        ],
    )
    def test_valid_facts(self, fact):
        assert fact_errors(fact) == []

    @pytest.mark.parametrize(
        ("fact", "error"),
        [
            ("", "empty"),
            ("I " + "really " * 20 + "liked my sandwich.", "too long"),
            ("I missed my train. Then I walked.", "more than one sentence"),
            ("The train was late this morning.", "not first person"),
            ("I learned a leadership lesson from my dog.", "LinkedIn vocabulary"),
            ("My growth plan failed.", "LinkedIn vocabulary"),
            ("I missed my train #monday", "hashtag"),
            ("I missed my train 🚆", "emoji"),
        ],
    )
    def test_invalid_facts(self, fact, error):
        assert error in fact_errors(fact)

    def test_few_shot_examples_are_valid(self):
        assert all(fact_errors(fact) == [] for _, fact in FEW_SHOT_EXAMPLES)


def test_build_prompt_ends_with_post():
    prompt = build_prompt("My post.")
    assert prompt.endswith("POST:\nMy post.\n\nFACT:\n")
    assert prompt.count("POST:") == len(FEW_SHOT_EXAMPLES) + 1
