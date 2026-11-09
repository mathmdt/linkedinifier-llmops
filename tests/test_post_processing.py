"""Tests of the post-processing of the generated posts."""

import ast
import inspect
from pathlib import Path

import pytest

import src.post_processing as post_processing
from src.post_processing import (
    clean_hashtags,
    format_linkedin,
    postprocess_post,
    trim_incomplete_sentence,
    truncate_repetitions,
)

# Real output of the deployed model (loop + cut by the token limit)
COFFEE_LOOP = (
    "I'm not an expert on coffee, but I've learned a lot from others who are. "
    "I've been able to learn about how to make the perfect cup of coffee, how to roast it, and how to make a latte. "
    "I've learned that there are so many ways to enjoy coffee, and that there is no wrong way to enjoy it. "
    "I've learned that coffee can help you relax, focus, and be more productive. "
    "I've learned that coffee can be a way to connect with others, and that it can be a way to express yourself. "
    "I've learned that coffee can be a way to start your day, and that it can be a way to end your day. "
    "I've learned that coffee can be a way to be"
)

# Real output of the v2 model: line breaks and keycap emoji list written by the model
KEYCAP_POST = (
    "I bought a stainless steel butter knife at the cookware shop. 🥪\n\n"
    "I wasn’t just purchasing kitchen utensils; I was signing up for an entire operational "
    "restructuring of my breakfast workflows:\n\n"
    "1️⃣ Efficiency increased by 42%.\n"
    "2️⃣ Cross-functional synergy established with dairy spreadables in real time.\n"
    "3️⃣ Total asset turnover ratio spiked from -0% to +76%.\n\n"
    "True visionaries don't wait until lunchtime.\n\n"
    "#StrategicAssetManagement #ProcessOptimization"
)



@pytest.mark.parametrize(
    "text, expected",
    [
        ("No hashtag here.", "No hashtag here."),
        ("Great day. #mindset #growth", "Great day. #mindset #growth"),
        ("Be human. " + "#radical " * 40, "Be human. #radical"),
        ("Post. #a #b #c #d #e #f #g", "Post. #a #b #c #d #e"),
        ("Post. #Career #career #CAREER #jobs", "Post. #Career #jobs"),
        ("I love #python and code. #python #dev", "I love #python and code. #dev"),
        ("Stay tuned!...#entrepreneurship #business", "Stay tuned!... #entrepreneurship #business"),
        ("#Inspirational #LinkedIn", "#Inspirational #LinkedIn"),
        ("Hashtag then emoji #justQ 🖤🖤", "Hashtag then emoji #justQ 🖤🖤"),
        ("", ""),
    ],
)
def test_clean_hashtags(text, expected):
    assert clean_hashtags(text) == expected


def test_clean_hashtags_max_trailing():
    assert clean_hashtags("Post. #a #b #c", max_trailing=1) == "Post. #a"


# --- truncate_repetitions -------------------------------------------------------------------


def test_truncate_repetitions_real_loop():
    result = truncate_repetitions(COFFEE_LOOP)
    assert result.endswith("and that it can be a way to express yourself.")
    assert "start your day" not in result


def test_truncate_repetitions_varied_fourth_word():
    text = "I had to call. I had to ask. I had to admit it. I had to be vulnerable. I had to grow."
    assert truncate_repetitions(text) == "I had to call. I had to ask. I had to admit it."


def test_truncate_repetitions_exact_repeat():
    text = "They help me. I am so grateful. They are great. I am so grateful."
    assert truncate_repetitions(text) == "They help me. I am so grateful. They are great."


def test_truncate_repetitions_keeps_normal_text():
    text = "I missed my train. It taught me patience. Here is why."
    assert truncate_repetitions(text) == text


# --- trim_incomplete_sentence ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Be patient. Trust the process and", "Be patient."),
        ("Be patient. Trust the process.", "Be patient. Trust the process."),
        ("Be patient. #mindset", "Be patient. #mindset"),
        ("Be patient 🙏", "Be patient 🙏"),
        ("Be patient ❤️", "Be patient ❤️"),
        ("Just one unfinished sentence", "Just one unfinished sentence"),
        ("Be patient. #growth #", "Be patient. #growth"),
        ("", ""),
    ],
)
def test_trim_incomplete_sentence(text, expected):
    assert trim_incomplete_sentence(text) == expected


# --- format_linkedin --------------------------------------------------------------------------


def test_format_linkedin_hook_paragraphs_hashtags():
    text = "Missing my train changed my day. I waited. I read a book. It was great. #mindset #growth"
    assert format_linkedin(text) == (
        "Missing my train changed my day.\n\nI waited. I read a book.\n\nIt was great.\n\n#mindset #growth"
    )


def test_format_linkedin_ordinal_list():
    text = "Three lessons. First, listen more. Second, talk less. Third, be kind. Thanks!"
    assert format_linkedin(text) == (
        "Three lessons.\n\n• Listen more.\n\n• Talk less.\n\n• Be kind.\n\nThanks!"
    )


def test_format_linkedin_numbered_list_keeps_continuations():
    text = "My tips. 1. Wake up early. It helps. 2. Read daily. Good luck."
    assert format_linkedin(text) == "My tips.\n\n• Wake up early. It helps.\n\n• Read daily.\n\nGood luck."


def test_format_linkedin_single_item_is_not_a_bullet():
    text = "My tip. First, wake up early. That is all."
    assert "•" not in format_linkedin(text)
    assert "First, wake up early." in format_linkedin(text)


def test_format_linkedin_long_sentences_get_their_own_paragraph():
    long_sentence = "This is a long sentence " + "with many words " * 12 + "in it."
    result = format_linkedin(f"Hook. {long_sentence} {long_sentence}")
    assert result.split("\n\n") == ["Hook.", long_sentence, long_sentence]


def test_format_linkedin_keeps_emojis_and_adds_none():
    text = "🚀 Big news today. We launched. So proud 🙏 #launch"
    result = format_linkedin(text)
    assert sorted(c for c in result if ord(c) > 0x2000) == sorted(c for c in text if ord(c) > 0x2000)


@pytest.mark.parametrize(
    "text",
    [
        COFFEE_LOOP,
        "Three lessons. First, listen more. Second, talk less. Third, be kind. Thanks! #growth",
        "Hook.\n\nAlready formatted paragraph.\n\n• One.\n\n• Two.\n\n#done",
        "#only #hashtags",
        KEYCAP_POST,
        "Framework:\n1️⃣ A thermal lining\n2️⃣ Precision calibration\nThat is leadership.",
        "",
    ],
)
def test_format_linkedin_is_idempotent(text):
    once = format_linkedin(text)
    assert format_linkedin(once) == once


def test_format_linkedin_keeps_model_line_breaks():
    text = "Hook.\nShort one.\nShort two. Same line."
    assert format_linkedin(text) == "Hook.\n\nShort one.\n\nShort two. Same line."


def test_format_linkedin_keycap_list():
    assert format_linkedin(KEYCAP_POST) == (
        "I bought a stainless steel butter knife at the cookware shop. 🥪\n\n"
        "I wasn’t just purchasing kitchen utensils; I was signing up for an entire operational "
        "restructuring of my breakfast workflows:\n\n"
        "1️⃣ Efficiency increased by 42%.\n\n"
        "2️⃣ Cross-functional synergy established with dairy spreadables in real time.\n\n"
        "3️⃣ Total asset turnover ratio spiked from -0% to +76%.\n\n"
        "True visionaries don't wait until lunchtime.\n\n"
        "#StrategicAssetManagement #ProcessOptimization"
    )


def test_format_linkedin_keycap_items_without_punctuation():
    text = "Framework:\n1️⃣ A thermal lining\n2️⃣ Precision calibration\nThat is leadership."
    assert format_linkedin(text) == (
        "Framework:\n\n1️⃣ A thermal lining\n\n2️⃣ Precision calibration\n\nThat is leadership."
    )


def test_truncate_repetitions_keeps_line_breaks():
    text = "Hook.\n\nI had to call. I had to ask.\nI had to admit it.\nI had to grow. Never shown."
    assert truncate_repetitions(text) == "Hook.\n\nI had to call. I had to ask.\nI had to admit it."


def test_trim_incomplete_sentence_keeps_line_breaks():
    assert trim_incomplete_sentence("Hook.\n\nBody one.\nAnd then I") == "Hook.\n\nBody one."


def test_postprocess_post_keycap_list():
    assert postprocess_post(KEYCAP_POST) == format_linkedin(KEYCAP_POST)


# --- postprocess_post -------------------------------------------------------------------------


def test_postprocess_post_real_loop():
    assert postprocess_post(COFFEE_LOOP) == (
        "I'm not an expert on coffee, but I've learned a lot from others who are.\n\n"
        "I've been able to learn about how to make the perfect cup of coffee, how to roast it, "
        "and how to make a latte.\n\n"
        "I've learned that there are so many ways to enjoy coffee, and that there is no wrong way to enjoy it. "
        "I've learned that coffee can help you relax, focus, and be more productive.\n\n"
        "I've learned that coffee can be a way to connect with others, and that it can be a way to express yourself."
    )


def test_postprocess_post_without_final_punctuation():
    assert postprocess_post("I missed my train. It taught me patience. And then I realized that") == (
        "I missed my train.\n\nIt taught me patience."
    )


def test_postprocess_post_hashtags_only():
    assert postprocess_post("#tech #startup #tech #growth #a #b #c #d #") == "#tech #startup #growth #a #b"


def test_postprocess_post_list():
    text = "Lessons from my train. First, leave early. Second, read. Third, smile. #mindset #mindset"
    assert postprocess_post(text) == (
        "Lessons from my train.\n\n• Leave early.\n\n• Read.\n\n• Smile.\n\n#mindset"
    )


def test_postprocess_post_empty():
    assert postprocess_post("") == ""


# --- copies in self-contained files ------------------------------------------------------------

SHARED_FUNCTIONS = [
    "_split_sentences",
    "_is_emoji",
    "clean_hashtags",
    "truncate_repetitions",
    "trim_incomplete_sentence",
    "format_linkedin",
    "postprocess_post",
]


def _function_ast(source: str, name: str) -> str:
    node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == name)
    node.body = [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    return ast.unparse(node)


@pytest.mark.parametrize(
    "path",
    [
        "src/pipeline_components/evaluation_component.py",  # KFP components cannot import src/
        "src/handler.py",  # uploaded alone next to the model weights
    ],
)
@pytest.mark.parametrize("name", SHARED_FUNCTIONS)
def test_copies_are_in_sync(path, name):
    """Self-contained files keep a copy of the post-processing: it must stay identical."""
    reference = _function_ast(inspect.getsource(post_processing), name)
    assert _function_ast(Path(path).read_text(), name) == reference
