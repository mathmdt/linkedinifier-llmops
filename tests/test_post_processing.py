"""Tests of the post-processing of the generated posts."""

import ast
import inspect
from pathlib import Path

import pytest

from src.post_processing import clean_hashtags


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


def _function_ast(source: str, name: str) -> str:
    node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == name)
    node.body = [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    return ast.unparse(node)


def test_evaluation_component_copy_is_in_sync():
    """KFP lightweight components cannot import src/, so the component keeps a copy."""
    component_source = Path("src/pipeline_components/evaluation_component.py").read_text()
    assert _function_ast(component_source, "clean_hashtags") == _function_ast(
        inspect.getsource(clean_hashtags), "clean_hashtags"
    )
