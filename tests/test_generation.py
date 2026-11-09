"""Tests of the decoding-time anti-loop, with fake logits (no model)."""

import ast
import inspect
from pathlib import Path

import pytest
import torch

import src.generation as generation
from src.generation import GeneratedOnlyRepetitionPenalty

END_ID, EOS_ID, NEWLINE_ID = 7, 8, 9


def make_processor(prompt_length: int = 3, penalty: float = 2.0) -> GeneratedOnlyRepetitionPenalty:
    return GeneratedOnlyRepetitionPenalty(penalty, prompt_length, [END_ID, EOS_ID, NEWLINE_ID])


def test_prompt_token_is_not_penalized():
    scores = torch.full((1, 10), 4.0)
    input_ids = torch.tensor([[1, 2, 3]])  # prompt only, nothing generated yet
    assert torch.equal(make_processor()(input_ids, scores), scores)

    input_ids = torch.tensor([[1, 2, 3, 5]])  # token 1 is in the prompt, token 5 was generated
    out = make_processor()(input_ids, scores)
    assert out[0, 1] == 4.0


def test_generated_token_is_penalized():
    scores = torch.tensor([[4.0, -4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]])
    input_ids = torch.tensor([[2, 3, 4, 0, 1]])  # prompt = 3 tokens, generated = 0 and 1
    out = make_processor()(input_ids, scores)
    assert out[0, 0] == 2.0  # positive logit divided
    assert out[0, 1] == -8.0  # negative logit multiplied
    assert out[0, 5] == 4.0  # never seen: untouched


def test_end_token_is_never_penalized():
    scores = torch.full((1, 10), 4.0)
    input_ids = torch.tensor([[1, 2, END_ID, END_ID, EOS_ID, NEWLINE_ID, 5]])  # <|end|> also in prompt
    out = make_processor()(input_ids, scores)
    assert out[0, END_ID] == 4.0
    assert out[0, EOS_ID] == 4.0
    assert out[0, NEWLINE_ID] == 4.0
    assert out[0, 5] == 2.0


def test_penalty_one_is_a_no_op():
    scores = torch.randn(2, 10)
    input_ids = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 5]])
    assert torch.equal(make_processor(penalty=1.0)(input_ids, scores), scores)


def test_invalid_penalty():
    with pytest.raises(ValueError):
        GeneratedOnlyRepetitionPenalty(0, 3, [])


def _class_ast(source: str, name: str) -> str:
    node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ClassDef) and n.name == name)
    for sub in ast.walk(node):
        if isinstance(sub, (ast.ClassDef, ast.FunctionDef)):
            sub.body = [s for s in sub.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    return ast.unparse(node)


@pytest.mark.parametrize("path", ["src/handler.py", "src/pipeline_components/inference_component.py"])
def test_copies_are_in_sync(path):
    """Self-contained files keep a copy of the processor: it must stay identical."""
    reference = _class_ast(inspect.getsource(generation), "GeneratedOnlyRepetitionPenalty")
    assert _class_ast(Path(path).read_text(), "GeneratedOnlyRepetitionPenalty") == reference
