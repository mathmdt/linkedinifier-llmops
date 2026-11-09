"""Tests of the serving handler with a fake tokenizer and a fake model (no download, no GPU)."""

import pytest
import torch

from src import handler as handler_module
from src.handler import EndpointHandler, GeneratedOnlyRepetitionPenalty

LOOPING_OUTPUT = (
    "Missing my train taught me patience. I learned to slow down. I learned to breathe. "
    "I learned to wait. I learned to listen. I learned to be"
)


class FakeTokenizer:
    eos_token_id, pad_token_id = 32000, None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return f"<|user|>\n{messages[0]['content']}<|end|>\n<|assistant|>\n"

    def __call__(self, prompt, **kwargs):
        return {"input_ids": torch.ones((1, len(prompt.split())), dtype=torch.long)}

    def decode(self, ids, skip_special_tokens):
        return f"<|user|>\nfact<|end|>\n<|assistant|>\n{LOOPING_OUTPUT}<|end|>"


class BatchEncodingLike(dict):
    def to(self, device):
        return self


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return torch.ones((1, 5), dtype=torch.long)


@pytest.fixture
def handler(monkeypatch):
    h = EndpointHandler.__new__(EndpointHandler)  # skip loading weights
    h.tokenizer, h.model = FakeTokenizer(), FakeModel()
    h.stop_ids, h.exempt_ids = [32000, 32007], [32000, 32007, 13]
    original_call = FakeTokenizer.__call__
    monkeypatch.setattr(FakeTokenizer, "__call__", lambda self, p, **kw: BatchEncodingLike(original_call(self, p)))
    return h


def test_response_is_post_processed_and_raw_output_kept(handler):
    prediction = handler({"instances": [{"message": "I missed my train."}]})["predictions"][0]
    assert prediction["response"] == handler_module.postprocess_post(LOOPING_OUTPUT)
    assert "I learned to listen" not in prediction["response"]  # loop cut
    assert LOOPING_OUTPUT in prediction["raw_output"]


def test_max_new_tokens_is_capped_and_classic_penalty_ignored(handler):
    handler({"instances": ["I missed my train."], "parameters": {"max_new_tokens": 5000, "repetition_penalty": 2.0}})
    call = handler.model.calls[-1]
    assert call["max_new_tokens"] == handler_module.MAX_NEW_TOKENS == 350
    assert "repetition_penalty" not in call
    processor = call["logits_processor"][0]
    assert isinstance(processor, GeneratedOnlyRepetitionPenalty)
    assert processor.penalty == 1.1
    assert processor.exempt_token_ids == [13, 32000, 32007]


def test_custom_penalty_is_forwarded(handler):
    handler({"instances": ["I missed my train."], "parameters": {"repetition_penalty_generated": 1.3}})
    assert handler.model.calls[-1]["logits_processor"][0].penalty == 1.3


@pytest.mark.parametrize("instance", [{"message": "word " * 31}, "x" * 201])
def test_too_long_input_is_not_generated(handler, instance):
    prediction = handler({"instances": [instance]})["predictions"][0]
    assert prediction == {"response": "", "error": "input_too_long"}
    assert handler.model.calls == []
