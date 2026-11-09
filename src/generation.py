"""Decoding helpers shared by the inference step and the serving handler.

src/handler.py and src/pipeline_components/inference_component.py must stay self-contained,
so they keep a copy of `GeneratedOnlyRepetitionPenalty`: tests/test_generation.py checks the
copies stay identical.
"""

import torch
from transformers import LogitsProcessor


class GeneratedOnlyRepetitionPenalty(LogitsProcessor):
    """Repetition penalty applied only to the tokens generated after the prompt.

    The classic `repetition_penalty` of transformers also penalizes the prompt tokens, including
    `<|end|>`: the model then never stops. Here the prompt is ignored, and the exempt tokens
    (`<|end|>`, `<|endoftext|>`, newline) are never penalized.
    """

    def __init__(self, penalty: float, prompt_length: int, exempt_token_ids: list[int]) -> None:
        if penalty <= 0:
            raise ValueError(f"penalty must be > 0, got {penalty}")
        self.penalty = penalty
        self.prompt_length = prompt_length
        self.exempt_token_ids = sorted({i for i in exempt_token_ids if i is not None and i >= 0})

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generated = input_ids[:, self.prompt_length :]
        if generated.shape[1] == 0 or self.penalty == 1.0:
            return scores
        seen_scores = torch.gather(scores, 1, generated)
        seen_scores = torch.where(seen_scores < 0, seen_scores * self.penalty, seen_scores / self.penalty)
        penalized = scores.scatter(1, generated, seen_scores)
        if self.exempt_token_ids:
            exempt = torch.tensor(self.exempt_token_ids, device=scores.device)
            penalized[:, exempt] = scores[:, exempt]
        return penalized
