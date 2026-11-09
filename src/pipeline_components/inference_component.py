"""Session 3 - Inference component: predictions of the fine-tuned model on the test set.

Output CSV format (expected by the evaluation step):
    user_input,reference,extracted_response
"""

from kfp.dsl import Dataset, Input, Model, Output, component


@component(
    # Same era as the pinned libraries: bitsandbytes 0.45 has no CUDA 12.9 binary (torch 2.8 image)
    base_image="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel",
    packages_to_install=[
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "pandas>=2.2.0,<3",
    ],
)
def inference_component(
    model: Input[Model],
    test_dataset: Input[Dataset],
    predictions: Output[Dataset],
    max_new_tokens: int = 350,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty_generated: float = 1.1,
    max_samples: int = -1,
    seed: int = 42,
) -> None:
    """Compute predictions on the test set with the fine-tuned model.

    Args:
        model: fine-tuned (merged) model directory.
        test_dataset: CSV with a JSON `messages` column.
        predictions: output CSV (user_input, reference, extracted_response).
        max_new_tokens: generation length (real posts: ~170 tokens on average, 355 at p99).
        temperature: sampling temperature (light sampling reads more naturally than greedy decoding).
        top_p: nucleus sampling threshold.
        repetition_penalty_generated: anti-loop penalty on the generated tokens only.
        max_samples: limit the number of test rows (-1 = all), handy for quick runs.
        seed: makes the sampling reproducible.

    No classic repetition_penalty: it also penalizes the prompt tokens, including `<|end|>`, so the
    model never stopped. GeneratedOnlyRepetitionPenalty (copy of src/generation.py) only
    penalizes the generated tokens.
    """
    import json
    import logging
    import re

    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("inference")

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

    assistant_pattern = re.compile(
        r"<\|assistant\|>\s*(.*?)\s*(?:<\|end\|>|<\|endoftext\|>|$)", re.DOTALL
    )

    def build_prompt(tokenizer, fact: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": fact}], tokenize=False, add_generation_prompt=True
        )

    def generate_response(model, tokenizer, prompt: str, penalty: float, **kwargs) -> str:
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt", return_token_type_ids=False).to(model.device)
        # Phi-3 ends its turn with <|end|>, not with the tokenizer eos (<|endoftext|>)
        end_id = tokenizer.convert_tokens_to_ids("<|end|>")
        stop_ids = [tokenizer.eos_token_id, end_id]
        exempt_ids = [tokenizer.eos_token_id, end_id, tokenizer.encode("\n", add_special_tokens=False)[-1]]
        processors = LogitsProcessorList(
            [GeneratedOnlyRepetitionPenalty(penalty, inputs["input_ids"].shape[1], exempt_ids)]
        )
        with torch.no_grad():
            output = model.generate(
                **inputs,
                eos_token_id=stop_ids,
                logits_processor=processors,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                **kwargs,
            )
        return tokenizer.batch_decode(output, skip_special_tokens=False)[0]

    def extract_response(model_output: str) -> str:
        matches = assistant_pattern.findall(model_output)
        return matches[-1].strip() if matches else model_output.strip()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Loading model from %s on %s", model.path, device)
    tokenizer = AutoTokenizer.from_pretrained(model.path)
    llm = AutoModelForCausalLM.from_pretrained(
        model.path,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    llm.eval()
    torch.manual_seed(seed)

    df = pd.read_csv(test_dataset.path)
    if max_samples > 0:
        df = df.head(max_samples)
    logger.info("Running inference on %d test rows", len(df))

    rows = []
    for i, raw in enumerate(df["messages"]):
        messages = json.loads(raw)
        user_input = next(m["content"] for m in messages if m["role"] == "user")
        reference = next(m["content"] for m in messages if m["role"] == "assistant")
        prompt = build_prompt(tokenizer, user_input)
        output = generate_response(
            llm,
            tokenizer,
            prompt,
            penalty=repetition_penalty_generated,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        response = extract_response(output)
        rows.append({"user_input": user_input, "reference": reference, "extracted_response": response})
        if i < 5 or i % 20 == 0:
            logger.info("[%d] %s -> %s", i, user_input, response[:300])

    pd.DataFrame(rows).to_csv(predictions.path, index=False)
    predictions.metadata["num_rows"] = len(rows)
    logger.info("Predictions written to %s", predictions.path)
