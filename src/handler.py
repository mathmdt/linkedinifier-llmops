"""Session 4 - Custom EndpointHandler for the Hugging Face PyTorch inference container.

Adapted from the course handler. This file is uploaded as `handler.py` next to the model
weights in GCS. The pre-built container detects it and calls:
    handler = EndpointHandler(model_dir)
    handler({"instances": [...], "parameters": {...}})

It must stay self-contained (no import from `src.`).

Request format:
    {
      "instances": [{"message": "I missed my train this morning."}],
      "parameters": {"max_new_tokens": 400, "temperature": 0.7}
    }
An instance may also be {"prompt": "<|user|>\\n...<|end|>\\n<|assistant|>\\n"} (already templated)
or a plain string.

Response format:
    {"predictions": [{"response": "<cleaned post>", "raw_output": "<full decoded output>"}]}
"""

import logging
import os
import re
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger("huggingface_inference_toolkit")

MODEL_DIR = os.getenv("HF_MODEL_DIR", "models/linkedinifier")
# No repetition_penalty: it also penalizes the prompt tokens (<|end|>, newlines),
# so the model never stops (see docs/03_fine_tuning_evaluation.md)
ALLOWED_PARAMETERS = {"max_new_tokens", "temperature", "top_k", "top_p", "do_sample"}
# Same decoding as the evaluated inference step
DEFAULT_PARAMETERS = {"max_new_tokens": 400, "do_sample": True, "temperature": 0.7, "top_p": 0.9}
ASSISTANT_PATTERN = re.compile(
    r"<\|assistant\|>\s*(.*?)\s*(?:<\|end\|>|<\|endoftext\|>|$)", re.DOTALL
)


# Copy of src/post_processing.clean_hashtags (this file must stay self-contained);
# tests/test_post_processing.py checks that both stay identical.
def clean_hashtags(text: str, max_trailing: int = 5) -> str:
    hashtag_re = re.compile(r"#\w+")
    trailing_block = re.search(r"(?:\s*#\w+)+\s*$", text)
    body, tail = (text[: trailing_block.start()], trailing_block.group()) if trailing_block else (text, "")
    seen = {tag.lower() for tag in hashtag_re.findall(body)}
    kept = []
    for tag in hashtag_re.findall(tail):
        if tag.lower() not in seen and len(kept) < max_trailing:
            seen.add(tag.lower())
            kept.append(tag)
    return " ".join(part for part in [body.strip(), " ".join(kept)] if part)


def get_device() -> str:
    """Pick the best available device: CUDA (Vertex T4), Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class EndpointHandler:
    """Handler for processing inference requests using a Hugging Face model."""

    def __init__(self, model_dir: str = MODEL_DIR) -> None:
        """Load tokenizer and model from the specified directory."""
        self.device = get_device()
        logger.info("Loading model from %s on %s", model_dir, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map=self.device,
        )
        self.model.eval()
        # Phi-3 ends its turn with <|end|>, not with the tokenizer eos (<|endoftext|>)
        self.stop_ids = [self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|end|>")]

    def _to_prompt(self, instance: Any) -> str:
        """Accept a pre-templated prompt, a raw message, or a plain string."""
        if isinstance(instance, str):
            message = instance
        elif "prompt" in instance:
            return instance["prompt"]
        else:
            message = instance["message"]
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True
        )

    def __call__(self, data: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
        """Vertex AI format in -> Vertex AI format out."""
        instances = data.get("instances", data.get("inputs", []))
        if isinstance(instances, (str, dict)):
            instances = [instances]
        user_parameters = data.get("parameters") or {}
        parameters = {
            **DEFAULT_PARAMETERS,
            **{k: v for k, v in user_parameters.items() if k in ALLOWED_PARAMETERS},
        }

        predictions = []
        for instance in instances:
            prompt = self._to_prompt(instance)
            inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt", return_token_type_ids=False).to(
                self.model.device
            )
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    eos_token_id=self.stop_ids,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    **parameters,
                )
            raw_output = self.tokenizer.decode(output[0], skip_special_tokens=False)
            matches = ASSISTANT_PATTERN.findall(raw_output)
            response = matches[-1].strip() if matches else raw_output.strip()
            predictions.append({"response": clean_hashtags(response), "raw_output": raw_output})

        return {"predictions": predictions}
