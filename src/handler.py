"""Session 4 - Custom EndpointHandler for the Hugging Face PyTorch inference container.

Adapted from the course handler. This file is uploaded as `handler.py` next to the model
weights in GCS. The pre-built container detects it and calls:
    handler = EndpointHandler(model_dir)
    handler({"instances": [...], "parameters": {...}})

It must stay self-contained (no import from `src.`): the post-processing functions and the
logits processor are copies of src/post_processing.py and src/generation.py, and the limits are
copies of src/constants.py. tests/test_post_processing.py and tests/test_generation.py check
that the copies stay identical.

Request format:
    {
      "instances": [{"message": "I missed my train this morning."}],
      "parameters": {"max_new_tokens": 350, "temperature": 0.7}
    }
An instance may also be {"prompt": "<|user|>\\n...<|end|>\\n<|assistant|>\\n"} (already templated)
or a plain string.

Response format:
    {"predictions": [{"response": "<post-processed post>", "raw_output": "<full decoded output>"}]}
A fact that is too long is not generated: {"response": "", "error": "input_too_long"}.
"""

import logging
import os
import re
import unicodedata
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

logger = logging.getLogger("huggingface_inference_toolkit")

MODEL_DIR = os.getenv("HF_MODEL_DIR", "models/linkedinifier")

# Copies of src/constants.py
MAX_INPUT_WORDS = 30
MAX_INPUT_CHARS = 200
MAX_NEW_TOKENS = 350  # hard cap: a client cannot ask for more (cost control)
REPETITION_PENALTY_GENERATED = 1.1

# No classic repetition_penalty: it also penalizes the prompt tokens (<|end|>), so the model
# never stops. `repetition_penalty_generated` only penalizes the generated tokens.
ALLOWED_PARAMETERS = {"max_new_tokens", "temperature", "top_k", "top_p", "do_sample", "repetition_penalty_generated"}
# Same decoding as the evaluated inference step
DEFAULT_PARAMETERS = {
    "max_new_tokens": MAX_NEW_TOKENS,
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.9,
    "repetition_penalty_generated": REPETITION_PENALTY_GENERATED,
}
ASSISTANT_PATTERN = re.compile(
    r"<\|assistant\|>\s*(.*?)\s*(?:<\|end\|>|<\|endoftext\|>|$)", re.DOTALL
)


# ---- Copy of src/generation.py ----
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


# ---- Copy of src/post_processing.py ----
def _split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation and line breaks.

    '1.' markers stay with their item; a fragment without letters or digits ("shop. 🥪") stays with
    the sentence before it.
    """
    parts = []
    for line in re.split(r"\n+", text):
        parts.extend(p for p in re.split(r"(?<=[.!?…])\s+", line.strip()) if p)
    sentences = []
    for part in parts:
        if sentences and (re.fullmatch(r"\d+[.)]", sentences[-1]) or not re.search(r"\w", part)):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def _is_emoji(char: str) -> bool:
    return unicodedata.category(char) == "So"


def clean_hashtags(text: str, max_trailing: int = 5) -> str:
    """Remove duplicate hashtags from the final hashtag block and keep at most `max_trailing`.

    The fine-tuned model sometimes ends a post with a runaway list of hashtags
    (`#radicalthoughts` x 40). Hashtags inside the body are left untouched.
    """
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


def truncate_repetitions(text: str, max_repeats: int = 2) -> str:
    """Cut the text before the first sentence that starts a loop.

    Catches the loops of the model ("I've learned that coffee can be a way to..." x 10). Line breaks
    are kept. A sentence starts a loop when:
    - its opening (4 first words, lowercase, no punctuation) appears for the (max_repeats + 1)th time;
    - or its 3-word opening appears for the (max_repeats + 2)th time ("I had to make / ask / admit...":
      a 3-fold anaphora is a LinkedIn classic, a 4th one is a loop);
    - or it is an exact repeat of a previous sentence.
    """
    counts: dict[str, int] = {}
    seen: set[str] = set()
    lines: list[str] = []
    for line in text.split("\n"):  # line breaks written by the model are kept
        kept = []
        looped = False
        for sentence in _split_sentences(line):
            words = re.sub(r"[^\w\s']", " ", sentence.lower()).split()
            key4, key3, full = "4:" + " ".join(words[:4]), "3:" + " ".join(words[:3]), " ".join(words)
            counts[key4] = counts.get(key4, 0) + 1
            counts[key3] = counts.get(key3, 0) + 1
            is_loop = len(words) >= 3 and (counts[key4] > max_repeats or counts[key3] > max_repeats + 1)
            if is_loop or (full and full in seen):
                looped = True
                break
            seen.add(full)
            kept.append(sentence)
        lines.append(" ".join(kept))
        if looped:
            break
    return "\n".join(lines).strip()


def trim_incomplete_sentence(text: str) -> str:
    """Drop the last sentence when it was cut by the token limit.

    A text is complete when it ends with . ! ? … ) " ” ’, a hashtag or an emoji.
    If dropping the sentence would empty the text, it is returned as is.
    """
    stripped = re.sub(r"\s*#+$", "", text.strip())  # dangling '#' cut by the token limit
    if not stripped:
        return stripped
    last_char = stripped.rstrip("️‍")[-1:]
    if re.search(r"[.!?…)\"”’]$|#\w+$", stripped) or (last_char and _is_emoji(last_char)):
        return stripped
    sentences = _split_sentences(stripped)
    if len(sentences) <= 1:
        return stripped
    cut = stripped.rfind(sentences[-1])
    if cut <= 0:  # last sentence rebuilt by _split_sentences ("1." + item): fall back to a flat text
        return " ".join(sentences[:-1])
    return stripped[:cut].rstrip()  # keeps the line breaks of the model


def format_linkedin(text: str, max_paragraph_chars: int = 200) -> str:
    """Lay the post out like a LinkedIn post, without changing its words (idempotent).

    - first sentence = hook, alone on its line;
    - body in paragraphs of 1-2 sentences (~200 chars max);
    - a paragraph never spans two lines of the input: the line breaks written by the model are kept;
    - enumerations (1. / 1) / First, Second, ... / - ) become "• " bullets when there are 2+ items;
      keycap emoji items (1️⃣ 2️⃣ ...) keep their emoji and are not prefixed;
    - final hashtag block on its own line.
    Blocks are separated by a blank line: Chainlit's Markdown merges single line breaks.
    """
    keycap_re = re.compile(r"^(?:\d\ufe0f?\u20e3|\U0001f51f)")
    marker_re = re.compile(
        r"^(?:•\s*|\d+[.)]\s+|-\s+|\d\ufe0f?\u20e3|\U0001f51f|(?:First|Second|Third|Fourth|Fifth|Finally|Lastly),\s+)"
    )
    trailing_block = re.search(r"(?:\s*#\w+)+\s*$", text)
    body, tags = (text[: trailing_block.start()], trailing_block.group()) if trailing_block else (text, "")
    tags = " ".join(tags.split())

    # Units: [kind, text, starts_line], kind = "item" for an enumeration item, "sentence" otherwise.
    # An item runs until the next item; the last item is only its own sentence/line.
    units: list[list] = []
    for line in [line.strip() for line in body.split("\n") if line.strip()]:
        if line.startswith("•") or keycap_re.match(line):  # bullet line: keep the whole line as one item
            units.append(["item", line, True])
            continue
        for position, sentence in enumerate(_split_sentences(line)):
            units.append(["item" if marker_re.match(sentence) else "sentence", sentence, position == 0])

    # Attach the sentences between two items to the previous item
    merged: list[list] = []
    for index, (kind, value, starts_line) in enumerate(units):
        next_item_later = any(unit[0] == "item" for unit in units[index + 1 :])
        if kind == "sentence" and merged and merged[-1][0] == "item" and next_item_later:
            merged[-1][1] += " " + value
        else:
            merged.append([kind, value, starts_line])

    # Bullets only for runs of 2+ consecutive items; lone items go back to plain sentences
    blocks: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            blocks.append(" ".join(paragraph))
            paragraph.clear()

    for index, (kind, value, starts_line) in enumerate(merged):
        in_run = kind == "item" and (
            (index > 0 and merged[index - 1][0] == "item")
            or (index + 1 < len(merged) and merged[index + 1][0] == "item")
        )
        if in_run:
            flush()
            if keycap_re.match(value):  # the model's own emoji marker is the bullet
                blocks.append(value)
                continue
            item = marker_re.sub("", value, count=1).strip()
            blocks.append("• " + item[:1].upper() + item[1:])
            continue
        if not blocks and not paragraph:  # hook
            blocks.append(value)
            continue
        fits = (
            not starts_line
            and len(paragraph) < 2
            and len(" ".join(paragraph + [value])) <= max_paragraph_chars
            and (not paragraph or re.search(r"[.!?…)\"”’]$", paragraph[-1]))
        )
        if not fits:
            flush()
        paragraph.append(value)
    flush()

    if tags:
        blocks.append(tags)
    return "\n\n".join(blocks)


def postprocess_post(text: str) -> str:
    """Full post-processing of a generated post."""
    text = truncate_repetitions(text)
    text = trim_incomplete_sentence(text)
    text = clean_hashtags(text)
    return format_linkedin(text)


def get_device() -> str:
    """Pick the best available device: CUDA (Vertex T4), Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def input_too_long(message: str) -> bool:
    return len(message.split()) > MAX_INPUT_WORDS or len(message) > MAX_INPUT_CHARS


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
        end_id = self.tokenizer.convert_tokens_to_ids("<|end|>")
        self.stop_ids = [self.tokenizer.eos_token_id, end_id]
        newline_id = self.tokenizer.encode("\n", add_special_tokens=False)[-1]
        self.exempt_ids = [self.tokenizer.eos_token_id, end_id, newline_id]

    def _to_message_and_prompt(self, instance: Any) -> tuple[str, str]:
        """Accept a pre-templated prompt, a raw message, or a plain string."""
        if isinstance(instance, str):
            message = instance
        elif "prompt" in instance:
            prompt = instance["prompt"]
            return prompt.split("<|user|>")[-1].split("<|end|>")[0].strip(), prompt
        else:
            message = instance["message"]
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True
        )
        return message, prompt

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
        parameters["max_new_tokens"] = min(int(parameters["max_new_tokens"]), MAX_NEW_TOKENS)
        penalty = float(parameters.pop("repetition_penalty_generated"))

        predictions = []
        for instance in instances:
            message, prompt = self._to_message_and_prompt(instance)
            if input_too_long(message):
                predictions.append({"response": "", "error": "input_too_long"})
                continue
            inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt", return_token_type_ids=False).to(
                self.model.device
            )
            prompt_length = inputs["input_ids"].shape[1]
            processors = LogitsProcessorList([GeneratedOnlyRepetitionPenalty(penalty, prompt_length, self.exempt_ids)])
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    eos_token_id=self.stop_ids,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    logits_processor=processors,
                    **parameters,
                )
            raw_output = self.tokenizer.decode(output[0], skip_special_tokens=False)
            matches = ASSISTANT_PATTERN.findall(raw_output)
            response = matches[-1].strip() if matches else raw_output.strip()
            predictions.append({"response": postprocess_post(response), "raw_output": raw_output})

        return {"predictions": predictions}
