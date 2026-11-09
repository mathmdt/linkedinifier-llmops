"""Session 3 - Evaluation component: ragas metrics + LinkedIn style metrics on the test predictions.

There is no single right post for a banal fact, so overlap metrics (ROUGE, BLEU, string
similarity) stay low by nature: they are mostly useful to compare runs. Exact match is dropped
(always 0 on long free text). Style metrics check that the generated posts look like the real
ones: length, hashtags, emojis. `fact_overlap` measures the relevance of the post to the fact
(share of the fact's keywords found in the post).

The model output is first post-processed with `postprocess_post` (loops, cut sentences,
runaway hashtags, LinkedIn layout), the same post-processing as in serving. The raw output is kept in the CSV and its hashtag count logged.
"""

from kfp.dsl import Dataset, Input, Metrics, Output, component


@component(
    base_image="cicirello/pyaction:3.11",  # ships with git, needed by ragas
    packages_to_install=[
        "ragas==0.2.15",
        "langchain<1",
        "langchain-core<1",
        "langchain-community<0.4",
        "langchain-openai<1",
        "rouge-score>=0.1.2",
        "sacrebleu>=2.4.3",
        "rapidfuzz>=3.10.0",
        "pandas>=2.2.0,<3",
    ],
)
def evaluation_component(
    predictions: Input[Dataset],
    evaluation_results: Output[Dataset],
    metrics: Output[Metrics],
) -> None:
    """Compute per-sample metrics (CSV) and aggregated metrics (Kubeflow)."""
    import logging
    import re
    import unicodedata

    import pandas as pd
    from ragas import SingleTurnSample
    from ragas.metrics import BleuScore, NonLLMStringSimilarity, RougeScore

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("evaluation")

    metric_definitions = [RougeScore(), BleuScore(), NonLLMStringSimilarity()]
    overlap_names = [m.name for m in metric_definitions]

    # Copy of src/post_processing.py (components cannot import src/);
    # tests/test_post_processing.py checks that both stay identical.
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

    # Copy of src/absurd_generation.keywords / keyword_overlap (relevance of the post to the fact);
    # tests/test_absurd_generation.py checks that both stay identical.
    def keywords(text: str) -> set[str]:
        """Content words, cut to 5 letters as a cheap stemmer (train / trains, coffee / coffees)."""
        stopwords = set(
            "i me my mine a an the to of in on at for and or but is was were be been am are this that it its with from "
            "by about after before today yesterday morning afternoon evening night tonight week some so up out just get "
            "got had have has do did not no our we us you your one two all again new last first".split()
        )
        return {w[:5] for w in re.findall(r"[a-z']+", text.lower()) if w not in stopwords and len(w) > 2}

    def keyword_overlap(fact: str, post: str) -> float:
        """Share of the fact's keywords found in the post (0 = unrelated, 1 = all there)."""
        fact_words = keywords(fact)
        return len(fact_words & keywords(post)) / max(len(fact_words), 1)

    def compute_metrics(user_input: str, response: str, reference: str) -> dict:
        sample = SingleTurnSample(
            user_input=str(user_input), response=str(response), reference=str(reference)
        )
        return {m.name: m.single_turn_score(sample) for m in metric_definitions}

    def style(text: str, prefix: str) -> dict:
        text = str(text)
        return {
            f"{prefix}_chars": len(text),
            f"{prefix}_has_hashtag": int(bool(re.search(r"#\w+", text))),
            f"{prefix}_hashtags": len(re.findall(r"#\w+", text)),
            f"{prefix}_has_emoji": int(any(unicodedata.category(ch) == "So" for ch in text)),
        }

    df = pd.read_csv(predictions.path).fillna("")
    df["raw_response"] = df["extracted_response"]
    df["extracted_response"] = df["raw_response"].apply(postprocess_post)
    logger.info("Evaluating %d predictions with %s + style metrics", len(df), overlap_names)

    scores = [
        compute_metrics(row.user_input, row.extracted_response, row.reference)
        | style(row.extracted_response, "response")
        | style(row.reference, "reference")
        | {"raw_response_hashtags": len(re.findall(r"#\w+", row.raw_response))}
        | {
            "response_fact_overlap": keyword_overlap(row.user_input, row.extracted_response),
            "reference_fact_overlap": keyword_overlap(row.user_input, row.reference),
        }
        for row in df.itertuples()
    ]
    results = pd.concat([df.reset_index(drop=True), pd.DataFrame(scores)], axis=1)
    results.to_csv(evaluation_results.path, index=False)
    logger.info("Per-sample results written to %s", evaluation_results.path)

    for name in overlap_names:
        metrics.log_metric(f"{name}_mean", round(float(results[name].mean()), 4))
        metrics.log_metric(f"{name}_min", round(float(results[name].min()), 4))
    for name in ["chars", "has_hashtag", "hashtags", "has_emoji", "fact_overlap"]:
        for prefix in ["response", "reference"]:
            metrics.log_metric(f"{prefix}_{name}_mean", round(float(results[f"{prefix}_{name}"].mean()), 4))
    metrics.log_metric("raw_response_hashtags_mean", round(float(results["raw_response_hashtags"].mean()), 4))
    metrics.log_metric("num_samples", len(results))
    logger.info("Aggregated: %s", results.select_dtypes("number").mean().round(4).to_dict())
