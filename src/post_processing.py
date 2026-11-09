"""Post-processing of the generated posts, shared by the evaluation step and the serving handler.

`postprocess_post` chains: truncate_repetitions -> trim_incomplete_sentence -> clean_hashtags
-> format_linkedin. All functions are pure and keep the emojis produced by the model (none added).

src/handler.py and src/pipeline_components/evaluation_component.py must stay self-contained,
so they keep a copy of these functions: tests/test_post_processing.py checks the copies stay
identical. Regexes are compiled inside each function so that a function can be copied alone.
"""

import re
import unicodedata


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
