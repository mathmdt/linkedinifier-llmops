"""Prompt and validation for the 'banal fact' (model input) generated from each LinkedIn post."""

import re
import unicodedata

SYSTEM_INSTRUCTION = """\
You reverse-engineer LinkedIn posts. Given an inspirational LinkedIn post, write the small, \
boring, everyday fact that could have inspired its author to write it.

Rules for the fact:
- English, exactly one sentence, first person ("I", "my", "me").
- Fewer than 20 words.
- Deliberately ordinary and concrete: a mundane event or observation, as you would text it to a friend.
- Never use LinkedIn vocabulary (leadership, lesson, growth, mindset, journey, success, inspire, \
passion, grateful, humbled, resilience...).
- No hashtags, no emojis, no quotes, no names of companies or people.
- Do not summarise the post's message or moral: only state the trivial trigger.

Answer with the sentence only."""

FEW_SHOT_EXAMPLES = [
    (
        "This morning, my 6-year-old refused to put on her shoes. For 20 minutes. I could have forced "
        "it. Instead I asked her why. Turns out they hurt. Most 'difficult' people on your team aren't "
        "difficult. They just have a pebble in their shoe nobody asked about. Ask more. Assume less. "
        "#leadership #parenting",
        "My daughter took twenty minutes to put her shoes on this morning.",
    ),
    (
        "I've been rejected 147 times. Yesterday, the 148th investor said yes. Every 'no' taught me "
        "something about my pitch, my product and myself. If you're on rejection #12, keep going. "
        "Your yes is closer than you think. 🚀",
        "I got another email from someone saying no to my request.",
    ),
    (
        "Our coffee machine broke on Monday. By Wednesday, people from three different departments "
        "were walking together to the café downstairs and sharing ideas. Sometimes the best "
        "collaboration tool costs nothing. What's your 'broken coffee machine'? #culture #teamwork",
        "The coffee machine at my office has been broken since Monday.",
    ),
]

MAX_FACT_WORDS = 20

BANNED_WORDS_RE = re.compile(
    r"\b(leader\w*|lesson\w*|growth|grow(s|ing)?|mindset\w*|journey\w*|success\w*|inspir\w*|"
    r"motivat\w*|passion\w*|grateful|gratitude|humbl\w*|resilien\w*|hustl\w*|empower\w*|"
    r"synerg\w*|takeaway\w*|thrive\w*|purpose\w*|vision\w*)\b",
    flags=re.IGNORECASE,
)
FIRST_PERSON_RE = re.compile(r"\b(I|me|my|mine|myself|we|us|our|ours)\b", flags=re.IGNORECASE)
# A sentence end is punctuation followed by a capitalised word, unless it closes a common abbreviation.
INNER_SENTENCE_END_RE = re.compile(r"(?<!\bSt)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)[.!?;]\s+[A-Z]")


def build_prompt(post: str) -> str:
    """User prompt with few-shot examples, then the post to process."""
    shots = "\n\n".join(f"POST:\n{post_ex}\n\nFACT:\n{fact_ex}" for post_ex, fact_ex in FEW_SHOT_EXAMPLES)
    return f"{shots}\n\nPOST:\n{post}\n\nFACT:\n"


def normalize_fact(text: str) -> str:
    """Strip whitespace, surrounding quotes and a leading 'FACT:' the model may echo."""
    text = re.sub(r"^\s*FACT:\s*", "", text.strip(), flags=re.IGNORECASE)
    text = text.strip().strip("\"'“”‘’").strip()
    return re.sub(r"\s+", " ", text)


def fact_errors(fact: str) -> list[str]:
    """List the constraints the fact breaks (empty list means valid)."""
    errors = []
    if not fact:
        return ["empty"]
    if len(fact.split()) >= MAX_FACT_WORDS:
        errors.append("too long")
    if "\n" in fact or INNER_SENTENCE_END_RE.search(fact):
        errors.append("more than one sentence")
    if not FIRST_PERSON_RE.search(fact):
        errors.append("not first person")
    if BANNED_WORDS_RE.search(fact):
        errors.append("LinkedIn vocabulary")
    if "#" in fact:
        errors.append("hashtag")
    if any(unicodedata.category(ch) == "So" for ch in fact):
        errors.append("emoji")
    return errors
