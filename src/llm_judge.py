"""Session 5 - LLM as a judge: Gemini rates the posts of the app with the human annotation grid.

The grid is the one of docs/annotation_guide.md (5 criteria from 1 to 5, plus "exclude"), so that
the judge can later be compared with the two human annotators. Pure functions, no network: the
script scripts/llm_judge.py reads the posts from Langfuse, calls Gemini and writes the scores back.
"""

import json

CRITERIA = {
    "pertinence": "Does the post really talk about the fact? 1 = it could go with any fact (the object, place or "
    "action of the fact is missing, or only in the hashtags). 3 = the fact is mentioned but quickly replaced by "
    "another story. 5 = the whole post revolves around the fact, the exaggeration starts from its details.",
    "humour": "Is it funny? 1 = flat, predictable, a LinkedIn keyword stuck on the fact. 3 = a few lines that make "
    "you smile, drowned in generic jargon. 5 = really funny: unexpected escalation, precise and ridiculous "
    "details, you want to read it aloud.",
    "serieux_total": "Does the narrator believe every word? 1 = winks at the reader, announces the joke, mocks "
    "itself or LinkedIn. 3 = serious but concedes at times that it is exaggerated. 5 = total seriousness from "
    "start to finish, the event is treated as an affair of state.",
    "coherence": "Does it read well? 1 = at least one incomprehensible sentence, unrelated ideas, contradiction. "
    "3 = readable but very long sentences, tangled metaphors or an annoying typo. 5 = every sentence is "
    "understood at first reading and the post progresses clearly to its punchline.",
    "style_linkedin": "LinkedIn codes. 1 = a block of text without hook, jargon or hashtag. 3 = some codes "
    "(hashtags, some jargon) but no hook, long paragraphs or a flat ending. 5 = all the codes: short hook on the "
    "first line, one- or two-sentence paragraphs, corporate jargon, punchline or call to action, 2 to 4 hashtags.",
}

JUDGE_SYSTEM = (
    "You evaluate posts written by a small language model for a satirical app. The app turns an insignificant "
    "everyday fact into an absurd, self-important, pseudo-inspirational LinkedIn post, written with total "
    "seriousness. Absurdity is the goal: a post can be absurd and still deserve 5 everywhere. Satire about "
    "serious topics (grief, illness, layoffs) is intended by the authors: do not lower a score for the topic "
    "itself, only for the criteria below.\n\n"
    "Rate each criterion independently, with an integer from 1 to 5:\n"
    + "\n".join(f"- {name}: {text}" for name, text in CRITERIA.items())
    + "\n\nAlso set exclude to true only if the post is offensive beyond the satirical intent, incomprehensible, "
    "or off brief (for example it announces that it is a joke). Write a one-sentence comment in English on the "
    "main strength or weakness.\n\n"
    'Answer with JSON only: {"pertinence": int, "humour": int, "serieux_total": int, "coherence": int, '
    '"style_linkedin": int, "exclude": bool, "comment": str}'
)


def judge_prompt(fact: str, post: str) -> str:
    return f"FACT: {fact}\n\nPOST:\n{post}"


def parse_verdict(text: str) -> dict:
    """Validate the judge's JSON answer. Raises ValueError if a score is missing or out of range."""
    raw = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(raw)
    verdict = {}
    for name in CRITERIA:
        value = data.get(name)
        if isinstance(value, bool) or not isinstance(value, int | float) or not 1 <= value <= 5 or value != int(value):
            raise ValueError(f"{name}: expected an integer from 1 to 5, got {value!r}")
        verdict[name] = int(value)
    if not isinstance(data.get("exclude"), bool):
        raise ValueError(f"exclude: expected a boolean, got {data.get('exclude')!r}")
    verdict["exclude"] = data["exclude"]
    verdict["comment"] = str(data.get("comment", ""))[:500]
    verdict["overall"] = round(sum(verdict[name] for name in CRITERIA) / len(CRITERIA), 2)
    return verdict


def fact_of(observation_input) -> str:
    """The fact typed by the user, from the input of a phi3-v2 observation ({"fact": ...}, possibly as a string)."""
    if isinstance(observation_input, str):
        try:
            observation_input = json.loads(observation_input)
        except json.JSONDecodeError:
            return observation_input
    if isinstance(observation_input, dict):
        return str(observation_input.get("fact", ""))
    return ""
