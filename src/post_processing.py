"""Post-processing of the generated posts, shared by the evaluation step and the serving handler."""

import re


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
