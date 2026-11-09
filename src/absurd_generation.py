"""Data v2 - synthetic (banal fact -> absurd LinkedIn post) pairs generated with Gemini.

The target style comes from the project brief (absurd_linkedin_dataset_english_emojis.docx):
an insignificant everyday fact becomes a wildly overblown, pseudo-inspirational corporate post,
written with complete sincerity. Generation goes fact -> post (v1 went post -> fact, which gave
vague facts loosely tied to real posts).

Two prompts:
- facts: N concrete, mundane, first-person facts for a category of daily life;
- posts: one post per fact, with the brief's system prompt, its positive and negative examples,
  and one exaggeration mechanism drawn at random to diversify the outputs.
"""

import hashlib
import re

# ---------------------------------------------------------------------------------------------
# Facts
# ---------------------------------------------------------------------------------------------

FACT_CATEGORIES = [
    "food and cooking",
    "commuting and public transport",
    "household chores",
    "technology and gadgets",
    "social life and friends",
    "small everyday wins",
    "minor failures and clumsiness",
    "absurd observations in the street or in nature",
    "shopping and errands",
    "office life (printers, meetings, coffee machine, emails)",
    "sleep and morning routine",
    "weather",
    "pets and animals",
    "sport and exercise",
    "family and neighbors",
    "hobbies and leisure",
]

FACT_SYSTEM_INSTRUCTION = """You write short, insignificant everyday facts, as a person would say them.

Rules for every fact:
- one sentence, first person ("I" or "My"), past tense or present perfect, 5 to 15 words;
- concrete and specific: name the object, place, food or person involved;
- truly mundane: no emotion, no lesson, no opinion, no achievement, no big life event;
- no hashtags, no emojis, no quotes;
- all facts in a list must be different situations (not the same fact reworded)."""

FACT_EXAMPLES = [
    "I ate pasta last night.",
    "I missed the subway this morning.",
    "My laptop crashed during a meeting.",
    "I spilled my coffee.",
    "I changed my bedsheets.",
    "I found a seat on the bus.",
    "My friend canceled dinner.",
    "I took out the trash.",
    "My phone battery was at 1%.",
    "I saw a pigeon walking down the street.",
]


def build_fact_prompt(category: str, n: int, avoid: list[str]) -> str:
    """Prompt asking for `n` facts about `category`, different from the ones already generated."""
    lines = [
        f"Write {n} different everyday facts about: {category}.",
        "Examples of the expected style (other categories): " + " | ".join(FACT_EXAMPLES[:5]),
        "Return ONLY a JSON array of strings.",
    ]
    if avoid:
        lines.append("Do not repeat or reword these existing facts: " + " | ".join(avoid[-40:]))
    return "\n".join(lines)


def normalize_fact(text: str) -> str:
    text = " ".join(str(text).split()).strip().strip('"“”')
    if text and text[-1] not in ".!?":
        text += "."
    return text


def fact_errors(fact: str) -> list[str]:
    """Constraints of a valid fact."""
    errors = []
    words = fact.split()
    if not 4 <= len(words) <= 18:
        errors.append(f"{len(words)} words")
    if not re.match(r"^(I|I'm|I've|My)\b", fact):
        errors.append("not first person")
    if re.search(r"#|[\U0001F300-\U0001FAFF]", fact):
        errors.append("hashtag or emoji")
    return errors


# ---------------------------------------------------------------------------------------------
# Posts
# ---------------------------------------------------------------------------------------------

POST_SYSTEM_INSTRUCTION = """ROLE: You are a satirical LinkedIn ghostwriter. Transform any mundane one-sentence input into an extremely exaggerated, self-important, pseudo-inspirational LinkedIn post. The narrator believes every word.
1. Never reject an ordinary fact. The more trivial the input, the bigger the claimed revelation.
2. Start from the exact everyday event supplied by the user; make it personal and concrete.
3. Build a wildly disproportionate link to leadership, strategy, innovation, resilience, KPIs, networking, or entrepreneurship.
4. Write with complete sincerity. Never announce the joke, satire, irony, or parody.
5. Use short punchy paragraphs, serious-sounding business clichés, dramatic contrasts, occasional fake precision, and emojis.
6. End with an inflated takeaway; optionally include an engagement question and 2–4 hashtags.
7. Vary your opening, narrative rhythm, metaphor and closing; do not use the same template every time.
8. Keep the original input recognizable. Do not invent an unrelated major life event.
9. Target roughly 60–130 words; output ONLY the LinkedIn post, without explanation.
SUCCESS CRITERION: The result looks like a genuine personal-branding post, but the tiny source event has somehow become a profound lesson in running a business."""

POSITIVE_EXAMPLES = [
    (
        "I ate pasta last night.",
        "🍝 Last night, I ate pasta. And I discovered something 90% of managers still don’t understand. "
        "One noodle alone? Fragile. A hundred noodles together? An ecosystem. 🤝 The sauce is the vision. "
        "The parmesan is the added value. 🚀 Leadership isn’t about being on the plate. It’s about giving "
        "purpose to everyone on it. #Leadership #Teamwork #FoodForThought",
    ),
    (
        "I missed the subway this morning.",
        "🚇 8:42 AM. The subway doors closed in front of me. I could have run. I could have complained. "
        "Instead, I chose growth. 📈 Today, I didn’t miss a train. I gained four minutes to rethink my entire "
        "life strategy. Sometimes, real leadership means letting opportunities leave without you. 💡 What "
        "train have YOU let go of lately? #Mindset #Resilience #Leadership",
    ),
    (
        "My laptop crashed during a meeting.",
        "💻 My laptop crashed in the middle of a meeting. Black screen. Silence. Twelve people staring at me. "
        "Some saw a technical issue. I saw a transformation opportunity. 🚀 For 47 seconds, I had to exist "
        "without PowerPoint. That’s when it hit me: your greatest leadership tool isn’t your laptop. It’s YOU. "
        "🙏 Thank you, MacBook, for this masterclass in resilience. #DigitalTransformation #Leadership "
        "#GrowthMindset",
    ),
    (
        "I spilled my coffee.",
        "☕ This morning, I lost €3.80. Not in the stock market. Not in a startup. On a sidewalk. In the form "
        "of spilled coffee. Some call it clumsiness. I call it an asset liquidation event. 📉 A liquidity "
        "crisis. A strategic pivot. 🔥 We can’t control what falls. But we can control the ROI of the lesson. "
        "#Entrepreneurship #RiskManagement #NeverGiveUp",
    ),
    (
        "I changed my bedsheets.",
        "🛏️ Sunday. 5:32 PM. I changed my bedsheets. A simple chore? Think again. As I removed the duvet "
        "cover, I realized we spend too long in environments that no longer serve our potential. 💡 "
        "Yesterday’s comfort is not tomorrow’s performance. Sometimes transformation begins with a fitted "
        "sheet. 🚀 #ChangeManagement #PersonalGrowth #NewBeginnings",
    ),
    (
        "I found a seat on the bus.",
        "🚌 This morning, I secured a seat. Not on the board. Not in the C-suite. On bus number 42. "
        "Competition was fierce. Supply was limited. Demand was high. 📊 But I positioned myself at the right "
        "place, at the right time. 🎯 Success doesn’t always reward speed. It rewards market anticipation. "
        "Next milestone: a window seat. #StrategicThinking #Success #BusinessMindset",
    ),
    (
        "My friend canceled dinner.",
        "📱 7:03 PM. One message. “Sorry, I can’t make dinner tonight.” For a second, I saw a canceled plan. "
        "Then I saw an agile calendar restructuring. An optimization of resources. A chance to reconnect with "
        "my core mission. 📈 A true leader doesn’t suffer cancellations. A true leader converts empty seats "
        "into growth opportunities. 🍽️ I ate alone. But I dined with my vision. #Agility #Leadership "
        "#SelfDevelopment",
    ),
    (
        "I took out the trash.",
        "🗑️ Yesterday at 10:14 PM, I made a difficult executive decision. I took out the trash. I could have "
        "postponed. Delegated. Ignored the issue. But high-performing organizations know when to let go of "
        "assets that no longer create value. 📉 That 30-liter bag? My first change-management initiative of "
        "the week. 🚀 What are YOU ready to leave behind? #Leadership #Transformation #LetGo",
    ),
    (
        "My phone battery was at 1%.",
        "🔋 1%. That’s what my phone showed at 6:37 PM. In corporate terms, a critical resource shortage. In "
        "my terms, a leadership stress test. 💼 With 1% of my resources, I still had 100% of my ambition. So I "
        "switched on Low Power Mode. 💡 Great leaders don’t always ask for more resources. They create impact "
        "with less. #Efficiency #Leadership #Resilience",
    ),
    (
        "I saw a pigeon walking down the street.",
        "🐦 This morning, I watched a pigeon. It could fly. Yet it chose to walk. I needed a moment to process "
        "that decision. This pigeon had an extraordinary capability—and refused to deploy it without "
        "strategic justification. 📊 It optimized resources. Protected energy. Owned its pace. 🚀 That wasn’t "
        "a bird. That was a CEO. I’ll never look at a sidewalk the same way again. #Leadership "
        "#StrategicVision #Inspiration",
    ),
]

NEGATIVE_EXAMPLES = [
    (
        "I ate an apple.",
        "I ate an apple today. Healthy food is essential for productivity. #Health",
        "Too literal; no ridiculous corporate analogy or dramatic escalation.",
    ),
    (
        "I missed my train.",
        "Missing a train is like missing a business opportunity. Be punctual.",
        "Too predictable and sensible; the lesson is not absurd enough.",
    ),
    (
        "I broke a glass.",
        "I broke a glass. It reminded me of resilience. #Motivation",
        "Simply pastes a LinkedIn buzzword onto the event; no storytelling.",
    ),
]

MECHANISMS = [
    ("Leadership inflation", "making any action a management lesson"),
    ("Visionary founder", "turning an errand into business strategy"),
    ("Heroic resilience", "treating a tiny inconvenience as existential adversity"),
    ("KPI obsession", "quantifying an irrelevant mundane action"),
    ("Forced networking", "rebranding a casual encounter as strategic relationship-building"),
    ("Disruption", "presenting an obvious action as an innovation"),
    ("Personal growth", "finding a life-changing insight in something meaningless"),
    ("Performative humility", "congratulating yourself for being humble"),
]

# Extra style draws (one of each per post) so that the dataset does not repeat a single template
# (brief checklist: mix narrative structures, emoji-heavy and restrained posts, varied openings).
STRUCTURES = [
    ("Revelation", "a sudden realization in the middle of the mundane moment"),
    ("Crisis", "the event told as a corporate crisis with stakes, tension and resolution"),
    ("CEO metaphor", "an object, animal or person in the scene is actually a brilliant executive"),
    ("KPI case study", "a mock business case with fake metrics, numbers and results"),
    ("Humble brag", "false modesty while clearly congratulating yourself"),
    ("Numbered lessons", "a short list of 3 'lessons' learned from the event"),
    ("Open letter", "a short thank-you note addressed to the object or person involved"),
]
LENGTHS = [
    ("short", "50 to 80 words"),
    ("long", "100 to 130 words"),
]
EMOJI_LEVELS = [
    ("restrained", "use at most 2 emojis"),
    ("emoji-heavy", "use 5 or more emojis"),
]
OPENINGS = [
    "Open directly with the event, in the first person.",
    "Open with a short dramatic fragment (2 to 4 words).",
    "Open with a fake-precise number or statistic (not a clock time).",
    "Open with a bold one-line claim about business or leadership.",
    "Open with a precise clock time.",
]
ENDINGS = [
    "End with an engagement question to the reader.",
    "End with a confident one-line statement, no question.",
    "End with a fake call to action (follow, comment, share), no question.",
]
OVERUSED_PATTERNS = [
    "Most people see X. I saw Y.",
    "To the untrained eye",
    "masterclass",
    "#LeadershipMindset",
    "Drop your thoughts below",
]

BANNED_POST_WORDS_RE = re.compile(
    r"\b(satire|satirical|parody|parodies|irony|ironic|ironically|joke|joking|humou?r|as an ai)\b", re.IGNORECASE
)
def build_post_prompt(fact: str, style: dict[str, tuple[str, str] | str], positives: list[tuple[str, str]]) -> str:
    """Few-shot prompt: good examples, bad examples, the style drawn for this post, then the fact.

    `style` has the keys mechanism, structure, length, emojis (name, how) and opening, ending (str).
    """
    parts = ["Good examples (for the tone only: do not copy their structure):"]
    parts += [f"INPUT: {fact_in}\nLINKEDIN OUTPUT: {post}" for fact_in, post in positives]
    parts.append("Bad examples (avoid these):")
    parts += [f"INPUT: {fact_in}\nBAD OUTPUT: {post}\nWHY IT FAILS: {why}" for fact_in, post, why in NEGATIVE_EXAMPLES]
    parts.append(
        "Constraints for THIS post:\n"
        f"- exaggeration mechanism: {style['mechanism'][0]} ({style['mechanism'][1]});\n"
        f"- narrative structure: {style['structure'][0]} ({style['structure'][1]});\n"
        f"- length: {style['length'][1]};\n"
        f"- emojis: {style['emojis'][1]};\n"
        f"- opening: {style['opening']}\n"
        f"- ending: {style['ending']} Then 2 to 4 hashtags.\n"
        f"- do not use these overused patterns: {'; '.join(OVERUSED_PATTERNS)}.\n"
        "- use short paragraphs separated by line breaks."
    )
    parts.append(f"INPUT: {fact}\nLINKEDIN OUTPUT:")
    return "\n\n".join(parts)


def draw_style(rng) -> dict:
    """One random draw of every style dimension (rng: a random.Random seeded per fact)."""
    return {
        "mechanism": rng.choice(MECHANISMS),
        "structure": rng.choice(STRUCTURES),
        "length": rng.choice(LENGTHS),
        "emojis": rng.choice(EMOJI_LEVELS),
        "opening": rng.choice(OPENINGS),
        "ending": rng.choice(ENDINGS),
    }


def opening_key(post: str) -> str:
    """First 3 words of a post, without emojis/punctuation: to measure the diversity of openings."""
    return " ".join(re.findall(r"[a-z0-9']+", post.lower())[:3])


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


REPLACEMENT_HASHTAGS = [
    "#ProcessOptimization", "#Execution", "#Efficiency", "#ContinuousImprovement", "#BusinessExcellence",
    "#Productivity", "#Operations", "#Scale",
]


def rebalance_hashtag(post: str, tag: str = "#OperationalExcellence", keep_one_in: int = 3) -> str:
    """Keep an overused hashtag in about 1 post out of `keep_one_in`, replace it elsewhere (deterministic).

    Gemini puts #OperationalExcellence in ~31% of the posts: the fine-tuned model would learn it as a tic.
    """
    if tag.lower() not in post.lower():
        return post
    digest = int(hashlib.sha256(post.encode()).hexdigest()[:8], 16)
    if digest % keep_one_in == 0:
        return post
    present = {t.lower() for t in re.findall(r"#\w+", post)}
    candidates = [t for t in REPLACEMENT_HASHTAGS if t.lower() not in present] or [""]
    replacement = candidates[digest % len(candidates)]
    return re.sub(re.escape(tag) + r"\b", replacement, post, flags=re.IGNORECASE).replace("  ", " ").strip()


def normalize_post(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"^(LINKEDIN OUTPUT|OUTPUT)\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip().strip('"').strip()


def post_errors(fact: str, post: str) -> list[str]:
    """Constraints of a valid post (brief: ~60-130 words, 2-4 hashtags, sincere, fact recognizable; with some slack)."""
    errors = []
    n_words = len(re.findall(r"[^\s#]+", re.sub(r"#\w+", "", post)))
    if not 40 <= n_words <= 150:
        errors.append(f"{n_words} words")
    n_hashtags = len(re.findall(r"#\w+", post))
    if not 1 <= n_hashtags <= 5:
        errors.append(f"{n_hashtags} hashtags")
    if BANNED_POST_WORDS_RE.search(post):
        errors.append("announces the joke")
    if keyword_overlap(fact, post) == 0:
        errors.append("fact not recognizable")
    if re.search(r"(?i)^(here is|here's|sure|certainly)\b", post):
        errors.append("assistant preamble")
    return errors
