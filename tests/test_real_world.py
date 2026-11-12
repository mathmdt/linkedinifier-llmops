"""Tests of the real-world test helpers (facts file, baseline prompt, scoring, notebook syntax)."""

import ast
import json
import re
from pathlib import Path

import pandas as pd

from src.absurd_generation import POSITIVE_EXAMPLES, POST_SYSTEM_INSTRUCTION
from src.constants import MAX_INPUT_CHARS, MAX_INPUT_WORDS
from src.real_world import baseline_messages, load_facts, score, score_results, summary

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "real_world_test_colab.ipynb"


def too_long(fact: str) -> bool:
    return len(fact.split()) > MAX_INPUT_WORDS or len(fact) > MAX_INPUT_CHARS


def test_facts_file_is_valid():
    facts = load_facts()
    assert facts["id"].is_unique and (facts["fact"].str.strip() != "").all()
    assert set(POSITIVE_EXAMPLES[i][0] for i in range(10)) <= set(facts["fact"])
    long_ones = facts[facts["fact"].map(too_long)]
    assert long_ones["id"].tolist() == ["limit-08"]  # the only fact meant to be refused by the handler


def test_baseline_messages_never_show_the_tested_example():
    fact = POSITIVE_EXAMPLES[0][0]
    messages = baseline_messages(fact)
    assert len(messages) == 7 and messages[-1] == {"role": "user", "content": f"INPUT: {fact}"}
    assert [m["role"] for m in messages] == ["user", "assistant"] * 3 + ["user"]
    assert all(fact not in m["content"] for m in messages[:-1])
    assert messages[0]["content"].startswith(POST_SYSTEM_INSTRUCTION)
    assert all(POST_SYSTEM_INSTRUCTION not in m["content"] for m in messages[1:])


def test_baseline_last_turn_passes_the_handler_limit():
    for row in load_facts().itertuples():
        last = baseline_messages(row.fact)[-1]["content"]
        assert too_long(last) == too_long(row.fact) or row.id == "limit-08"


def test_score_and_summary():
    post = "6:14 AM. I ate pasta. 🍝\n\nCarbs are a strategy.\n\nAre you loading?\n\n#Pasta #Leadership"
    s = score("I ate pasta last night.", post)
    assert s["keyword_overlap"] == 1.0 and s["hashtags"] == 2 and s["time_opening"] and s["ending"] == "question"
    assert score("I ate pasta.", "")["empty"]
    assert score("J'ai raté mon bus.", "J'ai raté mon bus, et c'est une leçon.\n\n#Bus")["french_output"]
    results = pd.DataFrame({"id": ["a", "a"], "group": ["brief", "brief"], "fact": ["I ate pasta."] * 2,
                            "model": ["v2", "base"], "post": [post, ""]})
    table = summary(score_results(results)).set_index("model")
    assert table.loc["v2", "keyword_overlap"] == 1.0 and table.loc["base", "empty"] == 1.0


def test_notebook_is_valid_and_its_code_parses():
    nb = json.loads(NOTEBOOK.read_text())
    assert nb["metadata"]["accelerator"] == "GPU"
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            source = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
            python = re.sub(r"^(\s*)!.*$", r"\1pass", source, flags=re.MULTILINE)  # shell lines
            ast.parse(python)
