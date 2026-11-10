"""Tests of the dataset quality helpers (pure, local: no LLM, no GCP)."""

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from scripts.dataset_quality import annotation_agreement, annotation_kit
from src.dataset_quality import (
    ANNOTATION_COLUMNS,
    CRITERIA,
    EXCLUDE_FLAG,
    agreement_table,
    classify_leak,
    cross_jaccard,
    disagreements,
    distinct_n,
    document_frequency,
    emojis,
    ending_type,
    exclusion_rate,
    jaccard,
    landis_koch,
    length_matched_sample,
    nearest_neighbours,
    normalize_for_dedup,
    pairwise_jaccard,
    row_max_off_diagonal,
    split_hashtag_block,
    starts_with_time,
    stratified_sample,
    tic_ngrams,
    tokens,
    top_pairs,
    word_count,
)
from src.absurd_generation import post_errors

POST = "6:14 AM. I ate pasta. 🍝\n\nTrue leadership starts in the kitchen.\n\nDrop a 🍝 below.\n\n#Leadership #Pasta"


# --- text helpers --------------------------------------------------------------------------------


def test_split_hashtag_block_removes_only_the_final_block():
    body, tags = split_hashtag_block(POST)
    assert tags == ["#Leadership", "#Pasta"]
    assert body.endswith("Drop a 🍝 below.")
    body, tags = split_hashtag_block("I love #Mondays and pasta.")
    assert tags == [] and body == "I love #Mondays and pasta."


def test_split_hashtag_block_handles_several_hashtag_lines():
    body, tags = split_hashtag_block("Body.\n\n#A #B\n#C\n")
    assert body == "Body." and tags == ["#A", "#B", "#C"]


def test_normalize_for_dedup():
    assert normalize_for_dedup("I ate  Pasta!") == normalize_for_dedup("i ate pasta")
    assert normalize_for_dedup("I ate pasta") != normalize_for_dedup("I ate rice")


def test_word_count_matches_post_errors():
    words = " ".join(["word"] * 39)
    assert word_count(words + " #Tag") == 39
    assert "39 words" in post_errors("I ate word.", words + " #Tag")


def test_emojis_counts_pictographs_and_keycaps():
    assert emojis("Go 🚀🚀 1️⃣ ok ☕️") == ["🚀", "🚀", "1⃣", "☕"]
    assert emojis("No emoji here: 9:14 AM, 42%.") == []


def test_tokens_normalizes_numbers_and_quotes():
    assert tokens("At 9:14 AM I didn’t", numbers=True) == ["at", "N", "N", "am", "i", "didn't"]


def test_starts_with_time():
    assert starts_with_time("6:14 AM. Coffee.")
    assert starts_with_time("⏰ 11:42 PM. Coffee.")
    assert not starts_with_time("At 6:14 AM, coffee.")


@pytest.mark.parametrize(
    "body, expected",
    [
        ("Long story. Are you ready to scale?", "question"),
        ("Long story. Are you ready to scale? 🚀", "question"),
        ("Long story. Drop a 🍝 below.", "cta"),
        ("Long story. Share this with your team.", "cta"),
        ("Long story. Here is how 👇", "cta"),
        ("Long story. Leadership is a choice.", "statement"),
    ],
)
def test_ending_type(body, expected):
    assert ending_type(body) == expected


# --- diversity -----------------------------------------------------------------------------------


def test_document_frequency_counts_each_item_once_per_document():
    assert document_frequency([["a", "a", "b"], ["a"], ["c"]]) == [("a", 2 / 3), ("b", 1 / 3), ("c", 1 / 3)]


def test_tic_ngrams_excludes_fact_and_stopword_only_ngrams():
    facts = ["I ate pasta with my friend.", "I washed a blue cup.", "I fed the cat."]
    bodies = [
        "I ate pasta with my friend. It was a high stakes merger.",
        "I washed a blue cup. It was a high stakes merger.",
        "It was the end of it all. I fed the cat.",
    ]
    tics = dict(tic_ngrams(facts, bodies, top=50))
    assert tics["was a high stakes merger"] == pytest.approx(2 / 3)
    assert "a high stakes" not in tics  # subsumed by the longer n-gram, same documents
    assert not any("pasta" in g for g in tics)  # comes from the fact
    assert "it was the" not in tics  # only stopwords


def test_distinct_n():
    assert distinct_n([["a", "b"], ["a", "c"]], 1) == {"corpus": 0.75, "per_post": 1.0}
    assert distinct_n([["a", "a", "a"]], 2)["corpus"] == 0.5


def test_length_matched_sample_follows_reference_lengths():
    reference = [10] * 50 + [100] * 50
    candidates = list(range(1, 300)) * 10  # many candidates of each length, like real posts
    idx = length_matched_sample(reference, candidates, 100, seed=1)
    assert len(set(idx)) == 100
    chosen = np.array([candidates[i] for i in idx])
    assert abs(chosen.mean() - 55) < 3
    assert max(sorted(chosen)[:50]) <= 15


def test_pairwise_jaccard_matches_set_jaccard():
    sets = [{1, 2, 3}, {2, 3, 4}, {9}, set()]
    matrix = pairwise_jaccard(sets)
    for i, a in enumerate(sets):
        for j, b in enumerate(sets):
            if a or b:
                assert matrix[i, j] == pytest.approx(jaccard(a, b))
    assert cross_jaccard(sets[:1], sets[1:2])[0, 0] == pytest.approx(0.5)


def test_top_pairs_and_row_max():
    sim = np.array([[1, 0.2, 0.9], [0.2, 1, 0.1], [0.9, 0.1, 1]])
    assert top_pairs(sim, 2) == [(0, 2, 0.9), (0, 1, 0.2)]
    assert row_max_off_diagonal(sim).tolist() == [0.9, 0.2, 0.9]


# --- leakage -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cosine, jac, expected",
    [(0.85, 0.1, "near-identical"), (0.5, 0.6, "near-identical"), (0.7, 0.3, "close"), (0.59, 0.59, "new")],
)
def test_classify_leak(cosine, jac, expected):
    assert classify_leak(cosine, jac) == expected


def test_nearest_neighbours_finds_reworded_fact():
    train = ["I filled the ceramic water bowl for my cat.", "I missed the 8 am bus.", "I bought a red umbrella."]
    test = ["I filled the water bowl for my cat.", "I painted my garden fence green."]
    nn = nearest_neighbours(test, train)
    assert nn.loc[0, "train_by_cosine"] == train[0]
    assert nn.loc[0, "leak"] == "near-identical"
    assert nn.loc[1, "leak"] == "new"


# --- annotation ----------------------------------------------------------------------------------


def toy_pairs(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "input": [f"I did thing {i}." for i in range(n)],
            "output": [f"Post about thing {i}.\n\n#Tag" for i in range(n)],
            "category": rng.choice([f"cat{k}" for k in range(16)], n),
            "structure": rng.choice([f"struct{k}" for k in range(7)], n),
            "mechanism": rng.choice([f"mech{k}" for k in range(8)], n),
        }
    )


def test_stratified_sample_covers_every_category_and_structure():
    df = toy_pairs()
    sample = stratified_sample(df, 80, by="category", balance="structure", seed=42)
    assert len(sample) == 80 and sample.index.is_unique
    assert set(sample["category"]) == set(df["category"])
    assert set(sample["structure"]) == set(df["structure"])
    assert sample["category"].value_counts().max() - sample["category"].value_counts().min() <= 1
    again = stratified_sample(df, 80, by="category", balance="structure", seed=42)
    assert again.index.tolist() == sample.index.tolist()


def test_annotation_workbook_hides_labels_and_validates(tmp_path):
    sample = annotation_kit.build_sample(toy_pairs())
    path = tmp_path / "annotation_A.xlsx"
    annotation_kit.write_workbook(sample, path)
    ws = load_workbook(path).active
    assert [c.value for c in ws[1]] == ANNOTATION_COLUMNS
    assert ws.max_row == 81 and ws.freeze_panes == "D2"
    rules = {dv.formula1: str(dv.sqref) for dv in ws.data_validations.dataValidation}
    assert rules['"1,2,3,4,5"'] == "D2:D81 E2:E81 F2:F81 G2:G81 H2:H81"
    assert rules['"0,1"'] == "I2:I81"
    read = pd.read_excel(path)
    assert read[CRITERIA + [EXCLUDE_FLAG]].isna().all().all()  # nothing pre-filled
    assert not {"category", "structure", "mechanism"} & set(read.columns)


def simulated(ids, facts, seed, base=None, noise=1):
    """Random 1-5 scores (or `base` +- noise), random 0/1 flags: simulated annotators for the tests only."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"id": ids, "fait": facts, "post": "p"})
    for c in CRITERIA:
        values = rng.integers(1, 6, len(ids)) if base is None else np.clip(base[c] + rng.integers(-noise, noise + 1, len(ids)), 1, 5)
        df[c] = values
    df[EXCLUDE_FLAG] = (rng.random(len(ids)) < 0.1).astype(int) if base is None else base[EXCLUDE_FLAG]
    df["commentaire"] = None
    return df


def test_agreement_perfect_and_random():
    ids, facts = list(range(1, 81)), [f"fact {i}" for i in range(80)]
    a = simulated(ids, facts, seed=1)
    table = agreement_table(a, a.copy()).set_index("critere")
    assert (table["kappa"] == 1).all() and (table["accord_exact"] == 1).all()
    b = simulated(ids, facts, seed=2)
    table = agreement_table(a, b).set_index("critere")
    assert table.loc[CRITERIA, "kappa"].abs().max() < 0.4  # independent random raters
    assert table.loc["a_exclure", "kappa_type"] == "simple"
    close = simulated(ids, facts, seed=3, base=a, noise=1)
    table = agreement_table(a, close).set_index("critere")
    assert (table.loc[CRITERIA, "accord_pm1"] == 1).all()
    assert (table.loc[CRITERIA, "kappa"] > 0.5).all()
    assert disagreements(a, close).empty


def test_disagreements_and_exclusion_rate():
    a = pd.DataFrame({"id": [1, 2], "fait": ["f1", "f2"], **{c: [3, 3] for c in CRITERIA}, EXCLUDE_FLAG: [0, 1]})
    b = a.copy()
    b.loc[0, "humour"] = 5
    b.loc[1, "coherence"] = 4
    dis = disagreements(a, b)
    assert dis[["id", "critere", "A", "B"]].values.tolist() == [[1, "humour", 3, 5]]
    assert exclusion_rate(a, b) == 0.5


@pytest.mark.parametrize("kappa, label", [(0.1, "faible"), (0.3, "passable"), (0.5, "modéré"), (0.7, "substantiel"), (0.9, "presque parfait")])
def test_landis_koch(kappa, label):
    assert landis_koch(kappa) == label


def test_agreement_script_end_to_end(tmp_path, capsys):
    sample = annotation_kit.build_sample(toy_pairs())
    key = sample[["id", "category", "structure", "mechanism", "input", "output"]]
    key.to_csv(tmp_path / "annotation_key.csv", index=False)
    a = simulated(sample["id"].tolist(), sample["input"].tolist(), seed=10)
    b = simulated(sample["id"].tolist(), sample["input"].tolist(), seed=11, base=a, noise=2)
    a.to_excel(tmp_path / "annotation_A.xlsx", index=False)
    b.to_excel(tmp_path / "annotation_B.xlsx", index=False)
    result = annotation_agreement.main(
        ["--a", str(tmp_path / "annotation_A.xlsx"), "--b", str(tmp_path / "annotation_B.xlsx"), "--out-dir", str(tmp_path / "out")]
    )
    out = capsys.readouterr().out
    assert "Agreement per criterion" in out and "Mean scores by structure" in out
    assert len(result["agreement"]) == len(CRITERIA) + 1
    assert set(result["by_category"]["category"]) == set(key["category"])
    assert (tmp_path / "out" / "annotation_agreement.csv").exists()
    assert not result["disagreements"].empty  # noise of +-2 creates gaps to discuss
