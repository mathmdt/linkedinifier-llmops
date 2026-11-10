"""Quality checks of the v2 dataset (banal fact -> absurd LinkedIn post): pure, local, free functions.

Used by scripts/dataset_quality/ (structure, diversity, train/test leakage, human annotation kit).
Nothing here calls an LLM or GCP.
"""

import random
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics.pairwise import cosine_similarity

from src.absurd_generation import keywords

SEED = 42

# ---------------------------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------------------------

HASHTAG_RE = re.compile(r"#\w+")
TIME_OPENING_RE = re.compile(r"^\W*\d{1,2}:\d{2}")
# Pictographs, dingbats, symbols and keycaps (1️⃣). Good enough to count emojis, not a full Unicode parser.
EMOJI_RE = re.compile(
    r"[0-9#*]️?⃣"
    r"|[\U0001F000-\U0001FAFF☀-➿⬀-⯿⌀-⏿←-⇿〰〽㊗㊙]️?"
)
CTA_RE = re.compile(
    r"^\W*(drop|comment|share|repost|follow|tag|like|join|subscribe|let me know|tell me|connect)\b|👇",
    re.IGNORECASE,
)
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | {"n", "s", "t", "ll", "ve", "re", "m", "d"}


def normalize_for_dedup(text: str) -> str:
    """Lowercase, without punctuation, emojis or spaces: two texts equal here are duplicates."""
    return re.sub(r"[\W_]+", "", str(text).lower())


def split_hashtag_block(post: str) -> tuple[str, list[str]]:
    """(body, final hashtags): the trailing lines made only of hashtags are removed from the body."""
    lines = str(post).rstrip().split("\n")
    tags: list[str] = []
    while lines and lines[-1].strip() and not HASHTAG_RE.sub("", lines[-1]).strip():
        tags = HASHTAG_RE.findall(lines.pop()) + tags
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines).strip(), tags


def post_body(post: str) -> str:
    return split_hashtag_block(post)[0]


def word_count(post: str) -> int:
    """Words without hashtags, counted exactly as `post_errors` does."""
    return len(re.findall(r"[^\s#]+", HASHTAG_RE.sub("", str(post))))


def hashtags(post: str) -> list[str]:
    return HASHTAG_RE.findall(str(post))


def emojis(text: str) -> list[str]:
    return [m.replace("️", "") for m in EMOJI_RE.findall(str(text))]


def tokens(text: str, numbers: bool = False) -> list[str]:
    """Lowercase word tokens; with `numbers`, every number becomes `N` (9:14 -> N N) to expose templates."""
    words = re.findall(r"[a-z0-9']+", str(text).lower().replace("’", "'"))
    words = [w.strip("'") for w in words if w.strip("'")]
    return ["N" if numbers and w.isdigit() else w for w in words]


def starts_with_time(post: str) -> bool:
    return bool(TIME_OPENING_RE.match(str(post)))


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])\s+|\n+", str(text))
    return [p.strip() for p in parts if re.search(r"[A-Za-z]", p)]


def last_sentence(body: str) -> str:
    found = sentences(body)
    return found[-1] if found else ""


def ending_type(body: str) -> str:
    """question (last sentence ends with ?), cta (Drop/Comment/Share... or 👇) or statement."""
    last = last_sentence(body)
    stripped = EMOJI_RE.sub("", last).strip()
    if stripped.endswith("?"):
        return "question"
    if CTA_RE.search(last) or "👇" in body[-30:]:
        return "cta"
    return "statement"


def ngrams(words: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def percentile_summary(values) -> dict:
    values = np.asarray(list(values), dtype=float)
    return {
        "mean": float(values.mean()),
        "p5": float(np.percentile(values, 5)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


# ---------------------------------------------------------------------------------------------
# Diversity
# ---------------------------------------------------------------------------------------------


def document_frequency(items_per_doc, top: int | None = None) -> list[tuple[str, float]]:
    """Share of documents containing each item (each item counted once per document), most frequent first."""
    docs = list(items_per_doc)
    counts = Counter(item for items in docs for item in set(items))
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ranked = ranked[:top] if top else ranked
    return [(item, count / max(len(docs), 1)) for item, count in ranked]


def tic_ngrams(facts, bodies, n_range=(3, 5), top: int = 30, subsume: float = 0.9) -> list[tuple[str, float]]:
    """Most frequent 3- to 5-word n-grams by document frequency.

    Excluded: n-grams made only of stopwords, and n-grams that appear in the post's own fact
    (otherwise the fact's words dominate). A shorter n-gram is dropped when a longer one containing
    it covers at least `subsume` of its documents (avoids listing "at the end", "at the end of"...).
    """
    per_doc = []
    for fact, body in zip(facts, bodies):
        fact_words = tokens(fact, numbers=True)
        words = tokens(body, numbers=True)
        grams = set()
        for n in range(n_range[0], n_range[1] + 1):
            fact_grams = set(ngrams(fact_words, n))
            grams |= {g for g in ngrams(words, n) if g not in fact_grams and not all(w in STOPWORDS for w in g)}
        per_doc.append(grams)
    n_docs = len(per_doc)
    counts = Counter(g for grams in per_doc for g in grams)
    candidates = [g for g, c in counts.items() if c >= 2]
    kept = []
    for gram in candidates:
        longer = [
            other
            for other in candidates
            if len(other) == len(gram) + 1 and (other[:-1] == gram or other[1:] == gram)
        ]
        if any(counts[other] >= subsume * counts[gram] for other in longer):
            continue
        kept.append(gram)
    ranked = sorted(kept, key=lambda g: (-counts[g], -len(g), g))[:top]
    return [(" ".join(g), counts[g] / n_docs) for g in ranked]


def distinct_n(token_lists, n: int) -> dict:
    """Distinct-n over the whole corpus (unique n-grams / total) and averaged per document."""
    all_grams, per_doc = [], []
    for words in token_lists:
        grams = ngrams(words, n)
        all_grams += grams
        if grams:
            per_doc.append(len(set(grams)) / len(grams))
    return {
        "corpus": len(set(all_grams)) / max(len(all_grams), 1),
        "per_post": float(np.mean(per_doc)) if per_doc else 0.0,
    }


def length_matched_sample(reference_lengths, candidate_lengths, n: int, seed: int = SEED) -> list[int]:
    """Indices of `n` candidates whose length distribution follows the reference (quantile matching).

    For each reference length (drawn at random), take the closest-length unused candidate.
    """
    rng = np.random.default_rng(seed)
    targets = rng.choice(np.asarray(reference_lengths), size=n, replace=len(reference_lengths) < n)
    candidates = np.asarray(candidate_lengths, dtype=float)
    order = rng.permutation(len(candidates))
    used = np.zeros(len(candidates), dtype=bool)
    chosen = []
    for target in targets:
        free = order[~used[order]]
        best = free[np.argmin(np.abs(candidates[free] - target))]
        used[best] = True
        chosen.append(int(best))
    return chosen


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = tokens(text)
    return set(ngrams(words, n)) if len(words) >= n else {tuple(words)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def pairwise_jaccard(sets: list[set]) -> np.ndarray:
    """Dense n x n Jaccard matrix of `sets`, computed with a sparse product (all pairs, fast)."""
    from scipy.sparse import csr_matrix

    vocab: dict = {}
    rows, cols = [], []
    for i, items in enumerate(sets):
        for item in items:
            rows.append(i)
            cols.append(vocab.setdefault(item, len(vocab)))
    matrix = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(sets), max(len(vocab), 1)))
    inter = (matrix @ matrix.T).toarray()
    sizes = np.asarray(matrix.sum(axis=1)).ravel()
    union = sizes[:, None] + sizes[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def cross_jaccard(left: list[set], right: list[set]) -> np.ndarray:
    """len(left) x len(right) Jaccard matrix."""
    full = pairwise_jaccard(list(left) + list(right))
    return full[: len(left), len(left) :]


def tfidf_cosine(texts, analyzer: str = "word", ngram_range=(1, 1), other_texts=None) -> np.ndarray:
    """TF-IDF cosine: texts x texts, or texts x other_texts (vocabulary fitted on both)."""
    vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, lowercase=True, sublinear_tf=True)
    corpus = list(texts) + list(other_texts or [])
    matrix = vectorizer.fit_transform(corpus)
    left = matrix[: len(texts)]
    right = matrix[len(texts) :] if other_texts is not None else left
    return cosine_similarity(left, right)


def top_pairs(similarity: np.ndarray, k: int = 15) -> list[tuple[int, int, float]]:
    """k most similar distinct pairs (i < j) of a square similarity matrix."""
    upper = np.triu_indices(similarity.shape[0], k=1)
    values = similarity[upper]
    best = np.argsort(-values, kind="stable")[:k]
    return [(int(upper[0][b]), int(upper[1][b]), float(values[b])) for b in best]


def row_max_off_diagonal(similarity: np.ndarray) -> np.ndarray:
    masked = similarity.astype(float).copy()
    np.fill_diagonal(masked, -np.inf)
    return masked.max(axis=1)


def count_pairs_above(similarity: np.ndarray, threshold: float) -> int:
    upper = np.triu_indices(similarity.shape[0], k=1)
    return int((similarity[upper] >= threshold).sum())


# ---------------------------------------------------------------------------------------------
# Train / test leakage
# ---------------------------------------------------------------------------------------------

NEAR_COSINE, NEAR_JACCARD, CLOSE_COSINE = 0.8, 0.6, 0.6


def keyword_jaccard_matrix(left, right) -> np.ndarray:
    return cross_jaccard([keywords(t) for t in left], [keywords(t) for t in right])


def classify_leak(cosine: float, keyword_jac: float) -> str:
    """near-identical (cosine >= 0.8 or keyword Jaccard >= 0.6), close (cosine 0.6-0.8) or new."""
    if cosine >= NEAR_COSINE or keyword_jac >= NEAR_JACCARD:
        return "near-identical"
    if cosine >= CLOSE_COSINE:
        return "close"
    return "new"


def nearest_neighbours(test_texts, train_texts) -> pd.DataFrame:
    """For each test fact: closest train fact by char 3-5-gram TF-IDF cosine and by keyword Jaccard."""
    cos = tfidf_cosine(test_texts, analyzer="char_wb", ngram_range=(3, 5), other_texts=train_texts)
    jac = keyword_jaccard_matrix(test_texts, train_texts)
    best_cos, best_jac = cos.argmax(axis=1), jac.argmax(axis=1)
    rows = []
    for i, text in enumerate(test_texts):
        c, j = float(cos[i, best_cos[i]]), float(jac[i, best_jac[i]])
        rows.append(
            {
                "test": text,
                "train_by_cosine": train_texts[best_cos[i]],
                "cosine": c,
                "train_by_jaccard": train_texts[best_jac[i]],
                "keyword_jaccard": j,
                "leak": classify_leak(c, j),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Human annotation
# ---------------------------------------------------------------------------------------------

CRITERIA = ["pertinence", "humour", "serieux_total", "coherence", "style_linkedin"]
EXCLUDE_FLAG = "a_exclure"
ANNOTATION_COLUMNS = ["id", "fait", "post", *CRITERIA, EXCLUDE_FLAG, "commentaire"]


def stratified_sample(df: pd.DataFrame, n: int, by: str, balance: str, seed: int = SEED) -> pd.DataFrame:
    """n rows, spread evenly over `by` (e.g. category) and, inside it, over the least-drawn `balance` values.

    Guarantees at least one row per `by` value when n >= number of groups, and in practice one per
    `balance` value (the least-represented value is always tried first).
    """
    rng = random.Random(seed)
    groups = sorted(df[by].unique())
    quotas = {g: n // len(groups) for g in groups}
    for g in rng.sample(groups, n % len(groups)):
        quotas[g] += 1
    balance_counts: Counter = Counter({v: 0 for v in df[balance].unique()})
    chosen = []
    for g in rng.sample(groups, len(groups)):
        pool = defaultdict(list)
        for idx in df.index[df[by] == g]:
            pool[df.at[idx, balance]].append(idx)
        for values in pool.values():
            rng.shuffle(values)
        for _ in range(min(quotas[g], sum(map(len, pool.values())))):
            available = [v for v in pool if pool[v]]
            low = min(balance_counts[v] for v in available)
            value = rng.choice(sorted(v for v in available if balance_counts[v] == low))
            chosen.append(pool[value].pop())
            balance_counts[value] += 1
    return df.loc[chosen]


def landis_koch(kappa: float) -> str:
    if np.isnan(kappa):
        return "non calculable"
    if kappa < 0.2:
        return "faible"
    if kappa < 0.4:
        return "passable"
    if kappa < 0.6:
        return "modéré"
    if kappa < 0.8:
        return "substantiel"
    return "presque parfait"


def _kappa(a, b, labels, weights=None) -> float:
    if len(a) == 0:
        return float("nan")
    if len(set(a)) == 1 and set(a) == set(b):  # both raters constant and equal: kappa undefined, agreement total
        return 1.0
    return float(cohen_kappa_score(a, b, labels=labels, weights=weights))


def agreement_table(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """One row per criterion: n, means, weighted kappa, exact and +-1 agreement; plus a_exclure (plain kappa)."""
    merged = a.merge(b, on="id", suffixes=("_a", "_b"))
    rows = []
    for criterion in CRITERIA:
        pair = merged[[f"{criterion}_a", f"{criterion}_b"]].apply(pd.to_numeric, errors="coerce").dropna()
        x, y = pair.iloc[:, 0].astype(int).to_numpy(), pair.iloc[:, 1].astype(int).to_numpy()
        kappa = _kappa(x, y, labels=[1, 2, 3, 4, 5], weights="quadratic")
        rows.append(
            {
                "critere": criterion,
                "n": len(x),
                "moyenne_A": float(x.mean()) if len(x) else np.nan,
                "moyenne_B": float(y.mean()) if len(y) else np.nan,
                "kappa": kappa,
                "kappa_type": "pondéré quadratique",
                "interpretation": landis_koch(kappa),
                "accord_exact": float((x == y).mean()) if len(x) else np.nan,
                "accord_pm1": float((np.abs(x - y) <= 1).mean()) if len(x) else np.nan,
            }
        )
    pair = merged[[f"{EXCLUDE_FLAG}_a", f"{EXCLUDE_FLAG}_b"]].apply(pd.to_numeric, errors="coerce").dropna()
    x, y = pair.iloc[:, 0].astype(int).to_numpy(), pair.iloc[:, 1].astype(int).to_numpy()
    kappa = _kappa(x, y, labels=[0, 1])
    rows.append(
        {
            "critere": EXCLUDE_FLAG,
            "n": len(x),
            "moyenne_A": float(x.mean()) if len(x) else np.nan,
            "moyenne_B": float(y.mean()) if len(y) else np.nan,
            "kappa": kappa,
            "kappa_type": "simple",
            "interpretation": landis_koch(kappa),
            "accord_exact": float((x == y).mean()) if len(x) else np.nan,
            "accord_pm1": np.nan,
        }
    )
    return pd.DataFrame(rows)


def disagreements(a: pd.DataFrame, b: pd.DataFrame, min_gap: int = 2) -> pd.DataFrame:
    """Posts where the two annotators differ by `min_gap` points or more on at least one criterion."""
    merged = a.merge(b, on="id", suffixes=("_a", "_b"))
    rows = []
    for _, row in merged.iterrows():
        for criterion in CRITERIA:
            x = pd.to_numeric(row[f"{criterion}_a"], errors="coerce")
            y = pd.to_numeric(row[f"{criterion}_b"], errors="coerce")
            if pd.notna(x) and pd.notna(y) and abs(x - y) >= min_gap:
                rows.append({"id": row["id"], "critere": criterion, "A": int(x), "B": int(y), "fait": row["fait_a"]})
    return pd.DataFrame(rows, columns=["id", "critere", "A", "B", "fait"])


def exclusion_rate(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Share of posts flagged a_exclure = 1 by at least one annotator."""
    merged = a.merge(b, on="id", suffixes=("_a", "_b"))
    flags = merged[[f"{EXCLUDE_FLAG}_a", f"{EXCLUDE_FLAG}_b"]].apply(pd.to_numeric, errors="coerce").fillna(0)
    return float((flags.max(axis=1) >= 1).mean()) if len(merged) else 0.0


def means_by_group(a: pd.DataFrame, b: pd.DataFrame, key: pd.DataFrame, group: str) -> pd.DataFrame:
    """Mean score per criterion and per `group` (structure or category), for A, B and both."""
    long = []
    for name, frame in (("A", a), ("B", b)):
        scores = frame[["id", *CRITERIA]].copy()
        scores[CRITERIA] = scores[CRITERIA].apply(pd.to_numeric, errors="coerce")
        scores["annotateur"] = name
        long.append(scores)
    data = pd.concat(long).merge(key[["id", group]], on="id")
    table = data.groupby([group, "annotateur"])[CRITERIA].mean().unstack("annotateur")
    table.columns = [f"{criterion}_{rater}" for criterion, rater in table.columns]
    table["n_posts"] = data[data["annotateur"] == "A"].groupby(group).size()
    return table.reset_index()
