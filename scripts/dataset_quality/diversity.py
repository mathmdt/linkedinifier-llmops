"""Part 2 - Diversity of the posts (computed on the body, without the final hashtag block).

Openings, endings, verbal tics (3-5-grams by document frequency), hashtags and emojis, distinct-n
(compared with the v1 real posts on a length-matched sample of the same size), near-duplicates
between posts and between facts (5-gram Jaccard and word TF-IDF cosine).

Usage: uv run python -m scripts.dataset_quality.diversity
"""

from collections import Counter

import re

import numpy as np
import pandas as pd

from scripts.dataset_quality.common import V1_PAIRS_PATH, load_pairs, out_path, pct, save_json, short
from src.absurd_generation import opening_key
from src.dataset_quality import (
    SEED,
    count_pairs_above,
    distinct_n,
    document_frequency,
    emojis,
    ending_type,
    hashtags,
    last_sentence,
    length_matched_sample,
    normalize_for_dedup,
    pairwise_jaccard,
    percentile_summary,
    post_body,
    row_max_off_diagonal,
    shingles,
    starts_with_time,
    tfidf_cosine,
    tic_ngrams,
    tokens,
    top_pairs,
)

JACCARD_THRESHOLD, COSINE_THRESHOLD = 0.5, 0.8
TIC_ALERT = 0.05


def near_duplicates(texts: list[str], name: str, k: int = 15) -> dict:
    jac = pairwise_jaccard([shingles(t, 5) for t in texts])
    cos = tfidf_cosine(texts, analyzer="word")
    result = {}
    for label, sim, threshold in (("jaccard_5gram", jac, JACCARD_THRESHOLD), ("tfidf_cosine", cos, COSINE_THRESHOLD)):
        maxima = row_max_off_diagonal(sim)
        pairs = top_pairs(sim, k)
        result[label] = {
            "threshold": threshold,
            "max_per_item": percentile_summary(maxima),
            "pairs_above_threshold": count_pairs_above(sim, threshold),
            "items_with_a_pair_above": int((maxima >= threshold).sum()),
            "top_pairs": [
                {"i": i, "j": j, "similarity": s, "other_measure": float((cos if label.startswith("jac") else jac)[i, j]),
                 "text_i": texts[i], "text_j": texts[j]}
                for i, j, s in pairs
            ],
        }
        pd.DataFrame(result[label]["top_pairs"]).to_csv(out_path(f"diversity_near_duplicates_{name}_{label}.csv"), index=False)
    return result


def run(df: pd.DataFrame | None = None) -> dict:
    df = load_pairs() if df is None else df
    facts = df["input"].astype(str).tolist()
    posts = df["output"].astype(str).tolist()
    bodies = [post_body(p) for p in posts]
    n = len(bodies)

    openings = document_frequency([[opening_key(b)] for b in bodies], top=15)
    templated = document_frequency([[re.sub(r"\d+", "N", opening_key(b))] for b in bodies], top=10)
    times = [m for b in bodies for m in re.findall(r"\b\d{1,2}:(\d{2})\b", b)]
    decimals = [m for b in bodies for m in re.findall(r"\b\d+\.(\d)\d*\s?%", b)]
    endings = Counter(ending_type(b) for b in bodies)
    last = document_frequency([[" ".join(tokens(last_sentence(b), numbers=True))] for b in bodies], top=10)
    tics = tic_ngrams(facts, bodies, top=30)
    tags = document_frequency([[t.lower() for t in hashtags(p)] for p in posts], top=20)
    emo = document_frequency([emojis(b) for b in bodies], top=20)

    body_tokens = [tokens(b) for b in bodies]
    distinct = {f"distinct_{k}": distinct_n(body_tokens, k) for k in (1, 2, 3)}
    v1 = None
    if V1_PAIRS_PATH.exists():
        v1_posts = pd.read_csv(V1_PAIRS_PATH)["output"].dropna().astype(str).tolist()
        v1_tokens = [tokens(post_body(p)) for p in v1_posts]
        idx = length_matched_sample([len(t) for t in body_tokens], [len(t) for t in v1_tokens], n, seed=SEED)
        sample = [v1_tokens[i] for i in idx]
        v1 = {
            "n_available": len(v1_posts),
            "n_sample": len(sample),
            "words_v2": percentile_summary([len(t) for t in body_tokens]),
            "words_v1_sample": percentile_summary([len(t) for t in sample]),
            **{f"distinct_{k}": distinct_n(sample, k) for k in (1, 2, 3)},
        }

    results = {
        "n_posts": n,
        "openings_top15": openings,
        "openings_templated_top10": templated,
        "time_opening_share": float(np.mean([starts_with_time(b) for b in bodies])),
        "clock_time_share": float(np.mean([bool(re.search(r"\b\d{1,2}:\d{2}\b", b)) for b in bodies])),
        "clock_minutes_top5": [(m, c / len(times)) for m, c in Counter(times).most_common(5)],
        "n_clock_times": len(times),
        "percent_decimals_top3": [(d, c / max(len(decimals), 1)) for d, c in Counter(decimals).most_common(3)],
        "n_decimal_percents": len(decimals),
        "distinct_openings": len({opening_key(b) for b in bodies}),
        "endings": {k: v / n for k, v in endings.items()},
        # definition used by generate_absurd_dataset.py (docs/01b): body ends exactly with ? or 👇
        "question_strict_share": float(np.mean([b.endswith(("?", "? 👇", "👇")) for b in bodies])),
        "last_sentences_top10": last,
        "distinct_last_sentences": len({normalize_for_dedup(last_sentence(b)) for b in bodies}),
        "tics_top30": tics,
        "tics_above_5pct": [(g, s) for g, s in tics if s > TIC_ALERT],
        "hashtags_top20": tags,
        "distinct_hashtags": len({t.lower() for p in posts for t in hashtags(p)}),
        "emojis_top20": emo,
        "distinct": distinct,
        "distinct_v1": v1,
        "near_duplicates_posts": near_duplicates(bodies, "posts"),
        "near_duplicates_facts": near_duplicates(facts, "facts"),
    }
    save_json("diversity.json", results)
    pd.DataFrame(tics, columns=["ngram", "doc_share"]).to_csv(out_path("diversity_tics.csv"), index=False)
    return results


def print_summary(r: dict) -> None:
    print("== Part 2 · Diversity ==")
    print(f"distinct openings: {r['distinct_openings']}/{r['n_posts']} | top: " +
          ", ".join(f"'{o}' {pct(s)}" for o, s in r["openings_top15"][:5]))
    print("templated openings: " + ", ".join(f"'{o}' {pct(s)}" for o, s in r["openings_templated_top10"][:5]))
    print(f"opening with a clock time: {pct(r['time_opening_share'])} | clock time anywhere: {pct(r['clock_time_share'])}")
    print(f"minutes of {r['n_clock_times']} clock times: " + ", ".join(f":{m} {pct(s)}" for m, s in r["clock_minutes_top5"]))
    print(f"decimals of {r['n_decimal_percents']} x.y %: " + ", ".join(f".{d} {pct(s)}" for d, s in r["percent_decimals_top3"]))
    print("endings: " + ", ".join(f"{k} {pct(v)}" for k, v in r["endings"].items())
          + f" | strict ?/👇 (docs/01b definition): {pct(r['question_strict_share'])}")
    print("last sentences: " + " | ".join(f"'{s}' {pct(v)}" for s, v in r["last_sentences_top10"][:3]))
    print("tics: " + " | ".join(f"'{g}' {pct(s)}" for g, s in r["tics_top30"][:10]))
    print(f"tics > 5 %: {len(r['tics_above_5pct'])}")
    print("hashtags: " + ", ".join(f"{t} {pct(s)}" for t, s in r["hashtags_top20"][:8]))
    print("emojis: " + " ".join(f"{e} {pct(s, 0)}" for e, s in r["emojis_top20"][:10]))
    d = r["distinct"]
    print("distinct v2: " + ", ".join(f"d{k[-1]} {v['corpus']:.3f} (post {v['per_post']:.3f})" for k, v in d.items()))
    if r["distinct_v1"]:
        d = r["distinct_v1"]
        print("distinct v1: " + ", ".join(f"d{k} {d[f'distinct_{k}']['corpus']:.3f} (post {d[f'distinct_{k}']['per_post']:.3f})" for k in (1, 2, 3)))
        print(f"  words v2 mean {r['distinct_v1']['words_v2']['mean']:.0f} | v1 sample mean {r['distinct_v1']['words_v1_sample']['mean']:.0f}")
    for kind in ("posts", "facts"):
        for label, x in r[f"near_duplicates_{kind}"].items():
            m = x["max_per_item"]
            print(f"{kind} {label}: max/item mean {m['mean']:.3f} p95 {m['p95']:.3f} max {m['max']:.3f} | "
                  f"pairs >= {x['threshold']}: {x['pairs_above_threshold']}")
            for p in x["top_pairs"][:2]:
                print(f"   {p['similarity']:.3f} | {short(p['text_i'], 90)} || {short(p['text_j'], 90)}")


if __name__ == "__main__":
    print_summary(run())
