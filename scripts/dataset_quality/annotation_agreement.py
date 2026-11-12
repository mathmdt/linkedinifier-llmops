"""Agreement between the two human annotators (after filling annotation_A.xlsx and annotation_B.xlsx).

Per criterion: quadratic-weighted Cohen's kappa (1-5 scale), exact and +-1 agreement; plain kappa for
a_exclure; Landis & Koch interpretation; mean scores per criterion, structure and category (with
annotation_key.csv); posts with a gap of 2 points or more; share of posts flagged by at least one.

Usage:
    uv run python -m scripts.dataset_quality.annotation_agreement --a annotation_A.xlsx --b annotation_B.xlsx
File names without a folder are looked up in data/processed/quality/.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from scripts.dataset_quality.common import OUT_DIR
from src.dataset_quality import (
    CRITERIA,
    EXCLUDE_FLAG,
    agreement_table,
    disagreements,
    exclusion_rate,
    means_by_group,
)


def resolve(path: str | Path, folder: Path = OUT_DIR) -> Path:
    path = Path(path)
    return path if path.exists() or path.parent != Path(".") else folder / path


def read_annotations(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    missing = {"id", "fait", *CRITERIA, EXCLUDE_FLAG} - set(df.columns)
    if missing:
        sys.exit(f"{path}: missing columns {sorted(missing)}")
    return df


def compute(a: pd.DataFrame, b: pd.DataFrame, key: pd.DataFrame | None) -> dict:
    result = {
        "agreement": agreement_table(a, b),
        "disagreements": disagreements(a, b, min_gap=2),
        "exclusion_rate": exclusion_rate(a, b),
        "n_scored": int(a[CRITERIA].notna().all(axis=1).sum()),
        "n_scored_b": int(b[CRITERIA].notna().all(axis=1).sum()),
    }
    if key is not None:
        for group in ("structure", "category"):
            result[f"by_{group}"] = means_by_group(a, b, key, group)
    return result


def report(result: dict, out_dir: Path | None = None) -> str:
    fmt = lambda df: df.to_string(index=False, float_format=lambda x: f"{x:.2f}")
    lines = [
        f"Posts fully scored: A {result['n_scored']}, B {result['n_scored_b']}",
        "",
        "== Agreement per criterion ==",
        fmt(result["agreement"]),
        "",
        f"Posts flagged a_exclure by at least one annotator: {100 * result['exclusion_rate']:.1f} %",
    ]
    for group in ("structure", "category"):
        if f"by_{group}" in result:
            lines += ["", f"== Mean scores by {group} ==", fmt(result[f"by_{group}"])]
    dis = result["disagreements"]
    lines += ["", f"== Gaps of 2 points or more ({len(dis)}, on {dis['id'].nunique()} posts): discuss them together =="]
    lines += [fmt(dis)] if len(dis) else ["none"]
    text = "\n".join(lines)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        result["agreement"].to_csv(out_dir / "annotation_agreement.csv", index=False)
        dis.to_csv(out_dir / "annotation_disagreements.csv", index=False)
        for group in ("structure", "category"):
            if f"by_{group}" in result:
                result[f"by_{group}"].to_csv(out_dir / f"annotation_means_by_{group}.csv", index=False)
        (out_dir / "annotation_agreement.txt").write_text(text)
    return text


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", required=True, help="annotator A's file (annotation_A.xlsx)")
    parser.add_argument("--b", required=True, help="annotator B's file (annotation_B.xlsx)")
    parser.add_argument("--key", default="annotation_key.csv", help="hidden key (category, structure, mechanism)")
    parser.add_argument("--out-dir", default=str(OUT_DIR), help="where to write the CSV results")
    args = parser.parse_args(argv)
    path_a, path_b = resolve(args.a), resolve(args.b)
    key_path = resolve(args.key, folder=path_a.parent)
    a, b = read_annotations(path_a), read_annotations(path_b)
    key = pd.read_csv(key_path) if key_path.exists() else None
    if key is None:
        print(f"(no {key_path}: means by structure and category skipped)")
    result = compute(a, b, key)
    print(report(result, Path(args.out_dir)))
    return result


if __name__ == "__main__":
    main()
