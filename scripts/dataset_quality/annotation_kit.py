"""Part 4 - Human annotation kit: 80 stratified pairs, two identical Excel files and the hidden key.

The Excel files hide category, structure and mechanism (to avoid biasing the annotators); the key
(annotation_key.csv) keeps them for the analysis. Annotation guide: docs/annotation_guide.md.

Usage: uv run python -m scripts.dataset_quality.annotation_kit [--force]
Then:  uv run python -m scripts.dataset_quality.annotation_agreement --a annotation_A.xlsx --b annotation_B.xlsx
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from scripts.dataset_quality.common import load_pairs, out_path
from src.dataset_quality import ANNOTATION_COLUMNS, CRITERIA, EXCLUDE_FLAG, SEED, stratified_sample

N_SAMPLE = 80
WIDTHS = {"id": 6, "fait": 35, "post": 90, "commentaire": 40}


def build_sample(df: pd.DataFrame, n: int = N_SAMPLE, seed: int = SEED) -> pd.DataFrame:
    sample = stratified_sample(df, n, by="category", balance="structure", seed=seed)
    sample = sample.sample(frac=1, random_state=seed).reset_index().rename(columns={"index": "row"})
    sample.insert(0, "id", range(1, len(sample) + 1))
    return sample


def write_workbook(sample: pd.DataFrame, path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "annotation"
    ws.append(ANNOTATION_COLUMNS)
    for _, row in sample.iterrows():
        ws.append([int(row["id"]), row["input"], row["output"], *[None] * (len(CRITERIA) + 2)])
    header_fill = PatternFill("solid", fgColor="DDE7F0")
    for cell in ws[1]:
        cell.font, cell.fill = Font(bold=True), header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, name in enumerate(ANNOTATION_COLUMNS, start=1):
        letter = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[letter].width = WIDTHS.get(name, 13)
        for cell in ws[letter][1:]:
            cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="left" if name in WIDTHS else "center")
    last = len(sample) + 1
    scores = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Note invalide", error="Note de 1 à 5")
    flag = DataValidation(type="list", formula1='"0,1"', allow_blank=True, showErrorMessage=True,
                          errorTitle="Valeur invalide", error="0 ou 1")
    ws.add_data_validation(scores)
    ws.add_data_validation(flag)
    for i, name in enumerate(ANNOTATION_COLUMNS, start=1):
        letter = ws.cell(row=1, column=i).column_letter
        if name in CRITERIA:
            scores.add(f"{letter}2:{letter}{last}")
        elif name == EXCLUDE_FLAG:
            flag.add(f"{letter}2:{letter}{last}")
    ws.freeze_panes = "D2"
    wb.save(path)


def run(force: bool = False) -> dict:
    paths = {name: out_path(f"annotation_{name}.xlsx") for name in ("A", "B")}
    if not force and any(p.exists() for p in paths.values()):
        sys.exit(f"{paths['A'].parent} already has annotation files: they may be filled in. Use --force to overwrite.")
    sample = build_sample(load_pairs())
    for path in paths.values():
        write_workbook(sample, path)
    key = sample[["id", "category", "structure", "mechanism", "input", "output"]]
    key.to_csv(out_path("annotation_key.csv"), index=False)
    return {
        "n": len(sample),
        "files": [str(p) for p in paths.values()] + [str(out_path("annotation_key.csv"))],
        "by_category": sample["category"].value_counts().to_dict(),
        "by_structure": sample["structure"].value_counts().to_dict(),
        "by_mechanism": sample["mechanism"].value_counts().to_dict(),
    }


def print_summary(r: dict) -> None:
    print("== Part 4 · Annotation kit ==")
    print(f"{r['n']} pairs | categories {min(r['by_category'].values())}-{max(r['by_category'].values())} per value "
          f"({len(r['by_category'])}) | structures {min(r['by_structure'].values())}-{max(r['by_structure'].values())} "
          f"({len(r['by_structure'])}) | mechanisms {min(r['by_mechanism'].values())}-{max(r['by_mechanism'].values())} "
          f"({len(r['by_mechanism'])})")
    for f in r["files"]:
        print(f"   {f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite existing annotation files")
    print_summary(run(parser.parse_args().force))
