"""Run the 4 dataset quality parts (local, free) and write the results to data/processed/quality/.

Usage: uv run python -m scripts.dataset_quality.run_all [--force-annotation]
The annotation files are only created if they do not exist yet (never overwrites filled-in files).
"""

import argparse

from scripts.dataset_quality import annotation_kit, diversity, leakage, structure
from scripts.dataset_quality.common import OUT_DIR, load_pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force-annotation", action="store_true", help="regenerate the (empty) annotation files")
    args = parser.parse_args()
    df = load_pairs()
    structure.print_summary(structure.run(df))
    print()
    diversity.print_summary(diversity.run(df))
    print()
    leakage.print_summary(leakage.run())
    print()
    exists = (OUT_DIR / "annotation_A.xlsx").exists() or (OUT_DIR / "annotation_B.xlsx").exists()
    if exists and not args.force_annotation:
        print("== Part 4 · Annotation kit == already there, kept (use --force-annotation to regenerate)")
    else:
        annotation_kit.print_summary(annotation_kit.run(force=True))
    print(f"\nResults in {OUT_DIR}")


if __name__ == "__main__":
    main()
