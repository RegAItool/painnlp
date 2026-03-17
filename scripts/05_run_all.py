#!/usr/bin/env python3
"""
Master script: run the full pipeline end-to-end.

Usage:
    python scripts/05_run_all.py --mimic_path /path/to/mimic-iv/
    python scripts/05_run_all.py --skip_extract   # if data already extracted
    python scripts/05_run_all.py --figures_only    # regenerate figures only
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], desc: str):
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable] + cmd, cwd=Path(__file__).parent.parent)
    if result.returncode != 0:
        print(f"  FAILED: {desc}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mimic_path", type=str, default=None)
    parser.add_argument("--skip_extract", action="store_true")
    parser.add_argument("--figures_only", action="store_true")
    parser.add_argument("--use_gpt4", action="store_true")
    parser.add_argument("--n_sample", type=int, default=500)
    args = parser.parse_args()

    if args.figures_only:
        run(["scripts/04_generate_figures.py"], "Step 4: Generate figures")
        return

    # Step 1: Extract
    if not args.skip_extract:
        if args.mimic_path is None:
            print("ERROR: --mimic_path required for extraction step")
            print("  Use --skip_extract if data/pain_notes_raw.parquet exists")
            sys.exit(1)
        run(["scripts/01_extract_pain_notes.py", "--mimic_path", args.mimic_path],
            "Step 1: Extract pain notes from MIMIC-IV")

    # Step 2: Annotate
    cmd = ["scripts/02_annotate_sample.py", "--n_sample", str(args.n_sample)]
    if args.use_gpt4:
        cmd.append("--use_gpt4")
    run(cmd, "Step 2: Create annotation sample")

    # Step 3: Train & evaluate
    run(["scripts/03_train_models.py", "--task", "all"],
        "Step 3: Train models & evaluate")

    # Step 4: Figures
    run(["scripts/04_generate_figures.py"],
        "Step 4: Generate figures & tables")

    print("\n" + "="*60)
    print("  PIPELINE COMPLETE")
    print("="*60)
    print("\nOutputs:")
    print("  data/pain_notes_raw.parquet    — extracted notes")
    print("  data/annotation_sample.csv     — annotated sample")
    print("  output/                        — results & tables")
    print("  figures/                       — publication figures")
    print("  models/                        — trained BERT model")


if __name__ == "__main__":
    main()
