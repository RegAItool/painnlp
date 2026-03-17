#!/usr/bin/env python3
"""
Step 1: Extract pain-related notes from MIMIC-IV.

Usage:
    python scripts/01_extract_pain_notes.py --mimic_path /path/to/mimic-iv/

Requires: MIMIC-IV downloaded via PhysioNet (credentialed access).
Outputs:  data/pain_notes_raw.parquet
"""

import argparse
import re
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Pain-related keywords / patterns
# ---------------------------------------------------------------------------
PAIN_KEYWORDS = [
    # Pain terms
    r"\bpain\b", r"\bpainful\b", r"\bache\b", r"\baching\b",
    r"\bsore\b", r"\bsoreness\b", r"\btender\b", r"\btenderness\b",
    r"\bdiscomfort\b", r"\bhurts?\b",
    # Pain scales
    r"\bnrs\b", r"\bvas\b", r"\bpain\s*score\b", r"\bpain\s*scale\b",
    r"\bpain\s*level\b", r"\bpain\s*rating\b",
    r"\b\d{1,2}\s*/\s*10\b",  # e.g. "7/10"
    # Pain locations (common ICU)
    r"\bchest\s*pain\b", r"\babdominal\s*pain\b", r"\bback\s*pain\b",
    r"\bheadache\b", r"\bmigraine\b",
    # Analgesics
    r"\bmorphine\b", r"\bfentanyl\b", r"\bhydromorphone\b", r"\bdilaudid\b",
    r"\boxycodone\b", r"\bacetaminophen\b", r"\btylenol\b", r"\bibuprofen\b",
    r"\bketorolac\b", r"\btoradol\b", r"\bgabapentin\b", r"\bpregabalin\b",
    r"\btramadol\b", r"\bketamine\b",
]

PAIN_PATTERN = re.compile("|".join(PAIN_KEYWORDS), re.IGNORECASE)

# NRS / VAS numeric extraction:  "pain 7/10", "NRS 8", "pain score: 6"
NRS_PATTERN = re.compile(
    r"(?:pain|nrs|vas|pain\s*score|pain\s*level|pain\s*rating)"
    r"\s*(?:of|is|was|:|=|score)?\s*"
    r"(\d{1,2})\s*(?:/\s*10)?",
    re.IGNORECASE,
)

SLASH_10_PATTERN = re.compile(r"\b(\d{1,2})\s*/\s*10\b")


def extract_nrs_scores(text: str) -> list[int]:
    """Extract all numeric pain scores (0-10) from text."""
    scores = set()
    for m in NRS_PATTERN.finditer(text):
        val = int(m.group(1))
        if 0 <= val <= 10:
            scores.add(val)
    for m in SLASH_10_PATTERN.finditer(text):
        val = int(m.group(1))
        if 0 <= val <= 10:
            scores.add(val)
    return sorted(scores)


def load_notes(mimic_path: Path) -> pd.DataFrame:
    """Load MIMIC-IV discharge and nursing notes."""
    note_dir = mimic_path / "note"
    discharge_path = note_dir / "discharge.csv.gz"
    radiology_path = note_dir / "radiology.csv.gz"

    dfs = []

    # Discharge summaries
    if discharge_path.exists():
        print(f"Loading {discharge_path} ...")
        df = pd.read_csv(discharge_path, usecols=["note_id", "subject_id", "hadm_id", "text"])
        df["note_type"] = "discharge"
        dfs.append(df)
        print(f"  → {len(df):,} discharge notes")

    # Also check for note.csv.gz (MIMIC-IV v3.x layout)
    note_csv = note_dir / "note.csv.gz"
    if note_csv.exists():
        print(f"Loading {note_csv} ...")
        df = pd.read_csv(note_csv)
        if "category" in df.columns:
            # Keep nursing and physician notes
            keep = df["category"].str.lower().str.contains(
                "nursing|physician|general|pain|progress", na=False
            )
            df = df[keep].copy()
        df["note_type"] = df.get("category", "unknown")
        if "text" not in df.columns and "note_text" in df.columns:
            df = df.rename(columns={"note_text": "text"})
        dfs.append(df)
        print(f"  → {len(df):,} clinical notes")

    if not dfs:
        raise FileNotFoundError(
            f"No note files found in {note_dir}. "
            "Check your MIMIC-IV path and ensure notes module is downloaded."
        )

    return pd.concat(dfs, ignore_index=True)


def filter_pain_notes(df: pd.DataFrame) -> pd.DataFrame:
    """Filter notes containing pain-related content."""
    print("Filtering for pain-related notes ...")
    mask = df["text"].str.contains(PAIN_PATTERN, na=False)
    pain_df = df[mask].copy()
    print(f"  → {len(pain_df):,} / {len(df):,} notes contain pain mentions "
          f"({len(pain_df)/len(df)*100:.1f}%)")

    # Extract NRS scores
    pain_df["nrs_scores"] = pain_df["text"].apply(extract_nrs_scores)
    pain_df["has_nrs"] = pain_df["nrs_scores"].apply(lambda x: len(x) > 0)
    n_nrs = pain_df["has_nrs"].sum()
    print(f"  → {n_nrs:,} notes have extractable NRS scores ({n_nrs/len(pain_df)*100:.1f}%)")

    return pain_df


def main():
    parser = argparse.ArgumentParser(description="Extract pain notes from MIMIC-IV")
    parser.add_argument("--mimic_path", type=str, required=True,
                        help="Path to MIMIC-IV root directory")
    parser.add_argument("--output", type=str, default="data/pain_notes_raw.parquet")
    args = parser.parse_args()

    mimic_path = Path(args.mimic_path)
    output_path = Path(args.output)

    # Load
    notes_df = load_notes(mimic_path)

    # Filter
    pain_df = filter_pain_notes(notes_df)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pain_df.to_parquet(output_path, index=False)
    print(f"\nSaved {len(pain_df):,} pain notes → {output_path}")

    # Quick stats
    print("\n--- Summary ---")
    print(f"Unique patients: {pain_df['subject_id'].nunique():,}")
    print(f"Unique admissions: {pain_df['hadm_id'].nunique():,}")
    print(f"Note types: {pain_df['note_type'].value_counts().to_dict()}")
    if "has_nrs" in pain_df.columns:
        nrs_notes = pain_df[pain_df["has_nrs"]]
        all_scores = [s for scores in nrs_notes["nrs_scores"] for s in scores]
        if all_scores:
            print(f"NRS score distribution (n={len(all_scores)}):")
            print(f"  Mean: {sum(all_scores)/len(all_scores):.1f}")
            print(f"  Range: {min(all_scores)}-{max(all_scores)}")


if __name__ == "__main__":
    main()
