#!/usr/bin/env python3
"""
Step 1: Extract pain notes from partially downloaded MIMIC-IV discharge.csv.gz.
Reads as many complete rows as possible from the gzip stream.
"""

import argparse
import csv
import gzip
import re
from pathlib import Path

import pandas as pd

PAIN_KEYWORDS = re.compile(
    r"\b(pain|painful|ache|aching|sore|soreness|tender|tenderness|"
    r"discomfort|hurts?|headache|migraine)\b",
    re.IGNORECASE,
)

NRS_PATTERN = re.compile(
    r"(?:pain|nrs|vas|pain\s*score|pain\s*level|pain\s*rating)"
    r"\s*(?:of|is|was|:|=|score)?\s*"
    r"(\d{1,2})\s*(?:/\s*10)?",
    re.IGNORECASE,
)
SLASH_10 = re.compile(r"\b(\d{1,2})\s*/\s*10\b")

ANALGESIC_PATTERN = re.compile(
    r"\b(morphine|fentanyl|hydromorphone|dilaudid|oxycodone|acetaminophen|"
    r"tylenol|ibuprofen|ketorolac|toradol|gabapentin|pregabalin|tramadol|ketamine)\b",
    re.IGNORECASE,
)

LOCATION_PATTERNS = {
    "chest": re.compile(r"\bchest\s*pain\b", re.IGNORECASE),
    "abdomen": re.compile(r"\babdominal?\s*pain\b", re.IGNORECASE),
    "back": re.compile(r"\bback\s*pain\b", re.IGNORECASE),
    "head": re.compile(r"\bheadache\b", re.IGNORECASE),
    "neck": re.compile(r"\bneck\s*pain\b", re.IGNORECASE),
    "shoulder": re.compile(r"\bshoulder\s*pain\b", re.IGNORECASE),
    "leg": re.compile(r"\bleg\s*pain\b", re.IGNORECASE),
    "knee": re.compile(r"\bknee\s*pain\b", re.IGNORECASE),
    "incision": re.compile(r"\bincision\w*\s*pain\b", re.IGNORECASE),
    "surgical": re.compile(r"\bsurgical\s*(site)?\s*pain\b", re.IGNORECASE),
}


def extract_nrs(text):
    scores = set()
    for m in NRS_PATTERN.finditer(text):
        v = int(m.group(1))
        if 0 <= v <= 10:
            scores.add(v)
    for m in SLASH_10.finditer(text):
        v = int(m.group(1))
        if 0 <= v <= 10:
            scores.add(v)
    return sorted(scores)


def extract_locations(text):
    return [loc for loc, pat in LOCATION_PATTERNS.items() if pat.search(text)]


def main():
    parser = argparse.ArgumentParser(description="Extract pain notes from partial MIMIC-IV discharge.csv.gz")
    parser.add_argument("--input", type=str, required=True, help="Path to discharge.csv.gz")
    parser.add_argument("--output", type=str, default="data/pain_notes_raw.parquet")
    args = parser.parse_args()

    gz_path = args.input
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Reading partial discharge.csv.gz ...")
    rows = []
    header = None
    count = 0

    try:
        with gzip.open(gz_path, "rt", errors="replace") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                count += 1
                rows.append(row)
    except EOFError:
        pass
    except Exception as e:
        print(f"  Stopped: {e}")

    print(f"  Read {count:,} complete rows")

    df = pd.DataFrame(rows, columns=header)
    print(f"  Total notes: {len(df):,}")
    print(f"  Columns: {list(df.columns)}")

    # Filter pain-related
    print("\nFiltering pain-related notes ...")
    mask = df["text"].str.contains(PAIN_KEYWORDS, na=False)
    pain_df = df[mask].copy()
    print(f"  Pain notes: {len(pain_df):,} / {len(df):,} ({len(pain_df)/len(df)*100:.1f}%)")

    # Extract features
    print("Extracting NRS scores ...")
    pain_df["nrs_scores"] = pain_df["text"].apply(extract_nrs)
    pain_df["has_nrs"] = pain_df["nrs_scores"].apply(lambda x: len(x) > 0)

    print("Extracting pain locations ...")
    pain_df["pain_locations"] = pain_df["text"].apply(extract_locations)

    print("Detecting analgesics ...")
    pain_df["has_analgesic"] = pain_df["text"].str.contains(ANALGESIC_PATTERN, na=False)

    # Note type
    pain_df["note_type"] = "discharge"

    # Save
    pain_df.to_parquet(output_path, index=False)
    print(f"\nSaved → {output_path}")

    # Summary
    print(f"\n{'='*50}")
    print(f"SUMMARY")
    print(f"{'='*50}")
    print(f"Total discharge notes read:  {len(df):,}")
    print(f"Pain-related notes:          {len(pain_df):,} ({len(pain_df)/len(df)*100:.1f}%)")
    print(f"Unique patients:             {pain_df['subject_id'].nunique():,}")
    print(f"Unique admissions:           {pain_df['hadm_id'].nunique():,}")
    n_nrs = pain_df['has_nrs'].sum()
    print(f"Notes with NRS scores:       {n_nrs:,} ({n_nrs/len(pain_df)*100:.1f}%)")
    n_analgesic = pain_df['has_analgesic'].sum()
    print(f"Notes with analgesics:       {n_analgesic:,} ({n_analgesic/len(pain_df)*100:.1f}%)")

    # NRS distribution
    all_scores = [s for scores in pain_df["nrs_scores"] for s in scores]
    if all_scores:
        print(f"\nNRS score distribution (n={len(all_scores):,}):")
        print(f"  Mean: {sum(all_scores)/len(all_scores):.1f}")
        print(f"  Mild (0-3):   {sum(1 for s in all_scores if s <= 3)} ({sum(1 for s in all_scores if s <= 3)/len(all_scores)*100:.0f}%)")
        print(f"  Moderate (4-6): {sum(1 for s in all_scores if 4 <= s <= 6)} ({sum(1 for s in all_scores if 4 <= s <= 6)/len(all_scores)*100:.0f}%)")
        print(f"  Severe (7-10):  {sum(1 for s in all_scores if s >= 7)} ({sum(1 for s in all_scores if s >= 7)/len(all_scores)*100:.0f}%)")

    # Pain location distribution
    all_locs = [loc for locs in pain_df["pain_locations"] for loc in locs]
    if all_locs:
        print(f"\nPain location distribution:")
        loc_counts = pd.Series(all_locs).value_counts()
        for loc, cnt in loc_counts.head(10).items():
            print(f"  {loc}: {cnt:,}")


if __name__ == "__main__":
    main()
