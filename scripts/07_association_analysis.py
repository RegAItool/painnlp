#!/usr/bin/env python3
"""
Association analysis: pain documentation → analgesic behavior.

Q1: Is pain score documentation associated with opioid use?
Q2: Is pain score documentation associated with multimodal analgesia?
Q3: Is severe pain more likely to be documented (documentation bias)?

Output: output/association_results.csv
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ── Load data ──
df = pd.read_parquet("data/pain_notes_raw.parquet")
stats_path = Path("output/multidim_rule_results.json")
print(f"Loaded {len(df):,} notes")

# ── Extract variables from text ──
# Pain score documented (binary)
NRS_PAT = re.compile(
    r"(?:pain|nrs|vas|pain\s*score|pain\s*level|pain\s*rating)"
    r"\s*(?:of|is|was|:|=|score)?\s*(\d{1,2})\s*(?:/\s*10)?",
    re.IGNORECASE,
)
SLASH_PAT = re.compile(r"\b(\d{1,2})\s*/\s*10\b")

def extract_nrs(text):
    scores = set()
    for m in NRS_PAT.finditer(text):
        v = int(m.group(1))
        if 0 <= v <= 10:
            scores.add(v)
    for m in SLASH_PAT.finditer(text):
        v = int(m.group(1))
        if 0 <= v <= 10:
            scores.add(v)
    return max(scores) if scores else None

df["nrs_max"] = df["text"].apply(extract_nrs)
df["has_pain_score"] = df["nrs_max"].notna().astype(int)
df["severe_pain"] = (df["nrs_max"] >= 7).astype(int) if df["nrs_max"].notna().any() else 0

# Drug classes
OPIOIDS = re.compile(
    r"\b(morphine|fentanyl|hydromorphone|dilaudid|oxycodone|oxycontin|"
    r"methadone|meperidine|demerol|codeine|tramadol|hydrocodone|buprenorphine)\b",
    re.IGNORECASE,
)
NSAIDS = re.compile(
    r"\b(ibuprofen|ketorolac|toradol|naproxen|celecoxib|meloxicam|diclofenac|indomethacin)\b",
    re.IGNORECASE,
)
ACETA = re.compile(r"\b(acetaminophen|tylenol|paracetamol)\b", re.IGNORECASE)
NEURO = re.compile(r"\b(gabapentin|pregabalin|lyrica|neurontin)\b", re.IGNORECASE)

df["has_opioid"] = df["text"].str.contains(OPIOIDS).astype(int)
df["has_nsaid"] = df["text"].str.contains(NSAIDS).astype(int)
df["has_aceta"] = df["text"].str.contains(ACETA).astype(int)
df["has_neuro"] = df["text"].str.contains(NEURO).astype(int)
df["n_drug_classes"] = df["has_opioid"] + df["has_nsaid"] + df["has_aceta"] + df["has_neuro"]
df["multimodal"] = (df["n_drug_classes"] >= 2).astype(int)

# Treatment response
RESP_IMPROVED = re.compile(
    r"\bpain\b.{0,40}\b(improv\w+|better|decreas\w+|reduc\w+|resolv\w+|reliev\w+)\b",
    re.IGNORECASE,
)
df["response_documented"] = df["text"].str.contains(RESP_IMPROVED).astype(int)

print(f"\nVariable distributions:")
print(f"  has_pain_score: {df['has_pain_score'].sum():,} ({df['has_pain_score'].mean()*100:.1f}%)")
print(f"  has_opioid:     {df['has_opioid'].sum():,} ({df['has_opioid'].mean()*100:.1f}%)")
print(f"  multimodal:     {df['multimodal'].sum():,} ({df['multimodal'].mean()*100:.1f}%)")
print(f"  severe_pain:    {df['severe_pain'].sum():,}")

# ── Logistic regressions ──
try:
    import statsmodels.api as sm
    from scipy.stats import chi2_contingency

    results = []

    # Q1: Pain score → opioid use
    X = sm.add_constant(df[["has_pain_score"]])
    y = df["has_opioid"]
    model = sm.Logit(y, X).fit(disp=0)
    or1 = np.exp(model.params["has_pain_score"])
    ci1 = np.exp(model.conf_int().loc["has_pain_score"])
    p1 = model.pvalues["has_pain_score"]
    results.append({
        "outcome": "Opioid use",
        "predictor": "Pain score documented",
        "OR": f"{or1:.2f}",
        "CI_95": f"{ci1[0]:.2f}-{ci1[1]:.2f}",
        "p": f"{p1:.1e}" if p1 < 0.001 else f"{p1:.3f}",
    })
    print(f"\nQ1: Pain score → Opioid: OR={or1:.2f} ({ci1[0]:.2f}-{ci1[1]:.2f}), p={p1:.1e}")

    # Q2: Pain score → multimodal analgesia
    X = sm.add_constant(df[["has_pain_score"]])
    y = df["multimodal"]
    model = sm.Logit(y, X).fit(disp=0)
    or2 = np.exp(model.params["has_pain_score"])
    ci2 = np.exp(model.conf_int().loc["has_pain_score"])
    p2 = model.pvalues["has_pain_score"]
    results.append({
        "outcome": "Multimodal analgesia",
        "predictor": "Pain score documented",
        "OR": f"{or2:.2f}",
        "CI_95": f"{ci2[0]:.2f}-{ci2[1]:.2f}",
        "p": f"{p2:.1e}" if p2 < 0.001 else f"{p2:.3f}",
    })
    print(f"Q2: Pain score → Multimodal: OR={or2:.2f} ({ci2[0]:.2f}-{ci2[1]:.2f}), p={p2:.1e}")

    # Q3: Pain score → treatment response documented
    X = sm.add_constant(df[["has_pain_score"]])
    y = df["response_documented"]
    model = sm.Logit(y, X).fit(disp=0)
    or3 = np.exp(model.params["has_pain_score"])
    ci3 = np.exp(model.conf_int().loc["has_pain_score"])
    p3 = model.pvalues["has_pain_score"]
    results.append({
        "outcome": "Treatment response documented",
        "predictor": "Pain score documented",
        "OR": f"{or3:.2f}",
        "CI_95": f"{ci3[0]:.2f}-{ci3[1]:.2f}",
        "p": f"{p3:.1e}" if p3 < 0.001 else f"{p3:.3f}",
    })
    print(f"Q3: Pain score → Response doc: OR={or3:.2f} ({ci3[0]:.2f}-{ci3[1]:.2f}), p={p3:.1e}")

    # Q4: Documentation bias — severe pain more likely to be scored?
    # Among notes WITH any analgesic, is having a score associated with severity?
    scored = df[df["has_pain_score"] == 1]
    if len(scored) > 0:
        n_severe = scored["severe_pain"].sum()
        pct_severe = scored["severe_pain"].mean() * 100
        results.append({
            "outcome": "Documentation bias",
            "predictor": "Among scored notes: severe pain",
            "OR": f"{pct_severe:.1f}%",
            "CI_95": f"n={n_severe}/{len(scored)}",
            "p": "descriptive",
        })
        print(f"Q4: Among scored notes, {pct_severe:.1f}% had severe pain (n={n_severe}/{len(scored)})")

    res_df = pd.DataFrame(results)
    res_df.to_csv("output/association_results.csv", index=False)
    print(f"\nSaved → output/association_results.csv")
    print(res_df.to_string(index=False))

except ImportError:
    print("statsmodels not available, skipping logistic regression")
