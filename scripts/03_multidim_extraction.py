#!/usr/bin/env python3
"""
Multi-dimensional Pain Information Extraction from MIMIC-IV Clinical Notes.

Extracts 9 pain dimensions from discharge summaries:
  1. Severity    — NRS/VAS score (0-10)
  2. Location    — body site(s)
  3. Onset       — acute / chronic / postoperative / unknown
  4. Quality     — sharp / burning / dull / aching / throbbing / cramping / etc.
  5. Temporality — improving / stable / worsening / fluctuating
  6. Radiation   — radiating pattern (e.g., "chest pain radiating to left arm")
  7. Intervention— analgesic(s) administered
  8. Treatment response — improved / unchanged / worsened / not_documented
  9. Frequency   — constant / intermittent / episodic / unknown

Comparison:
  - Rule-based (regex)
  - BioClinicalBERT (per-dimension classifiers)
  - LLM (GPT-4o / open-source, structured JSON extraction)

Usage:
    python scripts/03_multidim_extraction.py --method rule --input data/pain_notes_raw.parquet
    python scripts/03_multidim_extraction.py --method llm --n_sample 200
    python scripts/03_multidim_extraction.py --method all --n_sample 200
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

# =========================================================================
# Dimension definitions
# =========================================================================

PAIN_LOCATIONS = {
    "chest": r"\bchest\s*pain\b",
    "abdomen": r"\b(abdominal?|belly|epigastr\w+|periumbilical)\s*pain\b",
    "back": r"\b(back|lumbar|thoracic|sacral)\s*pain\b",
    "head": r"\b(headache|head\s*pain|cephalgia|migraine)\b",
    "neck": r"\bneck\s*pain\b",
    "shoulder": r"\bshoulder\s*pain\b",
    "leg": r"\b(leg|thigh|calf|lower\s*extremity)\s*pain\b",
    "knee": r"\bknee\s*pain\b",
    "hip": r"\bhip\s*pain\b",
    "arm": r"\b(arm|upper\s*extremity|elbow|wrist)\s*pain\b",
    "flank": r"\bflank\s*pain\b",
    "pelvic": r"\bpelvic\s*pain\b",
    "incisional": r"\b(incision\w*|surgical\s*site|wound)\s*pain\b",
    "joint": r"\b(joint|arthr\w+)\s*pain\b",
}

PAIN_QUALITIES = {
    "sharp": r"\bsharp\s*(pain)?\b",
    "burning": r"\bburning\s*(pain|sensation)?\b",
    "dull": r"\bdull\s*(pain|ache)?\b",
    "aching": r"\b(aching|achy)\b",
    "throbbing": r"\bthrobbing\b",
    "cramping": r"\b(cramping|cramp-like|colicky)\b",
    "stabbing": r"\bstabbing\b",
    "pressure": r"\b(pressure|pressing|squeezing|tightness)\b",
    "shooting": r"\bshooting\b",
    "tingling": r"\b(tingling|pins\s*and\s*needles|paresthesia)\b",
}

ONSET_PATTERNS = {
    "acute": r"\b(acute|sudden|new[\s-]onset|abrupt)\b.*\bpain\b|\bpain\b.*\b(acute|sudden|new[\s-]onset)\b",
    "chronic": r"\b(chronic|longstanding|long[\s-]term|persistent)\b.*\bpain\b|\bpain\b.*\b(chronic|longstanding)\b",
    "postoperative": r"\b(post[\s-]?op\w*|post[\s-]?surg\w*|surgical)\s*pain\b",
}

TEMPORALITY_PATTERNS = {
    "improving": r"\bpain\b.{0,40}\b(improv\w+|better|decreas\w+|reduc\w+|resolv\w+|reliev\w+|subside?d?|abat\w+)\b",
    "worsening": r"\bpain\b.{0,40}\b(worse\w*|increas\w+|escalat\w+|exacerbat\w+|intensif\w+)\b",
    "stable": r"\bpain\b.{0,40}\b(stable|unchanged|persist\w+|continu\w+|constant)\b",
    "fluctuating": r"\bpain\b.{0,40}\b(fluctuat\w+|intermittent|wax\w*\s*and\s*wan\w+|variable)\b",
}

RADIATION_PATTERNS = [
    r"\bpain\b.{0,30}\b(radiat\w+|referr\w+|shoot\w+)\b.{0,30}\b(to|into|down|up)\b\s+(?:the\s+)?(\w+(?:\s+\w+)?)",
    r"\bradiat\w+\s+(?:to|into)\s+(?:the\s+)?(\w+(?:\s+\w+){0,2})",
]

ANALGESICS = {
    "opioid": [
        "morphine", "fentanyl", "hydromorphone", "dilaudid", "oxycodone",
        "oxycontin", "methadone", "meperidine", "demerol", "codeine",
        "tramadol", "hydrocodone", "buprenorphine",
    ],
    "nsaid": [
        "ibuprofen", "ketorolac", "toradol", "naproxen", "celecoxib",
        "meloxicam", "diclofenac", "indomethacin", "aspirin",
    ],
    "acetaminophen": ["acetaminophen", "tylenol", "paracetamol"],
    "neuropathic": ["gabapentin", "pregabalin", "lyrica", "neurontin", "duloxetine", "amitriptyline"],
    "local_anesthetic": ["lidocaine", "bupivacaine", "ropivacaine"],
    "other": ["ketamine", "dexmedetomidine", "muscle relaxant", "cyclobenzaprine"],
}

FREQUENCY_PATTERNS = {
    "constant": r"\b(constant|continuous|all\s*the\s*time|unremitting)\b.*\bpain\b|\bpain\b.*\b(constant|continuous)\b",
    "intermittent": r"\b(intermittent|on\s*and\s*off|comes?\s*and\s*goes?)\b.*\bpain\b|\bpain\b.*\b(intermittent)\b",
    "episodic": r"\b(episod\w+|paroxysm\w+|attack|flare)\b.*\bpain\b|\bpain\b.*\b(episod\w+|flare)\b",
}

RESPONSE_PATTERNS = {
    "improved": r"(pain|discomfort).{0,60}(improv\w+|better|decreas\w+|reduc\w+|resolv\w+|reliev\w+|controlled|tolerable|adequate\w*\s*relief)",
    "unchanged": r"(pain|discomfort).{0,60}(unchanged|no\s*relief|persist\w+|refractor\w+|inadequate\w*\s*relief)",
    "worsened": r"(pain|discomfort).{0,60}(worse\w*|increas\w+|escalat\w+|uncontrolled|breakthrough)",
}


# =========================================================================
# Rule-based extractor
# =========================================================================
class RuleBasedExtractor:
    """Extract all 9 pain dimensions using regex patterns."""

    def extract(self, text):
        result = {
            "severity": self._severity(text),
            "locations": self._locations(text),
            "onset": self._onset(text),
            "qualities": self._qualities(text),
            "temporality": self._temporality(text),
            "radiation": self._radiation(text),
            "interventions": self._interventions(text),
            "treatment_response": self._response(text),
            "frequency": self._frequency(text),
        }
        return result

    def _severity(self, text):
        nrs = re.compile(
            r"(?:pain|nrs|vas|pain\s*score|pain\s*level|pain\s*rating)"
            r"\s*(?:of|is|was|:|=|score)?\s*(\d{1,2})\s*(?:/\s*10)?",
            re.IGNORECASE,
        )
        slash = re.compile(r"\b(\d{1,2})\s*/\s*10\b")
        scores = set()
        for m in nrs.finditer(text):
            v = int(m.group(1))
            if 0 <= v <= 10:
                scores.add(v)
        for m in slash.finditer(text):
            v = int(m.group(1))
            if 0 <= v <= 10:
                scores.add(v)
        if not scores:
            return {"min": None, "max": None, "category": "undocumented"}
        mn, mx = min(scores), max(scores)
        if mx <= 3:
            cat = "mild"
        elif mx <= 6:
            cat = "moderate"
        else:
            cat = "severe"
        return {"min": mn, "max": mx, "category": cat}

    def _locations(self, text):
        found = []
        for loc, pat in PAIN_LOCATIONS.items():
            if re.search(pat, text, re.IGNORECASE):
                found.append(loc)
        return found

    def _onset(self, text):
        for onset_type, pat in ONSET_PATTERNS.items():
            if re.search(pat, text, re.IGNORECASE):
                return onset_type
        return "unknown"

    def _qualities(self, text):
        found = []
        for qual, pat in PAIN_QUALITIES.items():
            if re.search(pat, text, re.IGNORECASE):
                found.append(qual)
        return found

    def _temporality(self, text):
        for temp, pat in TEMPORALITY_PATTERNS.items():
            if re.search(pat, text, re.IGNORECASE):
                return temp
        return "unknown"

    def _radiation(self, text):
        for pat in RADIATION_PATTERNS:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                return m.group(0)[:80]
        return None

    def _interventions(self, text):
        found = {}
        text_lower = text.lower()
        for category, drugs in ANALGESICS.items():
            matched = [d for d in drugs if d in text_lower]
            if matched:
                found[category] = matched
        return found

    def _response(self, text):
        for resp, pat in RESPONSE_PATTERNS.items():
            if re.search(pat, text, re.IGNORECASE):
                return resp
        return "not_documented"

    def _frequency(self, text):
        for freq, pat in FREQUENCY_PATTERNS.items():
            if re.search(pat, text, re.IGNORECASE):
                return freq
        return "unknown"


# =========================================================================
# LLM-based extractor
# =========================================================================
LLM_PROMPT = """You are a clinical NLP system. Extract structured pain information from this ICU discharge summary.

Return ONLY valid JSON with these 9 fields:
{{
  "severity": {{"min": <int 0-10 or null>, "max": <int 0-10 or null>, "category": "<mild|moderate|severe|undocumented>"}},
  "locations": ["<body site>", ...],
  "onset": "<acute|chronic|postoperative|unknown>",
  "qualities": ["<sharp|burning|dull|aching|throbbing|cramping|stabbing|pressure|shooting|tingling>", ...],
  "temporality": "<improving|stable|worsening|fluctuating|unknown>",
  "radiation": "<description or null>",
  "interventions": {{"opioid": ["drug1"], "nsaid": ["drug2"], "acetaminophen": [], "neuropathic": [], "local_anesthetic": [], "other": []}},
  "treatment_response": "<improved|unchanged|worsened|not_documented>",
  "frequency": "<constant|intermittent|episodic|unknown>"
}}

Rules:
- Only extract what is explicitly stated. Do not infer.
- For severity, extract ALL numeric pain scores mentioned (min and max).
- For locations, list ALL body sites where pain is mentioned.
- For interventions, categorize each drug into its class.
- Return empty lists [] if a dimension is not mentioned.
- Return "unknown" or "not_documented" if information is absent.

Clinical note:
---
{text}
---"""


class LLMExtractor:
    """Extract pain dimensions using LLM (Qwen/GPT-4o via OpenAI-compatible API)."""

    def __init__(self, model="qwen-plus", provider="qwen"):
        from openai import OpenAI
        if provider == "qwen":
            self.client = OpenAI(
                api_key=os.environ.get("DASHSCOPE_API_KEY", ""),
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
        elif provider == "openai":
            self.client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY", ""),
            )
        else:
            self.client = OpenAI()
        self.model = model

    def extract(self, text, max_chars=4000):
        # Truncate keeping start and end
        if len(text) > max_chars:
            half = max_chars // 2
            text = text[:half] + "\n...[truncated]...\n" + text[-half:]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": LLM_PROMPT.format(text=text)}],
                temperature=0,
                max_tokens=800,
            )
            raw = response.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            return json.loads(raw)
        except Exception as e:
            print(f"  LLM extraction failed: {e}")
            return None


# =========================================================================
# Evaluation
# =========================================================================
def evaluate_dimension(gold, pred, dim_name):
    """Compare gold vs predicted for a single dimension."""
    n = len(gold)
    if n == 0:
        return {}

    if dim_name in ("onset", "temporality", "treatment_response", "frequency"):
        # Categorical: exact match
        correct = sum(1 for g, p in zip(gold, pred) if g == p)
        return {
            "dimension": dim_name,
            "accuracy": correct / n,
            "n": n,
        }

    elif dim_name in ("locations", "qualities"):
        # Multi-label: precision, recall, F1
        tp = fp = fn = 0
        for g_set, p_set in zip(gold, pred):
            g = set(g_set) if isinstance(g_set, list) else set()
            p = set(p_set) if isinstance(p_set, list) else set()
            tp += len(g & p)
            fp += len(p - g)
            fn += len(g - p)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        return {
            "dimension": dim_name,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "n": n,
        }

    elif dim_name == "severity":
        # Severity category accuracy + MAE for numeric scores
        cat_correct = sum(1 for g, p in zip(gold, pred)
                         if g.get("category") == p.get("category"))
        # MAE on max scores where both are available
        pairs = [(g["max"], p["max"]) for g, p in zip(gold, pred)
                 if g.get("max") is not None and p.get("max") is not None]
        mae = np.mean([abs(a - b) for a, b in pairs]) if pairs else None
        return {
            "dimension": dim_name,
            "category_accuracy": cat_correct / n,
            "mae": mae,
            "n_with_scores": len(pairs),
            "n": n,
        }

    return {}


# =========================================================================
# Main pipeline
# =========================================================================
def run_extraction(df, method="rule", n_sample=None, seed=42):
    """Run extraction on dataframe."""
    if n_sample and n_sample < len(df):
        df = df.sample(n=n_sample, random_state=seed).reset_index(drop=True)

    print(f"\nExtracting {len(df):,} notes with method: {method}")

    if method == "rule":
        extractor = RuleBasedExtractor()
        results = []
        for i, row in df.iterrows():
            if (i + 1) % 1000 == 0:
                print(f"  {i+1}/{len(df)} ...")
            results.append(extractor.extract(row["text"]))

    elif method == "llm":
        extractor = LLMExtractor()
        results = []
        for i, row in df.iterrows():
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(df)} ...")
            result = extractor.extract(row["text"])
            results.append(result)
            time.sleep(0.5)  # rate limiting

    else:
        raise ValueError(f"Unknown method: {method}")

    return results


def aggregate_stats(results):
    """Compute population-level statistics from extraction results."""
    n = len(results)
    stats = {}

    # Severity
    cats = [r["severity"]["category"] for r in results]
    stats["severity_distribution"] = pd.Series(cats).value_counts().to_dict()
    scores = [r["severity"]["max"] for r in results if r["severity"]["max"] is not None]
    stats["severity_mean"] = np.mean(scores) if scores else None
    stats["severity_documented_pct"] = len(scores) / n * 100

    # Locations
    all_locs = [loc for r in results for loc in r["locations"]]
    stats["location_distribution"] = pd.Series(all_locs).value_counts().head(15).to_dict()
    stats["avg_locations_per_note"] = np.mean([len(r["locations"]) for r in results])

    # Onset
    onsets = [r["onset"] for r in results]
    stats["onset_distribution"] = pd.Series(onsets).value_counts().to_dict()

    # Qualities
    all_quals = [q for r in results for q in r["qualities"]]
    stats["quality_distribution"] = pd.Series(all_quals).value_counts().to_dict()
    stats["quality_documented_pct"] = sum(1 for r in results if len(r["qualities"]) > 0) / n * 100

    # Temporality
    temps = [r["temporality"] for r in results]
    stats["temporality_distribution"] = pd.Series(temps).value_counts().to_dict()

    # Radiation
    stats["radiation_documented_pct"] = sum(1 for r in results if r["radiation"]) / n * 100

    # Interventions
    drug_classes = {}
    for r in results:
        for cls, drugs in r["interventions"].items():
            if drugs:
                drug_classes[cls] = drug_classes.get(cls, 0) + 1
    stats["intervention_classes"] = drug_classes
    stats["any_intervention_pct"] = sum(1 for r in results if any(r["interventions"].values())) / n * 100

    # Treatment response
    resps = [r["treatment_response"] for r in results]
    stats["response_distribution"] = pd.Series(resps).value_counts().to_dict()

    # Frequency
    freqs = [r["frequency"] for r in results]
    stats["frequency_distribution"] = pd.Series(freqs).value_counts().to_dict()

    return stats


def print_stats(stats):
    """Pretty-print population statistics."""
    print(f"\n{'='*60}")
    print("MULTI-DIMENSIONAL PAIN PROFILE (Population Level)")
    print(f"{'='*60}")

    print(f"\n1. SEVERITY")
    print(f"   Documented: {stats['severity_documented_pct']:.1f}%")
    if stats['severity_mean']:
        print(f"   Mean NRS: {stats['severity_mean']:.1f}")
    for k, v in stats["severity_distribution"].items():
        print(f"   {k}: {v}")

    print(f"\n2. LOCATION (avg {stats['avg_locations_per_note']:.1f} per note)")
    for k, v in stats["location_distribution"].items():
        print(f"   {k}: {v}")

    print(f"\n3. ONSET")
    for k, v in stats["onset_distribution"].items():
        print(f"   {k}: {v}")

    print(f"\n4. QUALITY (documented in {stats['quality_documented_pct']:.1f}% of notes)")
    for k, v in stats["quality_distribution"].items():
        print(f"   {k}: {v}")

    print(f"\n5. TEMPORALITY")
    for k, v in stats["temporality_distribution"].items():
        print(f"   {k}: {v}")

    print(f"\n6. RADIATION (documented in {stats['radiation_documented_pct']:.1f}% of notes)")

    print(f"\n7. INTERVENTIONS (any: {stats['any_intervention_pct']:.1f}%)")
    for k, v in stats["intervention_classes"].items():
        print(f"   {k}: {v}")

    print(f"\n8. TREATMENT RESPONSE")
    for k, v in stats["response_distribution"].items():
        print(f"   {k}: {v}")

    print(f"\n9. FREQUENCY")
    for k, v in stats["frequency_distribution"].items():
        print(f"   {k}: {v}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/pain_notes_raw.parquet")
    parser.add_argument("--method", choices=["rule", "llm", "all"], default="rule")
    parser.add_argument("--n_sample", type=int, default=None,
                        help="Sample size (default: all for rule, 200 for llm)")
    parser.add_argument("--output_dir", default="output")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    print(f"Loaded {len(df):,} pain notes")

    methods = ["rule", "llm"] if args.method == "all" else [args.method]

    for method in methods:
        n = args.n_sample
        if n is None:
            n = len(df) if method == "rule" else 200

        results = run_extraction(df, method=method, n_sample=n)

        # Filter out None results (LLM failures)
        valid = [r for r in results if r is not None]
        print(f"  Valid extractions: {len(valid)}/{len(results)}")

        # Save raw results
        results_path = output_dir / f"multidim_{method}_results.json"
        with open(results_path, "w") as f:
            json.dump(valid, f, indent=2, default=str)
        print(f"  Saved → {results_path}")

        # Aggregate statistics
        stats = aggregate_stats(valid)
        print_stats(stats)

        # Save stats
        stats_path = output_dir / f"multidim_{method}_stats.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2, default=str)

    # If both methods, compare
    if len(methods) == 2:
        print(f"\n{'='*60}")
        print("COMPARISON: Rule-based vs LLM")
        print(f"{'='*60}")
        # Load both results
        rule_results = json.loads((output_dir / "multidim_rule_results.json").read_text())
        llm_results = json.loads((output_dir / "multidim_llm_results.json").read_text())
        # Use LLM as gold standard, evaluate rule-based against it
        n_compare = min(len(rule_results), len(llm_results))
        print(f"  Comparing {n_compare} notes")
        for dim in ["severity", "locations", "onset", "qualities", "temporality",
                     "treatment_response", "frequency"]:
            gold = [r[dim] for r in llm_results[:n_compare]]
            pred = [r[dim] for r in rule_results[:n_compare]]
            metrics = evaluate_dimension(gold, pred, dim)
            if metrics:
                print(f"\n  {dim}: {metrics}")


if __name__ == "__main__":
    main()
