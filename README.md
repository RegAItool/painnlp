# Characterizing the Pain Assessment-Treatment Documentation Gap in Critical Care

An NLP analysis of 32,003 MIMIC-IV discharge summaries quantifying the multi-dimensional pain assessment and treatment documentation gap in ICU care.

## Overview

This repository contains the code and analysis results for the study:

> **Characterizing the Pain Assessment-Treatment Documentation Gap in Critical Care: An NLP Analysis of 32,003 MIMIC-IV Discharge Summaries**

We developed an automated NLP pipeline to extract nine pain dimensions from 32,003 pain-related discharge summaries in the MIMIC-IV-Note database (14,255 unique patients), revealing a critical disconnect between pain treatment and pain assessment documentation in ICU care.

## Key Findings

- 90.2% of notes documented analgesic interventions, but only 17.2% contained quantitative pain scores (a 73-percentage-point gap)
- 59.1% of treated patients lacked any treatment response documentation
- Patients with documented pain scores were 2.7x more likely to receive opioids and 2.6x more likely to receive multimodal analgesia
- Documentation rates varied 10-fold across nine pain dimensions

## Repository Structure

```
painnlp/
├── scripts/
│   ├── 01_extract_pain_notes.py       # Extract pain notes from MIMIC-IV
│   ├── 01_extract_from_partial.py     # Alternative extractor for partial downloads
│   ├── 03_multidim_extraction.py      # 9-dimension pain extraction pipeline
│   ├── 04_multidim_figures_v2.py      # Generate publication figures
│   ├── 05_run_all.py                  # Master pipeline orchestrator
│   └── 07_association_analysis.py     # Pain documentation and treatment associations
├── output/
│   ├── table1_dataset_stats.csv       # Dataset statistics
│   ├── association_results.csv        # Logistic regression results (OR, 95% CI)
│   └── multidim_rule_stats.json       # Aggregate extraction statistics
├── figures/                           # Publication-ready figures (PDF + PNG)
└── requirements.txt
```

## Requirements

- Python 3.9+
- MIMIC-IV-Note v2.2 access via [PhysioNet](https://physionet.org/content/mimic-iv-note/2.2/)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Full pipeline

```bash
python scripts/05_run_all.py --mimic_path /path/to/mimic-iv-note/
```

### Step-by-step

```bash
# 1. Extract pain-related notes from MIMIC-IV
python scripts/01_extract_pain_notes.py --input /path/to/discharge.csv.gz

# 2. Multi-dimensional pain extraction
python scripts/03_multidim_extraction.py --method rule --input data/pain_notes_raw.parquet

# 3. Association analysis (pain documentation vs treatment behavior)
python scripts/07_association_analysis.py

# 4. Generate figures
python scripts/04_multidim_figures_v2.py
```

## Documentation Gap Results

| Dimension | Documentation Rate | Tier |
|-----------|-------------------|------|
| Intervention | 90.2% | Well-documented |
| Quality | 55.6% | Well-documented |
| Treatment response | 40.9% | Moderate |
| Temporality | 33.6% | Moderate |
| Onset | 20.4% | Moderate |
| Severity (NRS) | 17.2% | Moderate |
| Frequency | 9.5% | Poor |
| Radiation | 8.1% | Poor |

## Association Analysis

| Outcome | OR (95% CI) | P value |
|---------|-------------|---------|
| Opioid use | 2.66 (2.49-2.85) | < .001 |
| Multimodal analgesia | 2.57 (2.42-2.74) | < .001 |
| Treatment response documented | 1.35 (1.27-1.45) | < .001 |

## Data Availability

This study uses the MIMIC-IV-Note database, which is publicly available through [PhysioNet](https://physionet.org/content/mimic-iv-note/2.2/) to credentialed researchers who complete the required training and sign the data use agreement. Raw clinical notes are not included in this repository per the data use agreement.

## License

MIT License
