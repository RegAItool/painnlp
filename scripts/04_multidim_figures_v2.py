#!/usr/bin/env python3
"""
Generate publication-quality figures for both MIMIC Pain NLP papers.

Paper 1 (Heliyon): NLP method comparison
  - Fig 1: Study flowchart
  - Fig 2: Documentation gaps (9 dimensions)
  - Fig 3: Method comparison (Rule vs LLM)
  - Fig 4: Inter-method agreement

Paper 2 (JMIR): Pain assessment-treatment disconnect
  - Fig 1: Assessment-treatment disconnect
  - Fig 2: Pain profiles (severity, location, quality)
  - Fig 3: Drug class distribution

Usage:
    python scripts/04_multidim_figures_v2.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd

# ── Professional academic color palette (muted) ──────────────────────
# Inspired by Lancet/NEJM palettes
PAL = {
    "blue":      "#2166AC",
    "blue_l":    "#92C5DE",
    "red":       "#B2182B",
    "red_l":     "#F4A582",
    "green":     "#1B7837",
    "green_l":   "#A6DBA0",
    "orange":    "#E08214",
    "orange_l":  "#FDB863",
    "purple":    "#7B3294",
    "purple_l":  "#C2A5CF",
    "gray":      "#636363",
    "gray_l":    "#BDBDBD",
    "gray_vl":   "#E0E0E0",
    "bg":        "#FAFAFA",
}

# Tier colors (muted)
TIER_GOOD   = "#4393C3"   # muted blue
TIER_MOD    = "#F4A582"   # muted peach
TIER_POOR   = "#D6604D"   # muted brick

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
})

BASE = Path(__file__).resolve().parent.parent
FIG_DIR = BASE / "figures"
OUT_DIR = BASE / "output"
PAPER1_DIR = BASE / "overleaf_paper1" / "overleaf_paper1"
PAPER2_DIR = BASE / "overleaf_paper2" / "overleaf_paper2"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_stats():
    path = OUT_DIR / "multidim_rule_stats.json"
    return json.loads(path.read_text()) if path.exists() else None


def load_comparison():
    path = OUT_DIR / "method_comparison.csv"
    return pd.read_csv(path) if path.exists() else None


def load_agreement():
    path = OUT_DIR / "agreement_analysis.csv"
    return pd.read_csv(path) if path.exists() else None


def save(fig, name, close=True):
    """Save to figures/ and both overleaf directories."""
    for d in (FIG_DIR, PAPER1_DIR, PAPER2_DIR):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.pdf")
        fig.savefig(d / f"{name}.png")
    if close:
        plt.close(fig)
    print(f"  {name} saved")


# =====================================================================
#  Paper 1 — Figures
# =====================================================================

def p1_fig1_flowchart():
    """Study flow diagram — clean, muted."""
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis("off")

    # Box definitions: (x, y, text, color, w, h)
    boxes = [
        (5, 13,   "MIMIC-IV-Note v2.2\nDischarge Summaries\nN = 331,794",
         "#DEEBF7", 3.6, 1.3),
        (5, 11,   "Pain-related Notes\n(keyword filtering)\nn = 32,003 (9.6%)",
         "#C6DBEF", 3.6, 1.3),
        (5, 9,    "9-Dimension Pain\nInformation Extraction",
         "#9ECAE1", 3.6, 1.0),
        (2.5, 7,  "Rule-based\n(Regex)\nn = 32,003",
         "#FEE6CE", 2.4, 1.0),
        (5, 7,    "BioClinicalBERT\n(Fine-tuned)\nn = 1,000",
         "#D9F0D3", 2.4, 1.0),
        (7.5, 7,  "Qwen-Plus LLM\n(Zero-shot)\nn = 200",
         "#DADAEB", 2.4, 1.0),
        (5, 5,    "Cross-method\nAgreement Analysis\n(n = 200)",
         "#BCBDDC", 3.2, 1.0),
        (2.5, 3,  "Population-level\nPain Profile\n(n = 32,003)",
         "#FDD0A2", 2.4, 1.0),
        (7.5, 3,  "Documentation Gap\nAnalysis",
         "#FCBBA1", 2.4, 1.0),
        (5, 1,    "Clinical Implications\n& Recommendations",
         "#FC9272", 3.2, 1.0),
    ]

    for x, y, text, color, w, h in boxes:
        rect = plt.Rectangle(
            (x - w/2, y - h/2), w, h,
            facecolor=color, edgecolor="#4A4A4A", linewidth=0.8,
            zorder=2, joinstyle="round",
        )
        ax.add_patch(rect)
        ax.text(x, y, text, ha="center", va="center",
                fontsize=7.5, fontweight="medium", zorder=3, color="#1A1A1A")

    arrows = [
        (5, 12.35, 5, 11.65), (5, 10.35, 5, 9.5),
        (5, 8.5, 2.5, 7.5), (5, 8.5, 5, 7.5), (5, 8.5, 7.5, 7.5),
        (2.5, 6.5, 5, 5.5), (5, 6.5, 5, 5.5), (7.5, 6.5, 5, 5.5),
        (5, 4.5, 2.5, 3.5), (5, 4.5, 7.5, 3.5),
        (2.5, 2.5, 5, 1.5), (7.5, 2.5, 5, 1.5),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#666", lw=0.8,
                            mutation_scale=10),
        )

    save(fig, "fig1_flowchart")


def p1_fig2_documentation_gaps(stats):
    """Bar chart: documentation rate per dimension — muted tier colors."""
    dims = [
        "Intervention", "Quality", "Location", "Response",
        "Temporality", "Onset", "Severity\n(NRS)", "Frequency", "Radiation",
    ]

    n = sum(stats["severity_distribution"].values())
    rates = [
        stats["any_intervention_pct"],
        stats["quality_documented_pct"],
        100.0,
        100 - stats["response_distribution"].get("not_documented", 0) / n * 100,
        100 - stats["temporality_distribution"].get("unknown", 0) / n * 100,
        100 - stats["onset_distribution"].get("unknown", 0) / n * 100,
        stats["severity_documented_pct"],
        100 - stats["frequency_distribution"].get("unknown", 0) / n * 100,
        stats["radiation_documented_pct"],
    ]

    # Sort descending
    pairs = sorted(zip(dims, rates), key=lambda x: x[1], reverse=True)
    dims = [p[0] for p in pairs]
    rates = [p[1] for p in pairs]

    colors = [TIER_GOOD if r >= 50 else TIER_MOD if r >= 15 else TIER_POOR for r in rates]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(range(len(dims)), rates, color=colors, edgecolor="white",
                  width=0.65, linewidth=0.5)

    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=7.5,
                fontweight="bold", color="#333")

    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels(dims, fontsize=8)
    ax.set_ylabel("Documentation Rate (%)", fontsize=9)
    ax.set_ylim(0, 112)
    ax.axhline(y=50, color=PAL["gray_l"], linestyle="--", alpha=0.5, lw=0.6)

    # Legend — bottom-right, outside data area
    legend_elements = [
        mpatches.Patch(facecolor=TIER_GOOD, edgecolor="none", label="Well (>50%)"),
        mpatches.Patch(facecolor=TIER_MOD, edgecolor="none", label="Moderate (15-50%)"),
        mpatches.Patch(facecolor=TIER_POOR, edgecolor="none", label="Poor (<15%)"),
    ]
    ax.legend(handles=legend_elements, loc="lower center", frameon=False,
              fontsize=7.5, ncol=3, bbox_to_anchor=(0.5, -0.18))

    fig.subplots_adjust(bottom=0.2)
    save(fig, "fig2_documentation_gaps")


def p1_fig3_method_comparison(comp_df):
    """Grouped bar: Rule-based vs LLM detection rates."""
    dims = comp_df["Dimension"].values
    rule = comp_df["Rule-based (%)"].values
    llm = comp_df["LLM (%)"].values

    x = np.arange(len(dims))
    w = 0.32

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars1 = ax.bar(x - w/2, rule, w, color=PAL["blue"], edgecolor="white",
                   linewidth=0.5, label="Rule-based (n=32,003)")
    bars2 = ax.bar(x + w/2, llm, w, color=PAL["orange"], edgecolor="white",
                   linewidth=0.5, label="LLM / Qwen-Plus (n=200)")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            if h > 3:
                ax.text(bar.get_x() + bar.get_width()/2, h + 1,
                        f"{h:.0f}", ha="center", va="bottom", fontsize=6.5,
                        color="#444")

    ax.set_xticks(x)
    ax.set_xticklabels(dims, fontsize=8, rotation=25, ha="right")
    ax.set_ylabel("Documentation Detection Rate (%)", fontsize=9)
    ax.set_ylim(0, 115)

    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "fig3_method_comparison")


def p1_fig4_agreement(agr_df):
    """Agreement bars with kappa values."""
    dims = agr_df["Dimension"].values
    agr_pct = agr_df["Agreement"].str.rstrip("%").astype(float).values
    kappa = agr_df["Kappa"].values

    x = np.arange(len(dims))
    w = 0.35

    fig, ax1 = plt.subplots(figsize=(8, 4))
    bars1 = ax1.bar(x - w/2, agr_pct, w, color=PAL["blue_l"], edgecolor="white",
                    linewidth=0.5, label="Agreement (%)")
    ax1.set_ylabel("Agreement (%)", color=PAL["blue"], fontsize=9)
    ax1.set_ylim(0, 100)
    ax1.tick_params(axis="y", labelcolor=PAL["blue"])

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + w/2, kappa, w, color=PAL["orange_l"], edgecolor="white",
                    linewidth=0.5, label="Cohen's κ")
    ax2.set_ylabel("Cohen's κ", color=PAL["orange"], fontsize=9)
    ax2.set_ylim(0, 0.5)
    ax2.tick_params(axis="y", labelcolor=PAL["orange"])
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(PAL["gray_l"])

    # Value labels
    for bar, val in zip(bars1, agr_pct):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 1,
                 f"{val:.0f}%", ha="center", fontsize=6.5, color=PAL["blue"])
    for bar, val in zip(bars2, kappa):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 0.008,
                 f"{val:.2f}", ha="center", fontsize=6.5, color=PAL["orange"])

    # Shorten long labels
    short = [d.replace("Treatment Response", "Tx Response") for d in dims]
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=8, rotation=0, ha="center")

    # Combined legend below x-axis — not blocking data
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower center", frameon=False,
               fontsize=7.5, ncol=2, bbox_to_anchor=(0.5, -0.28))

    fig.subplots_adjust(bottom=0.28)
    save(fig, "fig4_agreement")


# =====================================================================
#  Paper 2 — Figures
# =====================================================================

def p2_fig1_disconnect(stats):
    """The central disconnect figure: treatment vs assessment bars."""
    n = sum(stats["severity_distribution"].values())
    n_intervention = int(stats["any_intervention_pct"] / 100 * n)
    n_severity = int(stats["severity_documented_pct"] / 100 * n)
    n_response = sum(v for k, v in stats["response_distribution"].items()
                     if k != "not_documented")
    n_resp_undoc = stats["response_distribution"]["not_documented"]

    categories = ["Analgesic\nIntervention", "Pain Score\n(NRS)", "Treatment\nResponse"]
    documented = [n_intervention, n_severity, n_response]
    undocumented = [n - n_intervention, n - n_severity, n_resp_undoc]
    doc_pct = [d / n * 100 for d in documented]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    x = np.arange(len(categories))
    w = 0.5

    # Stacked bars
    bars_doc = ax.bar(x, documented, w, color=PAL["blue"], edgecolor="white",
                      linewidth=0.5, label="Documented")
    bars_undoc = ax.bar(x, undocumented, w, bottom=documented,
                        color=PAL["gray_vl"], edgecolor="white",
                        linewidth=0.5, label="Not documented")

    # Percentage labels on documented bars
    for i, (bar, pct, val) in enumerate(zip(bars_doc, doc_pct, documented)):
        ax.text(bar.get_x() + bar.get_width()/2, val / 2,
                f"{pct:.0f}%\n(n={val:,})", ha="center", va="center",
                fontsize=9, fontweight="bold", color="white")

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylabel("Number of Discharge Summaries", fontsize=9)
    ax.set_ylim(0, n * 1.08)
    ax.legend(frameon=False, fontsize=8, loc="lower center",
              ncol=2, bbox_to_anchor=(0.5, -0.22))

    fig.subplots_adjust(bottom=0.22)
    save(fig, "fig1_disconnect")


def p2_fig2_pain_profiles(stats):
    """Three-panel: severity distribution, top locations, top qualities."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

    # A — Severity distribution (donut)
    ax = axes[0]
    sev = stats["severity_distribution"]
    labels = ["Mild (1-3)", "Moderate (4-6)", "Severe (7-10)"]
    sizes = [sev["mild"], sev["moderate"], sev["severe"]]
    colors_sev = [PAL["blue_l"], PAL["orange_l"], PAL["red_l"]]
    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, colors=colors_sev,
        autopct=lambda p: f"{p:.1f}%" if p > 5 else "",
        startangle=90, pctdistance=0.7,
        wedgeprops=dict(width=0.55, edgecolor="white", linewidth=1.5),
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color("#333")
    ax.legend(labels, loc="lower center", frameon=False, fontsize=7,
              bbox_to_anchor=(0.5, -0.08), ncol=1)
    ax.set_title("A. Pain Severity\n(n = 5,519 with NRS)", fontsize=9, pad=8)

    # B — Top 8 locations (horizontal bars)
    ax = axes[1]
    loc_data = stats["location_distribution"]
    locs = list(loc_data.keys())[:8]
    counts = [loc_data[l] for l in locs]
    n = sum(stats["severity_distribution"].values())
    blues = plt.cm.Blues_r(np.linspace(0.15, 0.55, len(locs)))
    ax.barh(range(len(locs)), counts, color=blues, edgecolor="white", height=0.65)
    ax.set_yticks(range(len(locs)))
    ax.set_yticklabels([l.capitalize() for l in locs], fontsize=8)
    ax.invert_yaxis()
    for i, v in enumerate(counts):
        ax.text(v + n * 0.005, i, f"{v:,} ({v/n*100:.0f}%)",
                va="center", fontsize=7, color="#444")
    ax.set_xlabel("Number of Notes", fontsize=8)
    ax.set_title("B. Pain Location", fontsize=9, pad=8)
    ax.set_xlim(0, max(counts) * 1.25)

    # C — Top 8 qualities (horizontal bars)
    ax = axes[2]
    qual_data = stats["quality_distribution"]
    quals = list(qual_data.keys())[:8]
    counts_q = [qual_data[q] for q in quals]
    oranges = plt.cm.Oranges_r(np.linspace(0.15, 0.55, len(quals)))
    ax.barh(range(len(quals)), counts_q, color=oranges, edgecolor="white", height=0.65)
    ax.set_yticks(range(len(quals)))
    ax.set_yticklabels([q.capitalize() for q in quals], fontsize=8)
    ax.invert_yaxis()
    for i, v in enumerate(counts_q):
        ax.text(v + n * 0.003, i, f"{v:,} ({v/n*100:.1f}%)",
                va="center", fontsize=7, color="#444")
    ax.set_xlabel("Number of Notes", fontsize=8)
    ax.set_title("C. Pain Quality", fontsize=9, pad=8)
    ax.set_xlim(0, max(counts_q) * 1.25)

    fig.tight_layout(w_pad=3)
    save(fig, "fig2_pain_profiles")


def p2_fig3_drug_classes(stats):
    """Drug class distribution — horizontal bar chart."""
    drug_data = stats["intervention_classes"]
    n = sum(stats["severity_distribution"].values())

    pairs = sorted(drug_data.items(), key=lambda x: x[1], reverse=True)
    classes = [p[0] for p in pairs]
    counts = [p[1] for p in pairs]

    # Muted color per class
    cmap = {
        "opioid": PAL["red_l"], "nsaid": PAL["blue_l"],
        "acetaminophen": PAL["green_l"], "neuropathic": PAL["purple_l"],
        "local_anesthetic": PAL["orange_l"], "other": PAL["gray_l"],
    }
    colors = [cmap.get(c, PAL["gray_l"]) for c in classes]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(range(len(classes)), counts, color=colors, edgecolor="white",
            height=0.6, linewidth=0.5)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(
        [c.replace("_", " ").title() for c in classes], fontsize=8)
    ax.invert_yaxis()
    for i, v in enumerate(counts):
        pct = v / n * 100
        ax.text(v + n * 0.005, i, f"{v:,} ({pct:.0f}%)",
                va="center", fontsize=7.5, color="#444")
    ax.set_xlabel("Number of Notes", fontsize=9)
    ax.set_xlim(0, max(counts) * 1.22)
    fig.tight_layout()
    save(fig, "fig3_drug_classes")


# =====================================================================
#  Main
# =====================================================================

def main():
    print("Generating publication figures (v2) ...")

    stats = load_stats()
    if stats is None:
        print("ERROR: output/multidim_rule_stats.json not found")
        return

    comp_df = load_comparison()
    agr_df = load_agreement()

    # Paper 1 figures
    print("\n── Paper 1 (Heliyon) ──")
    p1_fig1_flowchart()
    p1_fig2_documentation_gaps(stats)
    if comp_df is not None:
        p1_fig3_method_comparison(comp_df)
    if agr_df is not None:
        p1_fig4_agreement(agr_df)

    # Paper 2 figures
    print("\n── Paper 2 (JMIR) ──")
    p2_fig1_disconnect(stats)
    p2_fig2_pain_profiles(stats)
    p2_fig3_drug_classes(stats)

    print(f"\nAll figures saved to {FIG_DIR}/ and both overleaf dirs")


if __name__ == "__main__":
    main()
