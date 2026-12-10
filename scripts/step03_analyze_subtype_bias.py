#!/usr/bin/env python3
"""
STEP 03: Analyze Subtype Bias in Stanford Training Data
=========================================================
Quantifies how heavily the Stanford HIVdb training data is skewed toward
subtype B, and shows how this bias affects resistance label distribution.

WHY THIS STEP EXISTS:
The fundamental problem with the previous model was subtype bias — 95% of
Stanford training data is subtype B, but Pakistani HIV-1 is predominantly
A1. If the model learns "subtype B background pattern = resistance," it
won't recognize resistance in A1 sequences.

This step makes the bias visible and quantifiable. The figures and tables
generated here go directly into the thesis to justify why we need
subtype-agnostic features (Step 06) and subtype-aware weighting (Step 07).

WHAT WE MEASURE:
1. Subtype distribution: How many sequences of each subtype?
2. Resistance rate by subtype: Are non-B sequences less likely to be
   labeled resistant? (This would mean the model sees fewer non-B
   resistant examples to learn from.)
3. Bias ratio: What fraction of resistant labels come from subtype B?

Usage:
    conda activate hiv_research
    python scripts/step03_analyze_subtype_bias.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import warnings
import joblib

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

warnings.filterwarnings("ignore")

# Use Liberation Sans (Arial-equivalent) for publication-ready figures
rcParams['font.family'] = ['Liberation Sans', 'Arimo', 'DejaVu Sans']
rcParams['svg.fonttype'] = 'none'  # Keep SVG text editable

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
FIGURE_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
DRUG_NAMES = {
    "TDF": "Tenofovir", "3TC": "Lamivudine", "AZT": "Zidovudine",
    "EFV": "Efavirenz", "NVP": "Nevirapine",
}

# Colorblind-friendly palette
COLOR_B = "#0072B2"     # Blue for subtype B
COLOR_NONB = "#D55E00"  # Orange for non-B
COLOR_A1 = "#CC79A7"    # Pink for A1


def analyze_subtype_distribution(drug_data):
    """Compute subtype distribution across all drugs."""
    print("\n  Subtype distribution (combined across all drugs):")

    all_subtypes = []
    for drug in TARGET_DRUGS:
        all_subtypes.extend(drug_data[drug]["subtypes"].tolist())

    subtype_series = pd.Series(all_subtypes)
    counts = subtype_series.value_counts()

    # Group into B, non-B, and specific non-B subtypes
    n_b = int((subtype_series == "B").sum())
    n_nonb = len(subtype_series) - n_b
    n_a1 = int((subtype_series == "A1").sum())

    print(f"    Subtype B:  {n_b:5d} ({100*n_b/len(subtype_series):.1f}%)")
    print(f"    Non-B:      {n_nonb:5d} ({100*n_nonb/len(subtype_series):.1f}%)")
    print(f"    A1 only:    {n_a1:5d} ({100*n_a1/len(subtype_series):.1f}%)")
    print(f"    Total:      {len(subtype_series):5d}")

    print(f"\n    Top 10 subtypes:")
    for sub, count in counts.head(10).items():
        print(f"      {sub:15s}: {count:5d} ({100*count/len(subtype_series):.1f}%)")

    return counts, n_b, n_nonb, n_a1


def analyze_resistance_by_subtype(drug_data):
    """Compute resistance rates separately for B vs non-B for each drug."""
    print("\n  Resistance rates by subtype (B vs non-B):")
    print(f"  {'Drug':<6} {'B_total':>7} {'B_resist':>9} {'B_rate':>7} "
          f"{'nonB_total':>11} {'nonB_resist':>12} {'nonB_rate':>9}")
    print(f"  {'-'*70}")

    rows = []
    for drug in TARGET_DRUGS:
        d = drug_data[drug]
        subtypes = d["subtypes"]
        y = d["y"]

        b_mask = subtypes == "B"
        nonb_mask = subtypes != "B"

        b_total = int(b_mask.sum())
        b_resist = int(y[b_mask].sum())
        b_rate = 100 * b_resist / b_total if b_total > 0 else 0

        nonb_total = int(nonb_mask.sum())
        nonb_resist = int(y[nonb_mask].sum())
        nonb_rate = 100 * nonb_resist / nonb_total if nonb_total > 0 else 0

        print(f"  {drug:<6} {b_total:>7} {b_resist:>9} {b_rate:>6.1f}% "
              f"{nonb_total:>11} {nonb_resist:>12} {nonb_rate:>8.1f}%")

        rows.append({
            "Drug": drug,
            "Drug_Name": DRUG_NAMES[drug],
            "B_Total": b_total,
            "B_Resistant": b_resist,
            "B_Resistance_Rate_Pct": round(b_rate, 1),
            "NonB_Total": nonb_total,
            "NonB_Resistant": nonb_resist,
            "NonB_Resistance_Rate_Pct": round(nonb_rate, 1),
            "B_Fraction_of_Resistant": round(100 * b_resist / (b_resist + nonb_resist), 1)
                if (b_resist + nonb_resist) > 0 else 0,
        })

    return pd.DataFrame(rows)


def plot_subtype_distribution(counts, n_b, n_nonb):
    """Generate a bar chart showing subtype distribution."""
    fig, ax = plt.subplots(figsize=(8, 5))

    top_subtypes = counts.head(12)
    colors = [COLOR_B if s == "B" else COLOR_NONB for s in top_subtypes.index]

    bars = ax.bar(range(len(top_subtypes)), top_subtypes.values, color=colors, edgecolor="white")
    ax.set_xticks(range(len(top_subtypes)))
    ax.set_xticklabels(top_subtypes.index, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("Number of Sequences", fontsize=12)
    ax.set_title("Subtype Distribution in Stanford HIVdb Training Data", fontsize=13)

    # Add count labels on bars
    for bar, count in zip(bars, top_subtypes.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                str(count), ha="center", va="bottom", fontsize=9)

    # Legend
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor=COLOR_B, label=f"Subtype B ({n_b} seqs)"),
        Patch(facecolor=COLOR_NONB, label=f"Non-B ({n_nonb} seqs)"),
    ]
    ax.legend(handles=legend_elems, loc="upper right", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    for ext in ["png", "svg"]:
        path = os.path.join(FIGURE_DIR, f"fig01_subtype_distribution.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Figure saved: fig01_subtype_distribution.png/svg")


def plot_resistance_by_subtype(bias_df):
    """Generate a grouped bar chart comparing B vs non-B resistance rates."""
    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(bias_df))
    width = 0.35

    bars1 = ax.bar(x - width/2, bias_df["B_Resistance_Rate_Pct"], width,
                   label="Subtype B", color=COLOR_B, edgecolor="white")
    bars2 = ax.bar(x + width/2, bias_df["NonB_Resistance_Rate_Pct"], width,
                   label="Non-B", color=COLOR_NONB, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(bias_df["Drug"], fontsize=11)
    ax.set_ylabel("Resistance Rate (%)", fontsize=12)
    ax.set_title("Resistance Label Rates: Subtype B vs Non-B", fontsize=13)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add value labels
    for bar in list(bars1) + list(bars2):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.5,
                f"{height:.1f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    for ext in ["png", "svg"]:
        path = os.path.join(FIGURE_DIR, f"fig02_resistance_by_subtype.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure saved: fig02_resistance_by_subtype.png/svg")


def main():
    print("=" * 60)
    print("STEP 03: Analyze Subtype Bias")
    print("=" * 60)

    # Load encoded data from Step 02
    input_path = os.path.join(INPUT_DIR, "stanford_encoded.joblib")
    drug_data = joblib.load(input_path)
    print(f"  Loaded encoded data from: {input_path}")

    # 1. Subtype distribution
    counts, n_b, n_nonb, n_a1 = analyze_subtype_distribution(drug_data)

    # 2. Resistance rates by subtype
    bias_df = analyze_resistance_by_subtype(drug_data)

    # Save bias table
    bias_path = os.path.join(OUTPUT_DIR, "subtype_bias_analysis.csv")
    bias_df.to_csv(bias_path, index=False)
    print(f"\n  Bias analysis table saved: {bias_path}")

    # 3. Generate figures
    plot_subtype_distribution(counts, n_b, n_nonb)
    plot_resistance_by_subtype(bias_df)

    # 4. Summary
    print(f"\n  KEY FINDING: Subtype B accounts for "
          f"{100*n_b/(n_b+n_nonb):.1f}% of all training sequences.")
    print(f"  Pakistani HIV-1 is predominantly A1, which has only {n_a1} sequences")
    print(f"  in the training data. A model trained on this data will be biased")
    print(f"  toward subtype B patterns and may not generalize to Pakistani isolates.")
    print(f"  Steps 06-07 address this with subtype-agnostic features and weighting.")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step04_load_pakistani_sequences.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
