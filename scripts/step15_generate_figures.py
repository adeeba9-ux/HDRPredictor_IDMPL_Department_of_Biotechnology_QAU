#!/usr/bin/env python3
"""
STEP 15: Generate Publication-Ready Figures
================================================
Generates the final set of figures summarising the Pakistani resistance
prediction results.  Figures 01-06 were generated in earlier steps
(subtype bias, ROC curves, SHAP).  This step adds:

  fig07: Pakistani resistance prediction heatmap (sequences x drugs)
  fig08: ML vs Rules concordance bar chart
  fig09: Resistance prevalence by source (lab vs NCBI)
  fig10: Prediction confidence distribution

All figures are saved as both PNG (300 DPI) and SVG (editable text).

Usage:
    conda activate hiv_research
    python scripts/step15_generate_figures.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import warnings

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
TABLES_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
PRED_DIR = os.path.join(PROJECT_ROOT, "results", "predictions")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]

matplotlib.rcParams["font.family"] = ["Liberation Sans", "Arimo", "DejaVu Sans"]
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["figure.dpi"] = 150
matplotlib.rcParams["savefig.dpi"] = 300


def save_fig(fig, name, figures_dir):
    """Save figure as PNG and SVG."""
    for ext in ["png", "svg"]:
        path = os.path.join(figures_dir, f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    Saved {name}.png + .svg")


# ─── FIGURE 07: RESISTANCE HEATMAP ───────────────────────────────────────────

def plot_resistance_heatmap(pred_df, figures_dir):
    """Heatmap of hybrid resistance predictions: sequences x drugs."""
    wide = pred_df.pivot_table(
        index="seq_id", columns="drug", values="hybrid_label", aggfunc="first"
    )
    wide = wide[TARGET_DRUGS]

    # Sort: resistant sequences first, then by number of resistances
    wide["n_resistant"] = wide.sum(axis=1)
    wide = wide.sort_values("n_resistant", ascending=False)
    wide = wide.drop(columns=["n_resistant"])

    # Get source for color annotation
    source_map = pred_df.groupby("seq_id")["source"].first()
    row_colors = ["#0279EE" if source_map[sid] == "lab" else "#FF9400"
                  for sid in wide.index]

    n_seqs = len(wide)
    fig_h = max(6, n_seqs * 0.25)
    fig, ax = plt.subplots(figsize=(6, fig_h))

    # Plot heatmap
    data = wide.values
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=1,
                   interpolation="nearest")

    # Add source color strip on the left
    for i, color in enumerate(row_colors):
        ax.add_patch(plt.Rectangle((-0.8, i - 0.5), 0.3, 1, color=color,
                                   clip_on=False))

    ax.set_xticks(range(len(TARGET_DRUGS)))
    ax.set_xticklabels(TARGET_DRUGS, fontsize=11, fontweight="bold")
    ax.set_yticks(range(n_seqs))
    ax.set_yticklabels(wide.index, fontsize=6)
    ax.set_xlabel("Drug", fontsize=12)
    ax.set_ylabel("Sequence", fontsize=12)
    ax.set_title("Pakistani HIV-1 Resistance Predictions", fontsize=13,
                 fontweight="bold")

    # Legend for source colors
    lab_patch = mpatches.Patch(color="#0279EE", label="Lab (Dr. Ali)")
    ncbi_patch = mpatches.Patch(color="#FF9400", label="NCBI Pakistani")
    ax.legend(handles=[lab_patch, ncbi_patch], loc="upper right",
              fontsize=8, framealpha=0.9)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.5, aspect=15)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Susceptible", "Resistant"])

    plt.tight_layout()
    save_fig(fig, "fig07_resistance_heatmap", figures_dir)


# ─── FIGURE 08: ML VS RULES CONCORDANCE ──────────────────────────────────────

def plot_concordance(pred_df, figures_dir):
    """Bar chart showing ML vs Rules agreement per drug."""
    drugs = TARGET_DRUGS
    agree = []
    ml_only = []
    rules_only = []

    for drug in drugs:
        dp = pred_df[pred_df["drug"] == drug]
        n = len(dp)
        a = int((dp["ml_label"] == dp["rule_label"]).sum())
        m = int(((dp["ml_label"] == 1) & (dp["rule_label"] == 0)).sum())
        r = int(((dp["ml_label"] == 0) & (dp["rule_label"] == 1)).sum())
        agree.append(a / n * 100)
        ml_only.append(m / n * 100)
        rules_only.append(r / n * 100)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(drugs))
    w = 0.25

    ax.bar(x - w, agree, w, label="Agree", color="#75A025", edgecolor="none")
    ax.bar(x, ml_only, w, label="ML Resistant, Rules Susceptible",
           color="#0279EE", edgecolor="none")
    ax.bar(x + w, rules_only, w, label="ML Susceptible, Rules Resistant",
           color="#FF9400", edgecolor="none")

    ax.set_xlabel("Drug", fontsize=12)
    ax.set_ylabel("Percentage of Sequences (%)", fontsize=12)
    ax.set_title("ML vs Rules Concordance on Pakistani Sequences", fontsize=13,
                 fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(drugs, fontsize=11)
    ax.legend(fontsize=9, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim([0, 105])

    plt.tight_layout()
    save_fig(fig, "fig08_ml_rules_concordance", figures_dir)


# ─── FIGURE 09: RESISTANCE BY SOURCE ─────────────────────────────────────────

def plot_resistance_by_source(pred_df, figures_dir):
    """Grouped bar chart: resistance prevalence by source (lab vs NCBI)."""
    sources = ["lab", "ncbi"]
    source_labels = ["Lab (Dr. Ali)", "NCBI Pakistani"]
    colors = ["#0279EE", "#FF9400"]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(TARGET_DRUGS))
    w = 0.35

    for i, (source, label, color) in enumerate(zip(sources, source_labels, colors)):
        rates = []
        for drug in TARGET_DRUGS:
            dp = pred_df[(pred_df["drug"] == drug) & (pred_df["source"] == source)]
            if len(dp) > 0:
                rates.append(dp["hybrid_label"].sum() / len(dp) * 100)
            else:
                rates.append(0)
        ax.bar(x + (i - 0.5) * w, rates, w, label=label, color=color,
               edgecolor="none")

    ax.set_xlabel("Drug", fontsize=12)
    ax.set_ylabel("Resistance Prevalence (%)", fontsize=12)
    ax.set_title("Resistance Prevalence by Sequence Source", fontsize=13,
                 fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(TARGET_DRUGS, fontsize=11)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "fig09_resistance_by_source", figures_dir)


# ─── FIGURE 10: CONFIDENCE DISTRIBUTION ──────────────────────────────────────

def plot_confidence_distribution(pred_df, figures_dir):
    """Stacked bar chart of confidence categories per drug."""
    conf_categories = ["High", "ML-only", "Rules-only", "Partial-seq"]
    conf_colors = {"High": "#75A025", "ML-only": "#0279EE",
                   "Rules-only": "#FF9400", "Partial-seq": "#FD9BED"}

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(TARGET_DRUGS))

    bottoms = np.zeros(len(TARGET_DRUGS))
    for cat in conf_categories:
        heights = []
        for drug in TARGET_DRUGS:
            dp = pred_df[(pred_df["drug"] == drug) & (pred_df["confidence"] == cat)]
            heights.append(len(dp))
        ax.bar(x, heights, bottom=bottoms, label=cat,
               color=conf_colors.get(cat, "gray"), edgecolor="none")
        bottoms += np.array(heights)

    ax.set_xlabel("Drug", fontsize=12)
    ax.set_ylabel("Number of Sequences", fontsize=12)
    ax.set_title("Prediction Confidence Distribution", fontsize=13,
                 fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(TARGET_DRUGS, fontsize=11)
    ax.legend(fontsize=9, title="Confidence", title_fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "fig10_confidence_distribution", figures_dir)


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 15: Generate Publication-Ready Figures")
    print("=" * 60)

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Load predictions
    pred_path = os.path.join(PRED_DIR, "pakistani_hybrid_predictions.csv")
    pred_df = pd.read_csv(pred_path)
    print(f"  Loaded predictions: {len(pred_df)} rows, "
          f"{pred_df['seq_id'].nunique()} sequences")

    print(f"\n  Generating figures...")

    plot_resistance_heatmap(pred_df, FIGURES_DIR)
    plot_concordance(pred_df, FIGURES_DIR)
    plot_resistance_by_source(pred_df, FIGURES_DIR)
    plot_confidence_distribution(pred_df, FIGURES_DIR)

    # List all figures
    all_figs = sorted([f for f in os.listdir(FIGURES_DIR) if f.endswith(".png")])
    print(f"\n  All figures in {FIGURES_DIR}:")
    for f in all_figs:
        size = os.path.getsize(os.path.join(FIGURES_DIR, f)) / 1024
        print(f"    {f}  ({size:.0f} KB)")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step16_build_streamlit_app.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
