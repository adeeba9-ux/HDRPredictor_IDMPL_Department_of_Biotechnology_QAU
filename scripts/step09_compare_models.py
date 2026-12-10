#!/usr/bin/env python3
"""
STEP 09: Compare Models and Select Best Per Drug
===================================================
Compares the three algorithms (RF, XGBoost, LASSO) across all five drugs,
selects the best model per drug, and generates publication-ready figures.

SELECTION CRITERIA:
  The best model for each drug is chosen by mean CV AUC, with mean CV
  non-B AUC as a tiebreaker.  We prioritise CV AUC over test AUC to avoid
  overfitting to the single held-out test split.  The non-B tiebreaker
  ensures we favour models that generalise across subtypes -- the central
  goal of this project.

OUTPUTS:
  - results/tables/model_comparison.csv     Full comparison table
  - results/tables/best_models.csv          Best model per drug
  - results/figures/fig03_roc_curves.png    ROC curves (3 algorithms x 5 drugs)
  - results/figures/fig03_roc_curves.svg
  - results/figures/fig04_auc_comparison.png  CV AUC bar chart (B vs non-B)
  - results/figures/fig04_auc_comparison.svg
  - models/best_models/{drug}_best.joblib   Copy of the winning model
  - models/best_models/{drug}_best_meta.joblib

Usage:
    conda activate hiv_research
    python scripts/step09_compare_models.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import shutil
import warnings
import joblib

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
TABLES_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
ALL_MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "all_models")
BEST_MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "best_models")

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
ALGORITHMS = ["RF", "XGBoost", "LASSO"]
DRUG_COLORS = {
    "TDF": "#0279EE",
    "3TC": "#75A025",
    "AZT": "#FF9400",
    "EFV": "#FD9BED",
    "NVP": "#E9ED4C",
}
ALGO_LINESTYLES = {"RF": "-", "XGBoost": "--", "LASSO": ":"}

# Matplotlib defaults
matplotlib.rcParams["font.family"] = ["Liberation Sans", "Arimo", "DejaVu Sans"]
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["figure.dpi"] = 150


# ─── FIGURE 03: ROC CURVES ───────────────────────────────────────────────────

def plot_roc_curves(drug_data, all_models_dir, figures_dir):
    """Plot ROC curves for all 5 drugs, 3 algorithms overlaid per panel."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    fig.suptitle("ROC Curves by Drug and Algorithm (Held-out Test Set)",
                 fontsize=14, fontweight="bold", y=1.02)

    for idx, drug in enumerate(TARGET_DRUGS):
        ax = axes[idx]
        d = drug_data[drug]
        X_test = d["X_test"]
        y_test = d["y_test"]
        sub_test = d["sub_test"]

        for algorithm in ALGORITHMS:
            model_path = os.path.join(all_models_dir, f"{drug}_{algorithm}.joblib")
            model = joblib.load(model_path)
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)

            ax.plot(fpr, tpr,
                    linestyle=ALGO_LINESTYLES[algorithm],
                    linewidth=2, label=f"{algorithm} (AUC={roc_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5)
        ax.set_xlabel("False Positive Rate", fontsize=10)
        ax.set_ylabel("True Positive Rate", fontsize=10)
        ax.set_title(drug, fontsize=12, fontweight="bold")
        ax.legend(fontsize=8, loc="lower right")
        ax.set_xlim([-0.02, 1.0])
        ax.set_ylim([0.0, 1.02])
        ax.set_aspect("equal")

    plt.tight_layout()
    for ext in ["png", "svg"]:
        path = os.path.join(figures_dir, f"fig03_roc_curves.{ext}")
        fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    Saved fig03_roc_curves.png + .svg")


# ─── FIGURE 04: AUC COMPARISON (B vs non-B) ──────────────────────────────────

def plot_auc_comparison(cv_df, figures_dir):
    """Grouped bar chart: CV AUC for B vs non-B, by drug and algorithm."""
    fig, ax = plt.subplots(figsize=(14, 6))

    n_drugs = len(TARGET_DRUGS)
    n_algos = len(ALGORITHMS)
    bar_width = 0.12
    x = np.arange(n_drugs)

    colors = {"RF": "#0279EE", "XGBoost": "#FF9400", "LASSO": "#75A025"}

    for i, algorithm in enumerate(ALGORITHMS):
        subset = cv_df[cv_df["algorithm"] == algorithm].set_index("drug")
        auc_b = [subset.loc[d, "auc_b_mean"] if d in subset.index else 0
                 for d in TARGET_DRUGS]
        auc_nonb = [subset.loc[d, "auc_nonb_mean"] if d in subset.index else 0
                    for d in TARGET_DRUGS]

        offset_b = (i - 1) * 2 * bar_width
        offset_nb = (i - 1) * 2 * bar_width + bar_width

        bars_b = ax.bar(x + offset_b, auc_b, bar_width,
                        color=colors[algorithm], alpha=0.4,
                        label=f"{algorithm} B" if i == 0 else "",
                        edgecolor="none")
        bars_nb = ax.bar(x + offset_nb, auc_nonb, bar_width,
                         color=colors[algorithm], alpha=1.0,
                         label=f"{algorithm} non-B" if i == 0 else "",
                         edgecolor="none")

        # Add algorithm labels on first group only
        if i == 0:
            ax.bar(0, 0, color=colors[algorithm], alpha=0.4, label=f"{algorithm} B")
            ax.bar(0, 0, color=colors[algorithm], alpha=1.0, label=f"{algorithm} non-B")

    ax.set_xlabel("Drug", fontsize=12)
    ax.set_ylabel("Mean CV AUC", fontsize=12)
    ax.set_title("Cross-Validation AUC: Subtype B vs Non-B", fontsize=14,
                 fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(TARGET_DRUGS, fontsize=11)
    ax.set_ylim([0.80, 1.02])
    ax.axhline(y=0.90, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.legend(fontsize=8, ncol=3, loc="lower center")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    for ext in ["png", "svg"]:
        path = os.path.join(figures_dir, f"fig04_auc_comparison.{ext}")
        fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    Saved fig04_auc_comparison.png + .svg")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 09: Compare Models and Select Best Per Drug")
    print("=" * 60)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(BEST_MODELS_DIR, exist_ok=True)

    # Load results
    cv_df = pd.read_csv(os.path.join(TABLES_DIR, "cv_results.csv"))
    test_df = pd.read_csv(os.path.join(TABLES_DIR, "test_results.csv"))
    print(f"  Loaded CV results:   {len(cv_df)} rows")
    print(f"  Loaded test results: {len(test_df)} rows")

    # Merge CV + test into one comparison table
    comparison = cv_df.merge(
        test_df[["drug", "algorithm", "auc", "auc_b", "auc_nonb",
                 "sensitivity", "specificity", "f1"]],
        on=["drug", "algorithm"],
        suffixes=("_cv", "_test"),
    )
    comparison = comparison.sort_values(["drug", "algorithm"]).reset_index(drop=True)

    comp_path = os.path.join(TABLES_DIR, "model_comparison.csv")
    comparison.to_csv(comp_path, index=False)
    print(f"  Comparison table saved: {comp_path}")

    # ── Select best model per drug ──────────────────────────────────────────
    # Criterion: highest CV AUC, tiebreak by CV non-B AUC
    best_rows = []
    for drug in TARGET_DRUGS:
        drug_cv = cv_df[cv_df["drug"] == drug].copy()
        drug_cv = drug_cv.sort_values(
            ["auc_mean", "auc_nonb_mean"], ascending=[False, False]
        )
        best = drug_cv.iloc[0]
        best_rows.append({
            "drug": drug,
            "best_algorithm": best["algorithm"],
            "cv_auc": best["auc_mean"],
            "cv_auc_std": best["auc_std"],
            "cv_auc_b": best["auc_b_mean"],
            "cv_auc_nonb": best["auc_nonb_mean"],
            "cv_sensitivity": best["sensitivity_mean"],
            "cv_specificity": best["specificity_mean"],
            "cv_f1": best["f1_mean"],
        })

        # Copy best model to best_models dir
        algo = best["algorithm"]
        src_model = os.path.join(ALL_MODELS_DIR, f"{drug}_{algo}.joblib")
        src_meta = os.path.join(ALL_MODELS_DIR, f"{drug}_{algo}_meta.joblib")
        dst_model = os.path.join(BEST_MODELS_DIR, f"{drug}_best.joblib")
        dst_meta = os.path.join(BEST_MODELS_DIR, f"{drug}_best_meta.joblib")
        shutil.copy2(src_model, dst_model)
        shutil.copy2(src_meta, dst_meta)

        print(f"    {drug}: best = {algo:8s}  "
              f"(CV AUC={best['auc_mean']:.3f}±{best['auc_std']:.3f}, "
              f"non-B={best['auc_nonb_mean']:.3f})")

    best_df = pd.DataFrame(best_rows)
    best_path = os.path.join(TABLES_DIR, "best_models.csv")
    best_df.to_csv(best_path, index=False)
    print(f"\n  Best models table saved: {best_path}")

    # ── Generate figures ────────────────────────────────────────────────────
    print(f"\n  Generating figures...")

    # Load drug_data for ROC curves
    data_path = os.path.join(INPUT_DIR, "stanford_training_ready.joblib")
    drug_data = joblib.load(data_path)

    plot_roc_curves(drug_data, ALL_MODELS_DIR, FIGURES_DIR)
    plot_auc_comparison(cv_df, FIGURES_DIR)

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step10_optimize_thresholds.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
