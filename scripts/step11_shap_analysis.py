#!/usr/bin/env python3
"""
STEP 11: SHAP Feature Importance Analysis
============================================
Uses SHAP (SHapley Additive exPlanations) to interpret the best model
for each drug.  SHAP values quantify how much each feature (mutation)
contributes to an individual prediction, averaged across all samples.

WHY THIS STEP EXISTS:
  AUC and accuracy tell us the model works, but not *why*.  SHAP reveals
  which mutations drive resistance predictions for each drug.  This is
  critical for:
  - Biological validation: the top SHAP features should match known
    resistance mutations from the Stanford HIVdb.
  - Clinical trust: clinicians need to see *which* mutations triggered
    a resistance call, not just a probability.
  - Subtype bias check: if the model relies on subtype-specific mutations
    rather than universal resistance mutations, it won't generalise to
    Pakistani A1 sequences.

METHOD:
  - TreeExplainer for RF and XGBoost models (exact Shapley values for
    tree ensembles, fast).
  - SHAP values computed on the held-out test set.
  - Beeswarm plots show the distribution of SHAP values per feature.
  - Bar plots show mean absolute SHAP values (global importance).

OUTPUTS:
  - results/figures/fig05_shap_summary_{drug}.png  Beeswarm per drug
  - results/figures/fig05_shap_summary_{drug}.svg
  - results/figures/fig06_shap_bar.png             Top-15 bar chart, all drugs
  - results/figures/fig06_shap_bar.svg
  - results/tables/shap_importance_{drug}.csv      Feature rankings per drug

Usage:
    conda activate hiv_research
    python scripts/step11_shap_analysis.py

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
import shap

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
TABLES_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
BEST_MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "best_models")

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
TOP_N = 15           # Number of top features to show in bar chart
MAX_DISPLAY = 20     # Max features in beeswarm plot

matplotlib.rcParams["font.family"] = ["Liberation Sans", "Arimo", "DejaVu Sans"]
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["figure.dpi"] = 150


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 11: SHAP Feature Importance Analysis")
    print("=" * 60)

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Load training data (for test set features)
    data_path = os.path.join(INPUT_DIR, "stanford_training_ready.joblib")
    drug_data = joblib.load(data_path)
    print(f"  Loaded training data from: {data_path}")

    # Load best model selections
    best_df = pd.read_csv(os.path.join(TABLES_DIR, "best_models.csv"))
    best_algo = dict(zip(best_df["drug"], best_df["best_algorithm"]))

    all_importance = {}

    for drug in TARGET_DRUGS:
        d = drug_data[drug]
        X_test = d["X_test"]
        y_test = d["y_test"]
        feature_names = d["feature_names"]

        algorithm = best_algo[drug]
        model = joblib.load(os.path.join(BEST_MODELS_DIR, f"{drug}_best.joblib"))

        print(f"\n  ── {drug} ({algorithm}) ──  test={len(y_test)} samples, "
              f"{len(feature_names)} features")

        # Compute SHAP values
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        # For binary classification, TreeExplainer may return a list of 2 arrays
        # or a single 3D array.  We want the positive-class (resistant) values.
        if isinstance(shap_values, list):
            shap_pos = shap_values[1]  # [class_0, class_1]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            shap_pos = shap_values[:, :, 1]
        else:
            shap_pos = shap_values

        # Mean absolute SHAP value per feature = global importance
        mean_abs_shap = np.abs(shap_pos).mean(axis=0)
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        importance_df["rank"] = range(1, len(importance_df) + 1)

        # Save importance table
        imp_path = os.path.join(TABLES_DIR, f"shap_importance_{drug}.csv")
        importance_df.to_csv(imp_path, index=False)

        top5 = importance_df.head(5)["feature"].tolist()
        print(f"    Top 5: {', '.join(top5)}")

        all_importance[drug] = importance_df

        # ── Beeswarm plot ──────────────────────────────────────────────────
        plt.figure()
        shap.summary_plot(
            shap_pos, X_test,
            feature_names=feature_names,
            max_display=MAX_DISPLAY,
            show=False,
            plot_type="dot",
        )
        plt.title(f"{drug} — SHAP Summary ({algorithm})", fontsize=12,
                  fontweight="bold")
        plt.tight_layout()
        for ext in ["png", "svg"]:
            path = os.path.join(FIGURES_DIR, f"fig05_shap_summary_{drug}.{ext}")
            plt.savefig(path, bbox_inches="tight", facecolor="white", dpi=150)
        plt.close()
        print(f"    Saved fig05_shap_summary_{drug}.png + .svg")

    # ── Combined bar chart: top features per drug ───────────────────────────
    fig, axes = plt.subplots(1, 5, figsize=(24, 6))
    fig.suptitle("Top 15 Features by SHAP Importance (Best Model per Drug)",
                 fontsize=14, fontweight="bold", y=1.02)

    for idx, drug in enumerate(TARGET_DRUGS):
        ax = axes[idx]
        imp = all_importance[drug].head(TOP_N)
        colors = ["#0279EE" if "B_" in f else "#FF9400" for f in imp["feature"]]
        ax.barh(range(len(imp)), imp["mean_abs_shap"], color=colors,
                edgecolor="none")
        ax.set_yticks(range(len(imp)))
        ax.set_yticklabels(imp["feature"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Mean |SHAP|", fontsize=10)
        ax.set_title(drug, fontsize=12, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    for ext in ["png", "svg"]:
        path = os.path.join(FIGURES_DIR, f"fig06_shap_bar.{ext}")
        fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n  Saved fig06_shap_bar.png + .svg")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step12_stanford_rules.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
