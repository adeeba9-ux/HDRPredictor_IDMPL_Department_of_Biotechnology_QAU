#!/usr/bin/env python3
"""
STEP 10: Optimize Decision Thresholds (Youden's J)
=====================================================
The default classification threshold of 0.5 is rarely optimal for
clinical resistance prediction, where missing a resistant case (false
negative) is far more costly than a false alarm (false positive).

This step finds the optimal threshold for each best model using
Youden's J statistic:

    J = Sensitivity + Specificity - 1

The threshold that maximises J balances sensitivity and specificity.

METHOD:
  1. Re-run 5-fold CV on the training set (same folds as Step 07/08).
  2. Collect out-of-fold predicted probabilities.
  3. Sweep thresholds from 0.01 to 0.99 and find the one that maximises
     Youden's J on the out-of-fold predictions.
  4. Apply the optimised threshold to the held-out test set and report
     updated metrics.
  5. Save thresholds for use in hybrid prediction (Step 13).

WHY OUT-OF-FOLD, NOT THE TEST SET:
  Optimising the threshold on the test set would leak information and
  inflate test metrics. Out-of-fold predictions are generated during CV
  on the training set only, so the threshold is tuned without ever
  touching the test data.

Usage:
    conda activate hiv_research
    python scripts/step10_optimize_thresholds.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import warnings
import json
import joblib

import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
TABLES_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
BEST_MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "best_models")

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
RANDOM_STATE = 42

# Re-import the model factory from Step 08
import sys
sys.path.insert(0, SCRIPT_DIR)
from step08_train_models import make_model


# ─── THRESHOLD OPTIMIZATION ──────────────────────────────────────────────────

def find_youden_threshold(y_true, y_prob):
    """Find the threshold that maximises Youden's J statistic.

    J = Sensitivity + Specificity - 1 = TPR - FPR

    Returns (best_threshold, best_j).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    return float(thresholds[best_idx]), float(j_scores[best_idx])


def compute_metrics_at_threshold(y_true, y_prob, threshold):
    """Compute metrics at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    acc = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    return {
        "threshold": threshold,
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ppv,
        "npv": npv,
        "f1": f1,
        "accuracy": acc,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 10: Optimize Decision Thresholds (Youden's J)")
    print("=" * 60)

    # Load training data
    data_path = os.path.join(INPUT_DIR, "stanford_training_ready.joblib")
    drug_data = joblib.load(data_path)
    print(f"  Loaded training data from: {data_path}")

    # Load best model selections
    best_df = pd.read_csv(os.path.join(TABLES_DIR, "best_models.csv"))
    best_algo = dict(zip(best_df["drug"], best_df["best_algorithm"]))
    print(f"  Best algorithms: {best_algo}")

    all_rows = []
    thresholds = {}

    for drug in TARGET_DRUGS:
        d = drug_data[drug]
        X_train = d["X_train"]
        y_train = d["y_train"]
        w_train = d["w_train"]
        sub_train = d["sub_train"]
        cv_folds = d["cv_folds"]
        X_test = d["X_test"]
        y_test = d["y_test"]
        sub_test = d["sub_test"]

        algorithm = best_algo[drug]
        n_pos = int(y_train.sum())
        n_neg = int(len(y_train) - n_pos)
        scale_pos_weight = n_neg / max(n_pos, 1)

        # ── 1. Collect out-of-fold predictions ─────────────────────────────
        oof_prob = np.zeros(len(y_train))
        for fold_id in range(5):
            val_mask = (cv_folds == fold_id)
            train_mask = ~val_mask

            model = make_model(algorithm, scale_pos_weight)
            model.fit(X_train[train_mask], y_train[train_mask],
                      sample_weight=w_train[train_mask])
            oof_prob[val_mask] = model.predict_proba(X_train[val_mask])[:, 1]

        # ── 2. Find optimal threshold (Youden's J on OOF predictions) ──────
        best_threshold, best_j = find_youden_threshold(y_train, oof_prob)

        # ── 3. Metrics at default (0.5) vs optimized threshold ─────────────
        oof_default = compute_metrics_at_threshold(y_train, oof_prob, 0.5)
        oof_optimized = compute_metrics_at_threshold(y_train, oof_prob, best_threshold)

        # ── 4. Apply to test set ───────────────────────────────────────────
        best_model = joblib.load(
            os.path.join(BEST_MODELS_DIR, f"{drug}_best.joblib")
        )
        test_prob = best_model.predict_proba(X_test)[:, 1]
        test_default = compute_metrics_at_threshold(y_test, test_prob, 0.5)
        test_optimized = compute_metrics_at_threshold(y_test, test_prob, best_threshold)

        # Non-B test metrics at optimized threshold
        nonb_mask = (sub_test != "B")
        if nonb_mask.sum() > 0 and len(np.unique(y_test[nonb_mask])) > 1:
            test_nonb = compute_metrics_at_threshold(
                y_test[nonb_mask], test_prob[nonb_mask], best_threshold
            )
        else:
            test_nonb = {"sensitivity": np.nan, "specificity": np.nan,
                         "f1": np.nan, "accuracy": np.nan}

        thresholds[drug] = {
            "algorithm": algorithm,
            "threshold": best_threshold,
            "youden_j": best_j,
        }

        print(f"\n    {drug} ({algorithm}):")
        print(f"      Optimal threshold = {best_threshold:.3f}  (Youden J = {best_j:.3f})")
        print(f"      Test @ 0.50:  Sens={test_default['sensitivity']:.3f}  "
              f"Spec={test_default['specificity']:.3f}  F1={test_default['f1']:.3f}")
        print(f"      Test @ opt:    Sens={test_optimized['sensitivity']:.3f}  "
              f"Spec={test_optimized['specificity']:.3f}  F1={test_optimized['f1']:.3f}")
        print(f"      Test non-B @ opt: Sens={test_nonb['sensitivity']:.3f}  "
              f"Spec={test_nonb['specificity']:.3f}")

        all_rows.append({
            "drug": drug,
            "algorithm": algorithm,
            "optimal_threshold": best_threshold,
            "youden_j": best_j,
            "test_sens_0.5": test_default["sensitivity"],
            "test_spec_0.5": test_default["specificity"],
            "test_f1_0.5": test_default["f1"],
            "test_sens_opt": test_optimized["sensitivity"],
            "test_spec_opt": test_optimized["specificity"],
            "test_f1_opt": test_optimized["f1"],
            "test_acc_opt": test_optimized["accuracy"],
            "test_ppv_opt": test_optimized["ppv"],
            "test_npv_opt": test_optimized["npv"],
            "test_nonb_sens_opt": test_nonb["sensitivity"],
            "test_nonb_spec_opt": test_nonb["specificity"],
            "test_nonb_f1_opt": test_nonb["f1"],
        })

    # ── Save results ───────────────────────────────────────────────────────
    results_df = pd.DataFrame(all_rows)
    results_path = os.path.join(TABLES_DIR, "threshold_optimization.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\n  Threshold results saved: {results_path}")

    # Save thresholds as JSON for easy loading in later steps
    thresholds_path = os.path.join(INPUT_DIR, "optimal_thresholds.json")
    with open(thresholds_path, "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"  Thresholds JSON saved: {thresholds_path}")

    # Update best model metadata with optimized thresholds
    for drug in TARGET_DRUGS:
        meta_path = os.path.join(BEST_MODELS_DIR, f"{drug}_best_meta.joblib")
        meta = joblib.load(meta_path)
        meta["threshold"] = thresholds[drug]["threshold"]
        meta["youden_j"] = thresholds[drug]["youden_j"]
        joblib.dump(meta, meta_path)

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step11_shap_analysis.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
