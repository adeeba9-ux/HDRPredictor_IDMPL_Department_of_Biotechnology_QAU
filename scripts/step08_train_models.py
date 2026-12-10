#!/usr/bin/env python3
"""
STEP 08: Train and Evaluate ML Models
=======================================
Trains three algorithms -- Random Forest, XGBoost, and L1-regularised
Logistic Regression (LASSO) -- for each of the five target drugs using
the subtype-aware 5-fold cross-validation folds prepared in Step 07.

ALGORITHMS AND WHY THEY WERE CHOSEN:
  1. Random Forest (RF)
     - Ensemble of decision trees; robust to non-linear interactions
       between resistance mutations (e.g. M184V + M41L + T215Y).
     - Handles mixed binary + ordinal features naturally.
     - class_weight='balanced' corrects label imbalance; sample_weight
       corrects subtype imbalance.

  2. XGBoost (gradient-boosted trees)
     - Sequential boosting focuses on hard-to-classify samples.
     - scale_pos_weight handles label imbalance; sample_weight handles
       subtype imbalance.
     - Often achieves higher AUC than RF on tabular biomedical data.

  3. L1-regularised Logistic Regression (LASSO)
     - Linear model with L1 penalty that drives irrelevant feature
       weights to exactly zero, producing an interpretable sparse model.
     - Serves as a regularised baseline: if a simple linear model
       matches the tree ensembles, the resistance signal is largely
       additive (no complex epistasis needed).

IMBALANCE HANDLING (two orthogonal corrections):
  - Label imbalance (resistant vs susceptible): class_weight='balanced'
    for RF/LASSO; scale_pos_weight for XGBoost.
  - Subtype imbalance (B vs non-B): sample_weight from Step 07, capped
    at 20x so non-B sequences get strong but stable influence.

EVALUATION:
  - 5-fold CV on the training set (folds from Step 07, which guarantee
    non-B representation in every fold).
  - Final model trained on the full training set, evaluated on the
    held-out 20% test set.
  - Metrics: AUC, accuracy, sensitivity, specificity, F1, precision.
  - AUC reported separately for B and non-B test sequences.

Usage:
    conda activate hiv_research
    python scripts/step08_train_models.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import warnings
import joblib
import json

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix,
)
import xgboost as xgb

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "all_models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "tables")

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
ALGORITHMS = ["RF", "XGBoost", "LASSO"]
RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.5

# ─── HYPERPARAMETERS ─────────────────────────────────────────────────────────
# Chosen based on standard ranges for biomedical tabular data with ~100
# features and ~3000-4000 samples. These can be tuned further with
# GridSearchCV if needed.

RF_PARAMS = dict(
    n_estimators=300,
    max_depth=15,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    eval_metric="logloss",
)

LASSO_PARAMS = dict(
    C=1.0,
    penalty="l1",
    solver="liblinear",
    class_weight="balanced",
    random_state=RANDOM_STATE,
    max_iter=2000,
)


# ─── MODEL FACTORIES ─────────────────────────────────────────────────────────

def make_model(algorithm, scale_pos_weight=1.0):
    """Return a fresh, untrained model for the given algorithm."""
    if algorithm == "RF":
        return RandomForestClassifier(**RF_PARAMS)
    elif algorithm == "XGBoost":
        params = XGB_PARAMS.copy()
        params["scale_pos_weight"] = scale_pos_weight
        return xgb.XGBClassifier(**params)
    elif algorithm == "LASSO":
        return LogisticRegression(**LASSO_PARAMS)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")


# ─── METRICS ─────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, y_prob):
    """Compute a full metric suite from binary predictions + probabilities."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "n": len(y_true),
        "n_resistant": int(y_true.sum()),
    }


def compute_auc_safe(y_true, y_prob):
    """AUC that returns NaN when only one class is present."""
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, y_prob)


# ─── CROSS-VALIDATION ────────────────────────────────────────────────────────

def run_cv(X_train, y_train, w_train, sub_train, cv_folds, algorithm,
           scale_pos_weight):
    """Run 5-fold CV using pre-assigned fold labels.

    Returns a list of per-fold metric dicts.
    """
    fold_results = []
    for fold_id in range(5):
        val_mask = (cv_folds == fold_id)
        train_mask = ~val_mask

        X_tr, X_val = X_train[train_mask], X_train[val_mask]
        y_tr, y_val = y_train[train_mask], y_train[val_mask]
        w_tr = w_train[train_mask]
        sub_val = sub_train[val_mask]

        model = make_model(algorithm, scale_pos_weight)

        if algorithm == "XGBoost":
            model.fit(X_tr, y_tr, sample_weight=w_tr)
        else:
            model.fit(X_tr, y_tr, sample_weight=w_tr)

        y_prob = model.predict_proba(X_val)[:, 1]
        y_pred = (y_prob >= DEFAULT_THRESHOLD).astype(int)

        metrics = compute_metrics(y_val, y_pred, y_prob)
        metrics["auc_b"] = compute_auc_safe(
            y_val[sub_val == "B"], y_prob[sub_val == "B"]
        )
        metrics["auc_nonb"] = compute_auc_safe(
            y_val[sub_val != "B"], y_prob[sub_val != "B"]
        )
        metrics["fold"] = fold_id
        fold_results.append(metrics)

    return fold_results


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 08: Train and Evaluate ML Models")
    print("=" * 60)

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load training-ready data from Step 07
    data_path = os.path.join(INPUT_DIR, "stanford_training_ready.joblib")
    drug_data = joblib.load(data_path)
    print(f"  Loaded training data from: {data_path}")

    all_cv_rows = []
    all_test_rows = []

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
        feature_names = d["feature_names"]

        # Compute scale_pos_weight for XGBoost (label imbalance)
        n_pos = int(y_train.sum())
        n_neg = int(len(y_train) - n_pos)
        scale_pos_weight = n_neg / max(n_pos, 1)

        print(f"\n  ── {drug} ──  (train={len(y_train)}, test={len(y_test)}, "
              f"scale_pos_weight={scale_pos_weight:.2f})")

        for algorithm in ALGORITHMS:
            # ── Cross-validation ──────────────────────────────────────────
            cv_results = run_cv(
                X_train, y_train, w_train, sub_train, cv_folds,
                algorithm, scale_pos_weight,
            )

            # Aggregate CV metrics
            cv_agg = {}
            for key in ["auc", "accuracy", "sensitivity", "specificity",
                        "f1", "precision", "auc_b", "auc_nonb"]:
                vals = [r[key] for r in cv_results if not np.isnan(r[key])]
                cv_agg[f"{key}_mean"] = float(np.mean(vals)) if vals else np.nan
                cv_agg[f"{key}_std"] = float(np.std(vals)) if vals else np.nan

            # ── Final model on full training set ──────────────────────────
            final_model = make_model(algorithm, scale_pos_weight)
            final_model.fit(X_train, y_train, sample_weight=w_train)

            # ── Test set evaluation ───────────────────────────────────────
            y_prob_test = final_model.predict_proba(X_test)[:, 1]
            y_pred_test = (y_prob_test >= DEFAULT_THRESHOLD).astype(int)

            test_metrics = compute_metrics(y_test, y_pred_test, y_prob_test)
            test_metrics["auc_b"] = compute_auc_safe(
                y_test[sub_test == "B"], y_prob_test[sub_test == "B"]
            )
            test_metrics["auc_nonb"] = compute_auc_safe(
                y_test[sub_test != "B"], y_prob_test[sub_test != "B"]
            )

            # ── Save model ────────────────────────────────────────────────
            model_path = os.path.join(MODELS_DIR, f"{drug}_{algorithm}.joblib")
            joblib.dump(final_model, model_path)

            # Save metadata (feature names, threshold, etc.)
            meta_path = os.path.join(MODELS_DIR, f"{drug}_{algorithm}_meta.joblib")
            joblib.dump({
                "feature_names": feature_names,
                "threshold": DEFAULT_THRESHOLD,
                "drug": drug,
                "algorithm": algorithm,
                "n_features": len(feature_names),
                "n_train": len(y_train),
                "n_test": len(y_test),
                "scale_pos_weight": scale_pos_weight,
            }, meta_path)

            # ── Print summary ─────────────────────────────────────────────
            print(f"    {algorithm:8s}  CV AUC={cv_agg['auc_mean']:.3f}±{cv_agg['auc_std']:.3f}  "
                  f"Test AUC={test_metrics['auc']:.3f}  "
                  f"B={test_metrics['auc_b']:.3f}  non-B={test_metrics['auc_nonb']:.3f}  "
                  f"Sens={test_metrics['sensitivity']:.3f}  Spec={test_metrics['specificity']:.3f}")

            # ── Collect rows ──────────────────────────────────────────────
            cv_row = {"drug": drug, "algorithm": algorithm}
            cv_row.update(cv_agg)
            all_cv_rows.append(cv_row)

            test_row = {"drug": drug, "algorithm": algorithm}
            test_row.update(test_metrics)
            all_test_rows.append(test_row)

    # ── Save results tables ────────────────────────────────────────────────
    cv_df = pd.DataFrame(all_cv_rows)
    test_df = pd.DataFrame(all_test_rows)

    cv_path = os.path.join(RESULTS_DIR, "cv_results.csv")
    test_path = os.path.join(RESULTS_DIR, "test_results.csv")
    cv_df.to_csv(cv_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"\n  CV results saved:   {cv_path}")
    print(f"  Test results saved: {test_path}")
    print(f"  Models saved:       {MODELS_DIR}  ({len(TARGET_DRUGS)*len(ALGORITHMS)} models)")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step09_compare_models.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
