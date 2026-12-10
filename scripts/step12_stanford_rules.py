#!/usr/bin/env python3
"""
STEP 12: Stanford HIVdb Rules-Based Scoring Engine
=====================================================
Implements the published Stanford HIVdb penalty-score system as a
standalone rules-based resistance predictor.  This engine will be
combined with the ML models in Step 13 to create a hybrid predictor.

HOW THE STANFORD HIVdb RULES WORK:
  Each resistance mutation contributes a drug-specific penalty score.
  The total penalty for a drug = sum of all individual mutation penalties.
  The total score maps to a resistance level:

    Score  0  : Susceptible (S)
    Score 1-9 : Susceptible (S)   -- below reporting threshold
    Score 10-14: Low-level resistance (L)
    Score 15-29: Intermediate resistance (I)
    Score 30-59: High-level resistance (H)
    Score >=60 : High-level resistance (H)

  For binary classification (resistant vs susceptible) we use:
    Score >= 10  ->  Resistant (1)
    Score  < 10  ->  Susceptible (0)

PENALTY SCORES:
  The scores below are from the Stanford HIVdb published mutation
  penalty tables (HIVdb program).  They represent the drug-specific
  resistance penalty for each mutation.  Only mutations relevant to
  our five target drugs (TDF, 3TC, AZT, EFV, NVP) are included.

  Note: Complex/epistatic bonus scores (e.g. TAM pathways, Q151M
  complex) are approximated by their individual mutation scores.
  This is a deliberate simplification for a standalone rules engine;
  the ML model captures epistasis implicitly.

Usage:
    conda activate hiv_research
    python scripts/step12_stanford_rules.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import warnings
import joblib
import json

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
TABLES_DIR = os.path.join(PROJECT_ROOT, "results", "tables")

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
RULES_THRESHOLD = 10  # Score >= 10 = Resistant (Stanford HIVdb convention)


# ─── STANFORD HIVdb PENALTY SCORE DICTIONARIES ───────────────────────────────
# Each entry: "MUTATION": {drug: penalty_score, ...}
# Scores of 0 mean the mutation does not affect that drug.

NRTI_PENALTIES = {
    # ── NRTI resistance mutations ──────────────────────────────────────────
    "M41L":  {"TDF": 10, "3TC": 0,  "AZT": 15},
    "A62V":  {"TDF": 10, "3TC": 10, "AZT": 10},
    "K65R":  {"TDF": 50, "3TC": 30, "AZT": 0},
    "K65E":  {"TDF": 30, "3TC": 10, "AZT": 0},
    "K65N":  {"TDF": 30, "3TC": 10, "AZT": 0},
    "D67N":  {"TDF": 10, "3TC": 0,  "AZT": 15},
    "D67E":  {"TDF": 10, "3TC": 0,  "AZT": 15},
    "D67G":  {"TDF": 10, "3TC": 0,  "AZT": 15},
    "D67H":  {"TDF": 10, "3TC": 0,  "AZT": 15},
    "D67S":  {"TDF": 10, "3TC": 0,  "AZT": 15},
    "T69D":  {"TDF": 0,  "3TC": 0,  "AZT": 5},
    "T69N":  {"TDF": 0,  "3TC": 0,  "AZT": 5},
    "T69I":  {"TDF": 0,  "3TC": 0,  "AZT": 5},
    "T69S":  {"TDF": 0,  "3TC": 0,  "AZT": 5},
    "K70R":  {"TDF": 10, "3TC": 0,  "AZT": 15},
    "K70E":  {"TDF": 30, "3TC": 10, "AZT": 0},
    "K70G":  {"TDF": 10, "3TC": 0,  "AZT": 15},
    "K70Q":  {"TDF": 10, "3TC": 0,  "AZT": 15},
    "K70T":  {"TDF": 10, "3TC": 0,  "AZT": 15},
    "L74V":  {"TDF": 20, "3TC": 10, "AZT": 0},
    "L74I":  {"TDF": 20, "3TC": 10, "AZT": 0},
    "V75I":  {"TDF": 0,  "3TC": 0,  "AZT": 0},
    "V75T":  {"TDF": 0,  "3TC": 0,  "AZT": 0},
    "V75M":  {"TDF": 0,  "3TC": 0,  "AZT": 0},
    "V75A":  {"TDF": 0,  "3TC": 0,  "AZT": 0},
    "V75S":  {"TDF": 0,  "3TC": 0,  "AZT": 0},
    "F77L":  {"TDF": 15, "3TC": 0,  "AZT": 5},
    "Y115F": {"TDF": 10, "3TC": 0,  "AZT": 5},
    "Y115H": {"TDF": 10, "3TC": 0,  "AZT": 5},
    "F116Y": {"TDF": 15, "3TC": 0,  "AZT": 15},
    "Q151M": {"TDF": 30, "3TC": 30, "AZT": 30},
    "M184V": {"TDF": 0,  "3TC": 60, "AZT": 0},
    "M184I": {"TDF": 0,  "3TC": 60, "AZT": 0},
    "H208Y": {"TDF": 0,  "3TC": 0,  "AZT": 5},
    "L210W": {"TDF": 10, "3TC": 0,  "AZT": 15},
    "L210S": {"TDF": 10, "3TC": 0,  "AZT": 15},
    "T215Y": {"TDF": 10, "3TC": 0,  "AZT": 30},
    "T215F": {"TDF": 10, "3TC": 0,  "AZT": 30},
    "T215I": {"TDF": 0,  "3TC": 0,  "AZT": 5},
    "T215S": {"TDF": 0,  "3TC": 0,  "AZT": 5},
    "T215C": {"TDF": 0,  "3TC": 0,  "AZT": 5},
    "T215D": {"TDF": 0,  "3TC": 0,  "AZT": 5},
    "T215E": {"TDF": 0,  "3TC": 0,  "AZT": 5},
    "K219Q": {"TDF": 10, "3TC": 0,  "AZT": 15},
    "K219E": {"TDF": 10, "3TC": 0,  "AZT": 15},
    "K219N": {"TDF": 10, "3TC": 0,  "AZT": 15},
    "K219R": {"TDF": 10, "3TC": 0,  "AZT": 15},
    "K219H": {"TDF": 10, "3TC": 0,  "AZT": 15},
}

NNRTI_PENALTIES = {
    # ── NNRTI resistance mutations ─────────────────────────────────────────
    "L100I":  {"EFV": 10, "NVP": 10},
    "K101E":  {"EFV": 10, "NVP": 10},
    "K101P":  {"EFV": 30, "NVP": 30},
    "K101H":  {"EFV": 10, "NVP": 10},
    "K101Q":  {"EFV": 0,  "NVP": 0},
    "K103N":  {"EFV": 50, "NVP": 50},
    "K103S":  {"EFV": 40, "NVP": 40},
    "V106A":  {"EFV": 0,  "NVP": 30},
    "V106M":  {"EFV": 10, "NVP": 30},
    "V108I":  {"EFV": 10, "NVP": 10},
    "E138A":  {"EFV": 10, "NVP": 10},
    "E138G":  {"EFV": 10, "NVP": 10},
    "E138K":  {"EFV": 10, "NVP": 10},
    "E138Q":  {"EFV": 10, "NVP": 10},
    "E138R":  {"EFV": 10, "NVP": 10},
    "V179D":  {"EFV": 10, "NVP": 10},
    "V179F":  {"EFV": 20, "NVP": 20},
    "V179I":  {"EFV": 0,  "NVP": 0},
    "V179T":  {"EFV": 10, "NVP": 10},
    "Y181C":  {"EFV": 30, "NVP": 50},
    "Y181I":  {"EFV": 30, "NVP": 50},
    "Y181V":  {"EFV": 30, "NVP": 50},
    "Y188C":  {"EFV": 30, "NVP": 50},
    "Y188H":  {"EFV": 10, "NVP": 20},
    "Y188L":  {"EFV": 50, "NVP": 50},
    "Y188S":  {"EFV": 30, "NVP": 40},
    "G190A":  {"EFV": 10, "NVP": 30},
    "G190C":  {"EFV": 30, "NVP": 30},
    "G190E":  {"EFV": 30, "NVP": 30},
    "G190Q":  {"EFV": 30, "NVP": 30},
    "G190S":  {"EFV": 40, "NVP": 40},
    "G190T":  {"EFV": 30, "NVP": 30},
    "G190R":  {"EFV": 30, "NVP": 30},
    "H221Y":  {"EFV": 0,  "NVP": 10},
    "P225H":  {"EFV": 10, "NVP": 0},
    "F227C":  {"EFV": 10, "NVP": 10},
    "M230L":  {"EFV": 20, "NVP": 30},
    "M230I":  {"EFV": 20, "NVP": 30},
    "P236L":  {"EFV": 0,  "NVP": 20},
    "K238T":  {"EFV": 10, "NVP": 15},
    "K238N":  {"EFV": 10, "NVP": 15},
}

# Merge into one dictionary
ALL_PENALTIES = {}
ALL_PENALTIES.update(NRTI_PENALTIES)
ALL_PENALTIES.update(NNRTI_PENALTIES)

# Drug class mapping
NRTI_DRUGS = ["TDF", "3TC", "AZT"]
NNRTI_DRUGS = ["EFV", "NVP"]


# ─── SCORING FUNCTIONS ───────────────────────────────────────────────────────

def score_to_level(score):
    """Convert a numeric penalty score to a Stanford resistance level."""
    if score == 0:
        return "Susceptible"
    elif score < 10:
        return "Susceptible"
    elif score < 15:
        return "Low-Level"
    elif score < 30:
        return "Intermediate"
    elif score < 60:
        return "High-Level"
    else:
        return "High-Level"


def score_to_binary(score, threshold=RULES_THRESHOLD):
    """Convert a penalty score to binary label (1=resistant, 0=susceptible)."""
    return 1 if score >= threshold else 0


def compute_drug_score(mutations, drug):
    """Compute the Stanford HIVdb penalty score for a list of mutations.

    Parameters
    ----------
    mutations : list of str
        Mutation names, e.g. ["K103N", "M184V", "T215Y"].
    drug : str
        One of TDF, 3TC, AZT, EFV, NVP.

    Returns
    -------
    dict with keys: score, level, binary, contributing_mutations
    """
    total = 0
    contributing = []

    for mut in mutations:
        if mut in ALL_PENALTIES and drug in ALL_PENALTIES[mut]:
            penalty = ALL_PENALTIES[mut][drug]
            if penalty > 0:
                total += penalty
                contributing.append((mut, penalty))

    return {
        "score": total,
        "level": score_to_level(total),
        "binary": score_to_binary(total),
        "contributing_mutations": contributing,
    }


def score_all_drugs(mutations):
    """Compute scores for all five target drugs.

    Parameters
    ----------
    mutations : list of str

    Returns
    -------
    dict: {drug: {score, level, binary, contributing_mutations}, ...}
    """
    return {drug: compute_drug_score(mutations, drug) for drug in TARGET_DRUGS}


# ─── EXTRACT MUTATIONS FROM BINARY FEATURES ──────────────────────────────────

def extract_mutations_from_features(feature_vector, feature_names):
    """Extract mutation names from the binary feature representation.

    Binary features are named 'B_MUTATION' (e.g. 'B_K103N').
    A value of 1 means the mutation is present.
    """
    mutations = []
    for name, val in zip(feature_names, feature_vector):
        if name.startswith("B_") and val == 1:
            mutations.append(name[2:])  # Remove 'B_' prefix
    return mutations


# ─── EVALUATE RULES ON STANFORD TEST SET ─────────────────────────────────────

def evaluate_rules_on_test(drug_data):
    """Evaluate the rules engine on the Stanford held-out test set."""
    results = []

    for drug in TARGET_DRUGS:
        d = drug_data[drug]
        X_test = d["X_test"]
        y_test = d["y_test"]
        sub_test = d["sub_test"]
        feature_names = d["feature_names"]

        rule_scores = []
        rule_labels = []

        for i in range(len(y_test)):
            muts = extract_mutations_from_features(X_test[i], feature_names)
            result = compute_drug_score(muts, drug)
            rule_scores.append(result["score"])
            rule_labels.append(result["binary"])

        rule_scores = np.array(rule_scores)
        rule_labels = np.array(rule_labels)
        y_test = np.asarray(y_test)

        # Metrics
        tn, fp, fn, tp = confusion_matrix(y_test, rule_labels, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        acc = accuracy_score(y_test, rule_labels)

        # AUC using raw scores (not binary)
        try:
            auc = roc_auc_score(y_test, rule_scores)
        except ValueError:
            auc = np.nan

        # Non-B metrics
        nonb_mask = (sub_test != "B")
        if nonb_mask.sum() > 0 and len(np.unique(y_test[nonb_mask])) > 1:
            tn_nb, fp_nb, fn_nb, tp_nb = confusion_matrix(
                y_test[nonb_mask], rule_labels[nonb_mask], labels=[0, 1]
            ).ravel()
            sens_nb = tp_nb / (tp_nb + fn_nb) if (tp_nb + fn_nb) > 0 else 0.0
            spec_nb = tn_nb / (tn_nb + fp_nb) if (tn_nb + fp_nb) > 0 else 0.0
            auc_nb = roc_auc_score(y_test[nonb_mask], rule_scores[nonb_mask])
        else:
            sens_nb = spec_nb = auc_nb = np.nan

        results.append({
            "drug": drug,
            "rule_auc": auc,
            "rule_accuracy": acc,
            "rule_sensitivity": sens,
            "rule_specificity": spec,
            "rule_sensitivity_nonb": sens_nb,
            "rule_specificity_nonb": spec_nb,
            "rule_auc_nonb": auc_nb,
            "n_test": len(y_test),
            "n_resistant": int(y_test.sum()),
        })

        print(f"    {drug:4s}  AUC={auc:.3f}  Acc={acc:.3f}  "
              f"Sens={sens:.3f}  Spec={spec:.3f}  "
              f"non-B: Sens={sens_nb:.3f}  Spec={spec_nb:.3f}")

    return pd.DataFrame(results)


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 12: Stanford HIVdb Rules-Based Scoring Engine")
    print("=" * 60)

    print(f"\n  Penalty dictionaries loaded:")
    print(f"    NRTI mutations:  {len(NRTI_PENALTIES)}")
    print(f"    NNRTI mutations: {len(NNRTI_PENALTIES)}")
    print(f"    Total mutations: {len(ALL_PENALTIES)}")
    print(f"    Target drugs:    {TARGET_DRUGS}")
    print(f"    Binary cutoff:   score >= {RULES_THRESHOLD} = Resistant")

    # ── Evaluate on Stanford test set ──────────────────────────────────────
    print(f"\n  Evaluating rules engine on Stanford held-out test set...")

    data_path = os.path.join(INPUT_DIR, "stanford_training_ready.joblib")
    drug_data = joblib.load(data_path)
    rules_results = evaluate_rules_on_test(drug_data)

    rules_path = os.path.join(TABLES_DIR, "rules_evaluation.csv")
    rules_results.to_csv(rules_path, index=False)
    print(f"\n  Rules evaluation saved: {rules_path}")

    # ── Save the rules engine as a standalone module ────────────────────────
    # The scoring functions and penalty dictionaries are importable from
    # this script by Step 13.
    engine_path = os.path.join(INPUT_DIR, "rules_engine.joblib")
    joblib.dump({
        "all_penalties": ALL_PENALTIES,
        "nrti_penalties": NRTI_PENALTIES,
        "nnrti_penalties": NNRTI_PENALTIES,
        "target_drugs": TARGET_DRUGS,
        "rules_threshold": RULES_THRESHOLD,
        "score_to_level": score_to_level,
        "score_to_binary": score_to_binary,
    }, engine_path)
    print(f"  Rules engine saved: {engine_path}")

    # ── Print example ───────────────────────────────────────────────────────
    print(f"\n  Example: K103N + M184V + T215Y")
    example = score_all_drugs(["K103N", "M184V", "T215Y"])
    for drug, result in example.items():
        muts_str = ", ".join([f"{m}({p})" for m, p in result["contributing_mutations"]])
        print(f"    {drug:4s}  score={result['score']:3d}  "
              f"level={result['level']:14s}  mutations: {muts_str or 'none'}")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step13_hybrid_prediction.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
