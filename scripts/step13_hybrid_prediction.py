#!/usr/bin/env python3
"""
STEP 13: Hybrid ML + Rules Prediction on Pakistani Sequences
================================================================
Combines the best ML model per drug with the Stanford HIVdb rules
engine to predict resistance for all 81 Pakistani HIV-1 sequences
(21 lab sequences from Dr. Ali's lab + 60 NCBI Pakistani sequences).

HYBRID PREDICTION DESIGN:
  Two independent signals are combined:

  1. ML PROBABILITY (primary signal):
     The best model (RF or XGBoost) outputs a probability of resistance
     [0, 1] based on learned mutation patterns.  This captures complex
     epistatic interactions that simple rules miss.

  2. RULES SCORE (secondary signal):
     The Stanford HIVdb rules engine outputs a penalty score (0-60+)
     based on published mutation-drug associations.  This provides an
     interpretable, expert-knowledge baseline.

  COMBINATION:
     hybrid_prob = 0.60 * ml_prob + 0.40 * min(rules_score / 60, 1.0)

     The 60/40 weighting gives ML more influence (it captures epistasis)
     while ensuring known high-level mutations always contribute.  The
     rules score is normalised to [0, 1] by dividing by 60 (the typical
     high-level resistance cutoff).

     A rules override is applied: if the rules score >= 30 (high-level),
     the final label is forced to Resistant regardless of ML probability.
     This ensures we never miss a known high-level resistance mutation.

  CONFIDENCE FLAGS:
     - "High": ML and rules agree (both R or both S)
     - "ML-only": ML says R, rules say S (ML detected a pattern rules miss)
     - "Rules-only": Rules say R, ML says S (known mutation, conservative)
     - "Partial-seq": Sequence has >50% missing positions (low confidence)

Usage:
    conda activate hiv_research
    python scripts/step13_hybrid_prediction.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import sys
import warnings
import json
import joblib

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
TABLES_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
PRED_DIR = os.path.join(PROJECT_ROOT, "results", "predictions")
BEST_MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "best_models")

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
ML_WEIGHT = 0.60
RULES_WEIGHT = 0.40
RULES_OVERRIDE_THRESHOLD = 30   # Score >= 30 = forced Resistant
RULES_NORMALIZATION = 60.0      # Normalize rules score to [0, 1]
PARTIAL_SEQ_THRESHOLD = 50      # >50% missing = low confidence

# Import rules engine from Step 12
sys.path.insert(0, SCRIPT_DIR)
from step12_stanford_rules import (
    compute_drug_score, extract_mutations_from_features, ALL_PENALTIES,
    score_to_level,
)


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 13: Hybrid ML + Rules Prediction on Pakistani Sequences")
    print("=" * 60)

    os.makedirs(PRED_DIR, exist_ok=True)

    # ── Load resources ──────────────────────────────────────────────────────
    # Best models
    best_df = pd.read_csv(os.path.join(TABLES_DIR, "best_models.csv"))
    best_algo = dict(zip(best_df["drug"], best_df["best_algorithm"]))

    # Optimized thresholds
    with open(os.path.join(INPUT_DIR, "optimal_thresholds.json")) as f:
        thresholds = json.load(f)

    # Pakistani engineered features
    pak_path = os.path.join(INPUT_DIR, "pakistani_engineered_features.joblib")
    pak_data = joblib.load(pak_path)
    print(f"  Loaded Pakistani features: {pak_path}")

    # Pakistani alignment summary (for missing %)
    align_summary = pd.read_csv(os.path.join(INPUT_DIR, "pakistani_alignment_summary.csv"))

    # Pakistani mutations (for reporting)
    mutations_df = pd.read_csv(os.path.join(INPUT_DIR, "pakistani_mutations.csv"))

    X_pak = pak_data["X"]
    seq_ids = pak_data["seq_ids"]
    sources = pak_data["sources"]
    feature_names = pak_data["feature_names"]
    n_seqs = len(seq_ids)

    print(f"  Sequences: {n_seqs}")
    print(f"  Features:  {len(feature_names)}")
    print(f"  Drugs:     {TARGET_DRUGS}")

    # Build missing-% lookup (CSV uses "Accession" and "Missing_Pct")
    missing_pct = dict(zip(align_summary["Accession"], align_summary["Missing_Pct"]))
    # Build source lookup from joblib sources array
    source_map = dict(zip(seq_ids, sources))

    # ── Predict for each sequence x drug ────────────────────────────────────
    all_predictions = []

    for i, seq_id in enumerate(seq_ids):
        x = X_pak[i]
        miss_pct = missing_pct.get(seq_id, 0.0)
        is_partial = miss_pct > PARTIAL_SEQ_THRESHOLD
        source = source_map.get(seq_id, "unknown")

        # Extract mutations from binary features
        mutations = extract_mutations_from_features(x, feature_names)

        # Get all mutations for this sequence from mutations file
        seq_muts = mutations_df[mutations_df["Accession"] == seq_id]["Mutation"].tolist()
        # Use the full mutation list (includes mutations at non-key positions)
        # But for rules scoring, only mutations in ALL_PENALTIES will contribute
        all_muts_for_rules = seq_muts if seq_muts else mutations

        for drug in TARGET_DRUGS:
            # ── ML prediction ───────────────────────────────────────────────
            model = joblib.load(os.path.join(BEST_MODELS_DIR, f"{drug}_best.joblib"))
            ml_prob = float(model.predict_proba(x.reshape(1, -1))[0, 1])
            ml_threshold = float(thresholds[drug]["threshold"])
            ml_label = 1 if ml_prob >= ml_threshold else 0

            # ── Rules prediction ────────────────────────────────────────────
            rule_result = compute_drug_score(all_muts_for_rules, drug)
            rule_score = rule_result["score"]
            rule_label = rule_result["binary"]
            rule_level = rule_result["level"]
            rule_muts = [m for m, p in rule_result["contributing_mutations"]]

            # ── Hybrid combination ──────────────────────────────────────────
            rule_norm = min(rule_score / RULES_NORMALIZATION, 1.0)
            hybrid_prob = ML_WEIGHT * ml_prob + RULES_WEIGHT * rule_norm

            # Rules override: high-level resistance forces Resistant
            if rule_score >= RULES_OVERRIDE_THRESHOLD:
                hybrid_label = 1
                override = True
            else:
                hybrid_label = 1 if hybrid_prob >= ml_threshold else 0
                override = False

            # ── Confidence flag ─────────────────────────────────────────────
            if is_partial:
                confidence = "Partial-seq"
            elif ml_label == rule_label:
                confidence = "High"
            elif ml_label == 1 and rule_label == 0:
                confidence = "ML-only"
            else:
                confidence = "Rules-only"

            all_predictions.append({
                "seq_id": seq_id,
                "source": source,
                "drug": drug,
                "ml_algorithm": best_algo[drug],
                "ml_probability": round(ml_prob, 4),
                "ml_label": ml_label,
                "ml_threshold": round(ml_threshold, 3),
                "rule_score": rule_score,
                "rule_level": rule_level,
                "rule_label": rule_label,
                "rule_mutations": "; ".join(rule_muts) if rule_muts else "",
                "hybrid_probability": round(hybrid_prob, 4),
                "hybrid_label": hybrid_label,
                "hybrid_resistance": "Resistant" if hybrid_label == 1 else "Susceptible",
                "confidence": confidence,
                "rules_override": override,
                "missing_pct": round(miss_pct, 1),
                "all_mutations": "; ".join(all_muts_for_rules[:20]),
            })

    # ── Save predictions ────────────────────────────────────────────────────
    pred_df = pd.DataFrame(all_predictions)
    pred_path = os.path.join(PRED_DIR, "pakistani_hybrid_predictions.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"\n  Predictions saved: {pred_path}")

    # ── Summary statistics ──────────────────────────────────────────────────
    print(f"\n  ── Prediction Summary ──")

    for drug in TARGET_DRUGS:
        drug_pred = pred_df[pred_df["drug"] == drug]
        n_resistant = int(drug_pred["hybrid_label"].sum())
        n_total = len(drug_pred)
        n_high = int((drug_pred["confidence"] == "High").sum())
        n_partial = int((drug_pred["confidence"] == "Partial-seq").sum())
        n_ml_only = int((drug_pred["confidence"] == "ML-only").sum())
        n_rules_only = int((drug_pred["confidence"] == "Rules-only").sum())

        print(f"    {drug:4s}: {n_resistant}/{n_total} resistant  "
              f"(High={n_high}, ML-only={n_ml_only}, "
              f"Rules-only={n_rules_only}, Partial={n_partial})")

    # ── Source breakdown ─────────────────────────────────────────────────────
    print(f"\n  ── By Source ──")
    for source in ["lab", "ncbi"]:
        src_pred = pred_df[pred_df["source"] == source]
        n_seqs_src = src_pred["seq_id"].nunique()
        for drug in TARGET_DRUGS:
            drug_src = src_pred[src_pred["drug"] == drug]
            n_r = int(drug_src["hybrid_label"].sum())
            print(f"    {source:4s} {drug:4s}: {n_r}/{len(drug_src)} resistant", end="")
        print()

    # ── Save a wide-format summary (one row per sequence) ───────────────────
    wide_rows = []
    for seq_id in seq_ids:
        row = {"seq_id": seq_id, "source": source_map.get(seq_id, "unknown"),
               "missing_pct": missing_pct.get(seq_id, 0.0)}
        seq_muts_all = mutations_df[mutations_df["Accession"] == seq_id]["Mutation"].tolist()
        row["n_mutations"] = len(seq_muts_all)
        row["mutations"] = "; ".join(seq_muts_all[:30])
        for drug in TARGET_DRUGS:
            drug_row = pred_df[(pred_df["seq_id"] == seq_id) & (pred_df["drug"] == drug)].iloc[0]
            row[f"{drug}_ml_prob"] = drug_row["ml_probability"]
            row[f"{drug}_rule_score"] = drug_row["rule_score"]
            row[f"{drug}_hybrid"] = drug_row["hybrid_resistance"]
            row[f"{drug}_confidence"] = drug_row["confidence"]
        wide_rows.append(row)

    wide_df = pd.DataFrame(wide_rows)
    wide_path = os.path.join(PRED_DIR, "pakistani_predictions_wide.csv")
    wide_df.to_csv(wide_path, index=False)
    print(f"\n  Wide-format summary saved: {wide_path}")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step14_validate_results.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
