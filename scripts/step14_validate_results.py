#!/usr/bin/env python3
"""
STEP 14: Validate Predictions Against Known Biology
======================================================
Validates the hybrid ML + rules predictions by checking them against
well-established HIV-1 drug resistance biology.  This is a standalone
sensitivity analysis -- no comparison to any prior model or system.

VALIDATION APPROACH:
  1. KNOWN MUTATION CHECKS:
     For each Pakistani sequence carrying a major resistance mutation,
     verify that the hybrid predictor correctly flags resistance to the
     relevant drug(s).  The expected relationships are:

       K103N  -> EFV Resistant, NVP Resistant
       M184V  -> 3TC Resistant
       M184I  -> 3TC Resistant
       G190R  -> EFV Resistant, NVP Resistant
       M230I  -> EFV Resistant, NVP Resistant
       Y181C  -> NVP Resistant, EFV Resistant
       T215Y  -> AZT Resistant
       M41L   -> AZT Resistant
       K65R   -> TDF Resistant, 3TC Resistant
       L74V   -> TDF Resistant

  2. CONCORDANCE ANALYSIS:
     Measure how often ML and rules agree across all Pakistani sequences.
     High concordance increases confidence; disagreements are flagged for
     expert review.

  3. PARTIAL SEQUENCE IMPACT:
     Report how many lab sequences (partial RT) have low-confidence
     predictions due to >50% missing positions.

OUTPUTS:
  - results/tables/validation_summary.csv
  - results/tables/known_mutation_checks.csv
  - results/predictions/validation_report.txt

Usage:
    conda activate hiv_research
    python scripts/step14_validate_results.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import warnings

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
TABLES_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
PRED_DIR = os.path.join(PROJECT_ROOT, "results", "predictions")

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]

# ─── EXPECTED MUTATION-DRUG RESISTANCE RELATIONSHIPS ─────────────────────────
# Based on Stanford HIVdb and published literature.
# Format: "MUTATION": {drug: expected_label, ...}  (1=resistant, 0=susceptible)

EXPECTED_RESISTANCE = {
    "K103N":  {"EFV": 1, "NVP": 1},
    "K103S":  {"EFV": 1, "NVP": 1},
    "M184V":  {"3TC": 1},
    "M184I":  {"3TC": 1},
    "G190A":  {"EFV": 1, "NVP": 1},
    "G190S":  {"EFV": 1, "NVP": 1},
    "G190R":  {"EFV": 1, "NVP": 1},
    "G190C":  {"EFV": 1, "NVP": 1},
    "G190E":  {"EFV": 1, "NVP": 1},
    "G190Q":  {"EFV": 1, "NVP": 1},
    "G190T":  {"EFV": 1, "NVP": 1},
    "M230L":  {"EFV": 1, "NVP": 1},
    "M230I":  {"EFV": 1, "NVP": 1},
    "Y181C":  {"EFV": 1, "NVP": 1},
    "Y181I":  {"EFV": 1, "NVP": 1},
    "Y181V":  {"EFV": 1, "NVP": 1},
    "Y188C":  {"EFV": 1, "NVP": 1},
    "Y188L":  {"EFV": 1, "NVP": 1},
    "Y188H":  {"NVP": 1},
    "L100I":  {"EFV": 1, "NVP": 1},
    "K101E":  {"EFV": 1, "NVP": 1},
    "K101P":  {"EFV": 1, "NVP": 1},
    "V106A":  {"NVP": 1},
    "V106M":  {"EFV": 1, "NVP": 1},
    "P225H":  {"EFV": 1},
    "K238T":  {"EFV": 1, "NVP": 1},
    "K238N":  {"EFV": 1, "NVP": 1},
    "F227C":  {"EFV": 1, "NVP": 1},
    # NRTI
    "M41L":  {"AZT": 1, "TDF": 1},
    "K65R":  {"TDF": 1, "3TC": 1},
    "D67N":  {"AZT": 1, "TDF": 1},
    "K70R":  {"AZT": 1, "TDF": 1},
    "L74V":  {"TDF": 1},
    "L74I":  {"TDF": 1},
    "Y115F": {"TDF": 1},
    "F116Y": {"AZT": 1, "TDF": 1},
    "Q151M": {"TDF": 1, "3TC": 1, "AZT": 1},
    "L210W": {"AZT": 1, "TDF": 1},
    "T215Y": {"AZT": 1, "TDF": 1},
    "T215F": {"AZT": 1, "TDF": 1},
    "K219Q": {"AZT": 1, "TDF": 1},
    "K219E": {"AZT": 1, "TDF": 1},
    "F77L":  {"TDF": 1},
}


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 14: Validate Predictions Against Known Biology")
    print("=" * 60)

    # Load predictions
    pred_path = os.path.join(PRED_DIR, "pakistani_hybrid_predictions.csv")
    pred_df = pd.read_csv(pred_path)
    print(f"  Loaded predictions: {pred_path}  ({len(pred_df)} rows)")

    # Load mutations
    mut_path = os.path.join(PROJECT_ROOT, "data", "processed", "pakistani_mutations.csv")
    mutations_df = pd.read_csv(mut_path)

    # ── 1. Known mutation checks ────────────────────────────────────────────
    print(f"\n  ── Known Mutation Checks ──")

    check_rows = []
    n_pass = 0
    n_fail = 0
    n_skip = 0

    # Build mutation lookup per sequence (CSV uses "Accession" and "Mutation")
    seq_mutation_map = {}
    for seq_id in mutations_df["Accession"].unique():
        seq_mutation_map[seq_id] = set(
            mutations_df[mutations_df["Accession"] == seq_id]["Mutation"].tolist()
        )

    for seq_id, muts in seq_mutation_map.items():
        for mut in muts:
            if mut not in EXPECTED_RESISTANCE:
                continue

            for drug, expected_label in EXPECTED_RESISTANCE[mut].items():
                pred_row = pred_df[
                    (pred_df["seq_id"] == seq_id) & (pred_df["drug"] == drug)
                ]

                if len(pred_row) == 0:
                    n_skip += 1
                    continue

                actual_label = int(pred_row.iloc[0]["hybrid_label"])
                confidence = pred_row.iloc[0]["confidence"]
                ml_prob = pred_row.iloc[0]["ml_probability"]
                rule_score = pred_row.iloc[0]["rule_score"]

                passed = (actual_label == expected_label)
                if passed:
                    n_pass += 1
                else:
                    n_fail += 1

                check_rows.append({
                    "seq_id": seq_id,
                    "mutation": mut,
                    "drug": drug,
                    "expected": "Resistant" if expected_label == 1 else "Susceptible",
                    "predicted": "Resistant" if actual_label == 1 else "Susceptible",
                    "passed": passed,
                    "confidence": confidence,
                    "ml_prob": ml_prob,
                    "rule_score": rule_score,
                })

    checks_df = pd.DataFrame(check_rows)
    checks_path = os.path.join(TABLES_DIR, "known_mutation_checks.csv")
    checks_df.to_csv(checks_path, index=False)

    total_checked = n_pass + n_fail
    pass_rate = n_pass / total_checked * 100 if total_checked > 0 else 0

    print(f"    Total checks: {total_checked}  (skipped: {n_skip})")
    print(f"    Passed: {n_pass}  Failed: {n_fail}  Pass rate: {pass_rate:.1f}%")

    if n_fail > 0:
        print(f"\n    Failed checks:")
        for _, row in checks_df[~checks_df["passed"]].iterrows():
            print(f"      {row['seq_id']}  {row['mutation']} -> {row['drug']}: "
                  f"expected={row['expected']}, predicted={row['predicted']} "
                  f"(conf={row['confidence']}, ml={row['ml_prob']:.3f}, "
                  f"rules={row['rule_score']})")

    # ── 2. Concordance analysis (ML vs rules) ───────────────────────────────
    print(f"\n  ── ML vs Rules Concordance ──")

    concordance = pred_df.groupby("drug").apply(
        lambda g: pd.Series({
            "n_total": len(g),
            "n_agree": int((g["ml_label"] == g["rule_label"]).sum()),
            "n_disagree": int((g["ml_label"] != g["rule_label"]).sum()),
            "n_ml_resistant_rules_sus": int(
                ((g["ml_label"] == 1) & (g["rule_label"] == 0)).sum()),
            "n_ml_sus_rules_resistant": int(
                ((g["ml_label"] == 0) & (g["rule_label"] == 1)).sum()),
        })
    ).reset_index()

    conc_path = os.path.join(TABLES_DIR, "ml_rules_concordance.csv")
    concordance.to_csv(conc_path, index=False)

    for _, row in concordance.iterrows():
        pct = row["n_agree"] / row["n_total"] * 100
        print(f"    {row['drug']:4s}: {row['n_agree']}/{row['n_total']} agree "
              f"({pct:.1f}%)  disagree: {row['n_disagree']} "
              f"(ML+R-={row['n_ml_resistant_rules_sus']}, "
              f"ML-R+={row['n_ml_sus_rules_resistant']})")

    # ── 3. Confidence distribution ──────────────────────────────────────────
    print(f"\n  ── Confidence Distribution ──")

    conf_counts = pred_df.groupby(["drug", "confidence"]).size().reset_index(name="count")
    for drug in TARGET_DRUGS:
        drug_conf = conf_counts[conf_counts["drug"] == drug]
        parts = []
        for _, r in drug_conf.iterrows():
            parts.append(f"{r['confidence']}={r['count']}")
        print(f"    {drug:4s}: {', '.join(parts)}")

    # ── 4. Partial sequence impact ──────────────────────────────────────────
    print(f"\n  ── Partial Sequence Impact ──")
    partial = pred_df[pred_df["confidence"] == "Partial-seq"]
    n_partial_seqs = partial["seq_id"].nunique()
    print(f"    Sequences with >50% missing: {n_partial_seqs}")
    if n_partial_seqs > 0:
        partial_seqs = partial["seq_id"].unique()
        print(f"    These sequences have reduced prediction confidence.")
        print(f"    Lab sequences are partial RT (~200-260 aa vs 440 aa full RT).")

    # ── 5. Validation summary ───────────────────────────────────────────────
    summary_rows = []
    for drug in TARGET_DRUGS:
        drug_pred = pred_df[pred_df["drug"] == drug]
        drug_checks = checks_df[checks_df["drug"] == drug]
        drug_conc = concordance[concordance["drug"] == drug].iloc[0]

        n_resistant = int(drug_pred["hybrid_label"].sum())
        n_total = len(drug_pred)

        if len(drug_checks) > 0:
            drug_pass = int(drug_checks["passed"].sum())
            drug_total = len(drug_checks)
            drug_pass_rate = drug_pass / drug_total * 100
        else:
            drug_pass = drug_total = 0
            drug_pass_rate = np.nan

        summary_rows.append({
            "drug": drug,
            "n_sequences": n_total,
            "n_resistant": n_resistant,
            "resistance_rate": round(n_resistant / n_total * 100, 1),
            "known_checks_total": drug_total,
            "known_checks_passed": drug_pass,
            "known_check_pass_rate": round(drug_pass_rate, 1) if not np.isnan(drug_pass_rate) else None,
            "ml_rules_concordance": round(drug_conc["n_agree"] / drug_conc["n_total"] * 100, 1),
            "n_high_confidence": int((drug_pred["confidence"] == "High").sum()),
            "n_partial_seq": int((drug_pred["confidence"] == "Partial-seq").sum()),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(TABLES_DIR, "validation_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\n  Validation summary saved: {summary_path}")

    # ── 6. Text report ──────────────────────────────────────────────────────
    report_lines = [
        "=" * 60,
        "HIV-1 DRUG RESISTANCE PREDICTION — VALIDATION REPORT",
        "=" * 60,
        "",
        f"Total Pakistani sequences: {pred_df['seq_id'].nunique()}",
        f"  Lab sequences (Dr. Ali's lab): {pred_df[pred_df['source']=='lab']['seq_id'].nunique()}",
        f"  NCBI Pakistani sequences:     {pred_df[pred_df['source']=='ncbi']['seq_id'].nunique()}",
        "",
        "KNOWN MUTATION VALIDATION:",
        f"  Total checks: {total_checked}",
        f"  Passed: {n_pass}  Failed: {n_fail}  Pass rate: {pass_rate:.1f}%",
        "",
        "PER-DRUG SUMMARY:",
    ]

    for _, row in summary_df.iterrows():
        report_lines.append(
            f"  {row['drug']:4s}: {row['n_resistant']}/{row['n_sequences']} resistant "
            f"({row['resistance_rate']}%)  "
            f"checks: {row['known_checks_passed']}/{row['known_checks_total']} "
            f"({row['known_check_pass_rate']}%)  "
            f"concordance: {row['ml_rules_concordance']}%"
        )

    report_lines.extend([
        "",
        f"PARTIAL SEQUENCES: {n_partial_seqs} sequences have >50% missing positions",
        "  (reduced confidence — lab sequences are partial RT)",
        "",
        "CONFIDENCE BREAKDOWN:",
    ])

    for drug in TARGET_DRUGS:
        drug_conf = conf_counts[conf_counts["drug"] == drug]
        parts = [f"{r['confidence']}={r['count']}" for _, r in drug_conf.iterrows()]
        report_lines.append(f"  {drug:4s}: {', '.join(parts)}")

    report_lines.extend([
        "",
        "=" * 60,
        "Generated by step14_validate_results.py",
        "Author: Adeeba Fatima (M.Phil candidate, QAU)",
        "Supervisor: Dr. Muhammad Ali",
        "=" * 60,
    ])

    report_path = os.path.join(PRED_DIR, "validation_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    print(f"  Validation report saved: {report_path}")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step15_generate_figures.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
