#!/usr/bin/env python3
"""
STEP 02: Load and Encode Stanford HIVdb Data
===============================================
Loads the Stanford HIVdb NRTI and NNRTI datasets, ordinal-encodes the
P1-P560 position columns, and binarizes the drug fold-change labels into
susceptible (0) / resistant (1) using published biological cutoffs.

WHY THIS STEP EXISTS:
The Stanford HIVdb is the world's largest public database of HIV-1
drug resistance data with REAL phenotypic measurements (fold-change
values from lab assays). This is our training data — the only source
of ground-truth labels. Everything the ML models learn comes from here.

WHAT THE DATA LOOKS LIKE:
- Each row = one HIV-1 RT sequence from a patient isolate
- Columns: SeqID, PtID, Subtype, Method, ..., drug columns (fold-change),
  then P1-P560 (amino acid at each RT position relative to HXB2 reference)
- P1-P560 uses letter codes: "-" = wild-type, single letter = mutation,
  "." = missing data, "X" = unknown

ORDINAL ENCODING:
We convert letters to numbers so ML algorithms can process them:
  0  = wild-type ("-")
  1-20 = amino acids (A=1, C=2, D=3, ... Y=20)
  21 = mixture (e.g., "AC" = both A and C present)
  22 = unknown (X)
  23 = missing (.)
  24 = deletion (~)

LABEL BINARIZATION:
Fold-change (FC) measures how much more drug is needed to inhibit the
virus vs. wild-type. Higher FC = more resistant. We use biological
cutoffs published by Stanford HIVdb:
  FC >= cutoff → Resistant (label = 1)
  FC < cutoff  → Susceptible (label = 0)

Usage:
    conda activate hiv_research
    python scripts/step02_load_stanford_data.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import warnings
import joblib

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── ORDINAL ENCODING ────────────────────────────────────────────────────────
# Maps each amino acid letter to a number. This is the standard Stanford
# encoding used in published ML studies.

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"  # 20 standard amino acids
AA_TO_NUM = {aa: i + 1 for i, aa in enumerate(AA_ORDER)}

def encode_aa(aa_char):
    """Convert a single amino acid letter to its ordinal number."""
    if pd.isna(aa_char) or aa_char == "-" or aa_char == "":
        return 0   # Wild-type (matches HXB2 reference)
    if aa_char == ".":
        return 23  # Missing data (position not covered by sequencing)
    if aa_char == "X":
        return 22  # Unknown amino acid
    if aa_char == "~":
        return 24  # Deletion
    if aa_char in AA_TO_NUM:
        return AA_TO_NUM[aa_char]  # Specific mutation (1-20)
    return 21  # Mixture (e.g., "AC", "RY" — multiple amino acids at one position)

# ─── DRUG CUTOFFS ────────────────────────────────────────────────────────────
# Biological cutoffs: fold-change values at or above which the virus is
# considered resistant to that drug. These match Stanford HIVdb published
# values and the existing pipeline.

NRTI_CUTOFFS = {
    "3TC": 10.0,   # Lamivudine — higher cutoff (M184V alone gives moderate FC)
    "AZT": 3.5,    # Zidovudine
    "TDF": 3.5,    # Tenofovir
}

NNRTI_CUTOFFS = {
    "EFV": 3.5,    # Efavirenz
    "NVP": 3.5,    # Nevirapine
}

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
DRUG_NAMES = {
    "TDF": "Tenofovir", "3TC": "Lamivudine", "AZT": "Zidovudine",
    "EFV": "Efavirenz", "NVP": "Nevirapine",
}
DRUG_CLASS = {
    "TDF": "NRTI", "3TC": "NRTI", "AZT": "NRTI",
    "EFV": "NNRTI", "NVP": "NNRTI",
}


# ─── LOAD AND ENCODE ─────────────────────────────────────────────────────────

def load_and_encode_dataset(filepath, drug_cutoffs, dataset_name):
    """Load a Stanford dataset, ordinal-encode positions, binarize labels.

    Returns a dict: {drug: {"X": encoded_matrix, "y": labels, "subtypes": array,
                             "n_total": int, "n_resistant": int}}
    """
    print(f"\n  Loading {dataset_name} from {os.path.basename(filepath)}...")
    df = pd.read_csv(filepath, sep="\t", low_memory=False)
    print(f"    Shape: {df.shape[0]} sequences × {df.shape[1]} columns")

    # Identify position columns (P1, P2, ..., P560)
    pos_cols = [c for c in df.columns if c.startswith("P") and c[1:].isdigit()]
    print(f"    Position columns: {len(pos_cols)} (P1–P{len(pos_cols)})")

    # Ordinal-encode all position columns
    # .map(encode_aa) applies encode_aa to every cell in the position columns
    X_ordinal = df[pos_cols].map(encode_aa).values  # numpy array: (n_seqs, 560)
    print(f"    Encoded matrix: {X_ordinal.shape}")

    # Get subtype annotations
    subtypes = df["Subtype"].values

    # Binarize labels for each drug
    drug_data = {}
    for drug, cutoff in drug_cutoffs.items():
        # Convert fold-change column to numeric (some values may be "NA")
        fc = pd.to_numeric(df[drug], errors="coerce")
        mask = fc.notna()  # Only keep sequences with a valid fold-change measurement

        y = (fc[mask] >= cutoff).astype(int).values  # 1 = Resistant, 0 = Susceptible
        X = X_ordinal[mask.values]
        sub = subtypes[mask.values]

        n_total = len(y)
        n_resistant = int(y.sum())
        resistance_rate = 100 * n_resistant / n_total if n_total > 0 else 0

        print(f"    {drug}: {n_total} sequences, {n_resistant} resistant "
              f"({resistance_rate:.1f}%), cutoff={cutoff}")

        drug_data[drug] = {
            "X": X,
            "y": y,
            "subtypes": sub,
            "pos_cols": pos_cols,
            "n_total": n_total,
            "n_resistant": n_resistant,
            "cutoff": cutoff,
        }

    return drug_data


def main():
    print("=" * 60)
    print("STEP 02: Load and Encode Stanford HIVdb Data")
    print("=" * 60)

    # Load NRTI dataset (contains TDF, 3TC, AZT labels)
    nrti_path = os.path.join(DATA_DIR, "NRTI_dataset_complete.txt")
    nrti_data = load_and_encode_dataset(nrti_path, NRTI_CUTOFFS, "NRTI")

    # Load NNRTI dataset (contains EFV, NVP labels)
    nnrti_path = os.path.join(DATA_DIR, "NNRTI_dataset_complete.txt")
    nnrti_data = load_and_encode_dataset(nnrti_path, NNRTI_CUTOFFS, "NNRTI")

    # Combine into one dict keyed by drug
    all_drug_data = {}
    for drug in ["TDF", "3TC", "AZT"]:
        all_drug_data[drug] = nrti_data[drug]
    for drug in ["EFV", "NVP"]:
        all_drug_data[drug] = nnrti_data[drug]

    # Save everything as a single joblib file for downstream steps
    output_path = os.path.join(OUTPUT_DIR, "stanford_encoded.joblib")
    joblib.dump(all_drug_data, output_path)
    print(f"\n  Saved encoded data to: {output_path}")
    print(f"  File size: {os.path.getsize(output_path) / (1024*1024):.1f} MB")

    # Print summary table
    print(f"\n  {'Drug':<6} {'Name':<12} {'Class':<6} {'Total':>6} {'Resist':>7} {'Rate':>6} {'Cutoff':>7}")
    print(f"  {'-'*50}")
    for drug in TARGET_DRUGS:
        d = all_drug_data[drug]
        rate = 100 * d["n_resistant"] / d["n_total"]
        print(f"  {drug:<6} {DRUG_NAMES[drug]:<12} {DRUG_CLASS[drug]:<6} "
              f"{d['n_total']:>6} {d['n_resistant']:>7} {rate:>5.1f}% {d['cutoff']:>7.1f}")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step03_analyze_subtype_bias.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
