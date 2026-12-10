#!/usr/bin/env python3
"""
STEP 06: Engineer Subtype-Agnostic Features
=============================================
Creates the feature matrices that replace the old 560-position ordinal
encoding with subtype-agnostic features. This is THE KEY STEP for removing
subtype bias.

WHY THIS STEP EXISTS:
The previous approach used all 560 RT positions as features. The problem:
most of those 560 positions contain subtype-specific background polymorphisms
(variations that differ between subtypes but don't affect drug resistance).
The model learned "subtype B background = resistance" because 95% of
resistant training examples are subtype B. Pakistani A1 sequences have
different backgrounds, so the model didn't recognize them as resistant.

THE SOLUTION — Two types of subtype-agnostic features:

1. BINARY MUTATION FEATURES (~80 features):
   One feature per known resistance mutation. B_K103N = 1 if the sequence
   has asparagine (N) at position 103, 0 otherwise. This is completely
   subtype-agnostic — K103N means the same thing whether the sequence is
   B, A1, C, or CRF02_AG. The model learns "K103N causes EFV resistance"
   not "subtype B background causes EFV resistance."

2. KEY CODON ORDINAL FEATURES (~29 features):
   The ordinal-encoded amino acid at each key resistance position
   (16 NRTI + 13 NNRTI positions). This captures what amino acid is
   present at each resistance-relevant position, including mutations
   not in our binary list. Focused on resistance, not background.

Combined: ~109 features instead of 560. Every feature is resistance-relevant.

Usage:
    conda activate hiv_research
    python scripts/step06_engineer_features.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import re
import warnings
import joblib

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
DRUG_CLASS = {"TDF": "NRTI", "3TC": "NRTI", "AZT": "NRTI", "EFV": "NNRTI", "NVP": "NNRTI"}

# ─── KEY RESISTANCE POSITIONS ────────────────────────────────────────────────
# These are the codons where drug resistance mutations are known to occur.
# We create ordinal features for these positions only (not all 560).

NRTI_KEY_POS = [41, 62, 65, 67, 69, 70, 74, 75, 77, 115, 151, 184, 210, 215, 219, 228]
NNRTI_KEY_POS = [100, 101, 103, 106, 108, 138, 179, 181, 188, 190, 225, 227, 230]
ALL_KEY_POS = sorted(set(NRTI_KEY_POS + NNRTI_KEY_POS))

# ─── KNOWN RESISTANCE MUTATIONS (for binary features) ────────────────────────
# Comprehensive list of HIV-1 RT resistance mutations from Stanford HIVdb.
# Each entry is "RefAA Position MutAA" (e.g., "K103N" means K→N at pos 103).
# These are the mutations with published penalty scores in Stanford HIVdb.

NRTI_MUTATIONS = [
    # Position 41
    "M41L",
    # Position 62
    "A62V",
    # Position 65
    "K65R", "K65E", "K65N",
    # Position 67
    "D67N", "D67E", "D67G", "D67H", "D67S",
    # Position 69
    "T69D", "T69N", "T69I", "T69S",
    # Position 70
    "K70R", "K70E", "K70G", "K70Q", "K70T",
    # Position 74
    "L74V", "L74I",
    # Position 75
    "V75I", "V75T", "V75M", "V75A", "V75S",
    # Position 77
    "F77L",
    # Position 115
    "Y115F", "Y115H",
    # Position 116
    "F116Y",
    # Position 151
    "Q151M",
    # Position 184
    "M184V", "M184I",
    # Position 208
    "H208Y",
    # Position 210
    "L210W", "L210S",
    # Position 215
    "T215Y", "T215F", "T215I", "T215S", "T215C", "T215D", "T215E",
    # Position 219
    "K219Q", "K219E", "K219N", "K219R", "K219H",
]

NNRTI_MUTATIONS = [
    # Position 100
    "L100I",
    # Position 101
    "K101E", "K101P", "K101H", "K101Q",
    # Position 103
    "K103N", "K103S",
    # Position 106
    "V106A", "V106M",
    # Position 108
    "V108I",
    # Position 138
    "E138A", "E138G", "E138K", "E138Q", "E138R",
    # Position 179
    "V179D", "V179F", "V179I", "V179T",
    # Position 181
    "Y181C", "Y181I", "Y181V",
    # Position 188
    "Y188C", "Y188H", "Y188L", "Y188S",
    # Position 190
    "G190A", "G190C", "G190E", "G190Q", "G190R", "G190S", "G190T",
    # Position 221
    "H221Y",
    # Position 225
    "P225H",
    # Position 227
    "F227C",
    # Position 230
    "M230L", "M230I",
    # Position 236
    "P236L",
    # Position 238
    "K238T", "K238N",
]

ALL_MUTATIONS = NRTI_MUTATIONS + NNRTI_MUTATIONS

# ─── ORDINAL ENCODING (same as Steps 02 and 05) ──────────────────────────────

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_NUM = {aa: i + 1 for i, aa in enumerate(AA_ORDER)}


# ─── FEATURE ENGINEERING ─────────────────────────────────────────────────────

def create_binary_features(ordinal_df, pos_cols):
    """Create binary mutation features from ordinal-encoded positions.

    For each known resistance mutation (e.g., K103N):
    - Look up the ordinal value at that position (e.g., P103)
    - Check if it matches the mutant amino acid's ordinal code
    - B_K103N = 1 if match, 0 otherwise

    This is subtype-agnostic: it only asks "is K103N present?"
    regardless of what else is in the sequence.
    """
    binary_dict = {}

    for mut in ALL_MUTATIONS:
        match = re.match(r'^([A-Z])(\d+)([A-Z])$', mut)
        if not match:
            continue
        pos = int(match.group(2))
        mut_aa = match.group(3)
        col = f"P{pos}"

        if col not in ordinal_df.columns:
            binary_dict[f"B_{mut}"] = 0
            continue

        # The mutant amino acid's ordinal code
        target_val = AA_TO_NUM.get(mut_aa, -1)

        # Binary: 1 if ordinal value at this position equals the mutant AA code
        binary_dict[f"B_{mut}"] = (ordinal_df[col] == target_val).astype(int).values

    return pd.DataFrame(binary_dict, index=ordinal_df.index)


def create_key_codon_features(ordinal_df, pos_cols):
    """Create ordinal features for key resistance codons only.

    Instead of using all 560 positions, we use only the ~29 positions
    where resistance mutations occur. This eliminates background noise
    from subtype-specific polymorphisms at non-resistance positions.
    """
    key_cols = [f"P{p}" for p in ALL_KEY_POS if f"P{p}" in ordinal_df.columns]
    return ordinal_df[key_cols].copy()


def engineer_features_for_stanford(drug_data):
    """Engineer features for Stanford training data (per drug).

    Returns updated drug_data dict with 'X_engineered' and 'feature_names'.
    """
    print("\n  Engineering features for Stanford training data...")

    for drug in TARGET_DRUGS:
        d = drug_data[drug]
        X_ordinal = d["X"]  # (n_seqs, 560) numpy array
        pos_cols = d["pos_cols"]

        # Create a DataFrame from the ordinal matrix for feature engineering
        ordinal_df = pd.DataFrame(X_ordinal, columns=pos_cols)

        # Binary mutation features
        binary_df = create_binary_features(ordinal_df, pos_cols)

        # Key codon ordinal features
        key_codon_df = create_key_codon_features(ordinal_df, pos_cols)

        # Combine: binary + key codon ordinal
        X_engineered = np.hstack([binary_df.values, key_codon_df.values])
        feature_names = list(binary_df.columns) + list(key_codon_df.columns)

        d["X_engineered"] = X_engineered
        d["feature_names"] = feature_names
        d["n_binary"] = len(binary_df.columns)
        d["n_key_codon"] = len(key_codon_df.columns)

        # Count how many binary features are active in training data
        binary_sums = binary_df.sum()
        n_active = (binary_sums > 0).sum()

        print(f"    {drug}: {X_engineered.shape[1]} features "
              f"({d['n_binary']} binary + {d['n_key_codon']} key codon), "
              f"{n_active}/{d['n_binary']} binary features active in training")

    return drug_data


def engineer_features_for_pakistani(ordinal_df):
    """Engineer features for Pakistani sequences."""
    print("\n  Engineering features for Pakistani sequences...")

    pos_cols = [c for c in ordinal_df.columns if c.startswith("P") and c[1:].isdigit()]

    # Binary mutation features
    binary_df = create_binary_features(ordinal_df, pos_cols)

    # Key codon ordinal features
    key_codon_df = create_key_codon_features(ordinal_df, pos_cols)

    # Combine
    X_engineered = np.hstack([binary_df.values, key_codon_df.values])
    feature_names = list(binary_df.columns) + list(key_codon_df.columns)

    print(f"    {len(ordinal_df)} sequences × {X_engineered.shape[1]} features "
          f"({len(binary_df.columns)} binary + {len(key_codon_df.columns)} key codon)")

    # Show which resistance mutations are found in Pakistani sequences
    binary_sums = binary_df.sum()
    active_muts = binary_sums[binary_sums > 0].sort_values(ascending=False)
    if len(active_muts) > 0:
        print(f"\n    Resistance mutations found in Pakistani sequences:")
        for mut_name, count in active_muts.items():
            mut = mut_name.replace("B_", "")
            print(f"      {mut}: {count} sequences")

    return X_engineered, feature_names, binary_df, key_codon_df


def main():
    print("=" * 60)
    print("STEP 06: Engineer Subtype-Agnostic Features")
    print("=" * 60)

    print(f"\n  Binary mutation features: {len(ALL_MUTATIONS)} "
          f"({len(NRTI_MUTATIONS)} NRTI + {len(NNRTI_MUTATIONS)} NNRTI)")
    print(f"  Key codon positions: {len(ALL_KEY_POS)} "
          f"({len(NRTI_KEY_POS)} NRTI + {len(NNRTI_KEY_POS)} NNRTI)")
    print(f"  Total features per sequence: {len(ALL_MUTATIONS) + len(ALL_KEY_POS)}")

    # 1. Engineer features for Stanford training data
    stanford_path = os.path.join(INPUT_DIR, "stanford_encoded.joblib")
    drug_data = joblib.load(stanford_path)
    drug_data = engineer_features_for_stanford(drug_data)

    # Save updated Stanford data with engineered features
    stanford_out = os.path.join(OUTPUT_DIR, "stanford_engineered_features.joblib")
    joblib.dump(drug_data, stanford_out)
    print(f"\n  Stanford engineered features saved: {stanford_out}")

    # 2. Engineer features for Pakistani sequences
    pakistani_path = os.path.join(INPUT_DIR, "pakistani_ordinal.joblib")
    pakistani_df = joblib.load(pakistani_path)
    X_pak, feat_names, binary_df, key_codon_df = engineer_features_for_pakistani(pakistani_df)

    # Save Pakistani engineered features
    pak_out = os.path.join(OUTPUT_DIR, "pakistani_engineered_features.joblib")
    joblib.dump({
        "X": X_pak,
        "feature_names": feat_names,
        "seq_ids": pakistani_df["SeqID"].values,
        "sources": pakistani_df["Source"].values if "Source" in pakistani_df.columns else None,
        "binary_df": binary_df,
        "key_codon_df": key_codon_df,
        "ordinal_df": pakistani_df,
    }, pak_out)
    print(f"\n  Pakistani engineered features saved: {pak_out}")

    # Save feature names for reference
    feat_path = os.path.join(OUTPUT_DIR, "feature_names.txt")
    with open(feat_path, "w") as f:
        f.write("\n".join(feat_names) + "\n")
    print(f"  Feature names saved: {feat_path}")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step07_prepare_training_data.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
