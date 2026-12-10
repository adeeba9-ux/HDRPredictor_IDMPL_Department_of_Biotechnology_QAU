#!/usr/bin/env python3
"""
STEP 07: Prepare Training Data with Subtype-Aware Weighting
=============================================================
Prepares the final training datasets by applying subtype-aware sample
weights and creating subtype-aware train/test splits and CV folds.

WHY THIS STEP EXISTS:
Stanford training data is 95% subtype B. If we train without correction,
the model will overfit to subtype B patterns. We fix this with two strategies:

1. SAMPLE WEIGHTING:
   Each training sample gets a weight inversely proportional to its subtype's
   frequency. Subtype B sequences (common) get lower weights; non-B sequences
   (rare) get higher weights. This way the model pays more attention to non-B
   sequences without throwing away the valuable B data.

   Formula: weight_i = n_total / (n_subtypes x count(subtype_i))
   - A subtype B sequence might get weight ~1.0
   - A non-B sequence might get weight ~5-20 (depending on rarity)

2. SUBTYPE-AWARE TRAIN/TEST SPLIT:
   We split subtype B and non-B groups separately, stratifying by resistance
   label within each group. This guarantees that non-B sequences appear in
   both the training and held-out test sets, so we can measure generalization
   to non-B subtypes (including A1, which dominates Pakistani HIV-1).

   Rare subtypes that have too few members in a label class to stratify
   are handled with a random-split fallback -- no crash.

3. SUBTYPE-AWARE CV FOLDS:
   We assign 5-fold cross-validation labels to the training set, again
   splitting B and non-B separately so every fold contains non-B sequences.

Usage:
    conda activate hiv_research
    python scripts/step07_prepare_training_data.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import warnings
import joblib

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
TEST_SIZE = 0.20       # Hold out 20% as final test set
N_CV_FOLDS = 5         # 5-fold cross-validation
RANDOM_STATE = 42
MAX_WEIGHT_RATIO = 20  # Cap non-B weight at 20x the B weight (prevents instability)


# ─── SAMPLE WEIGHTING ────────────────────────────────────────────────────────

def compute_subtype_weights(subtypes, max_ratio=MAX_WEIGHT_RATIO):
    """Compute sample weights inversely proportional to subtype frequency.

    WHY: Subtype B has ~5000 sequences; non-B subtypes have ~50-300.
    Without weighting, the model sees 50x more B examples and overfits
    to B patterns. Weighting makes each subtype contribute equally in
    aggregate, so the model learns resistance patterns that generalize
    across subtypes.

    Formula: weight = n_total / (n_unique_subtypes x count(subtype))

    CAP: The raw ratio can reach 400x+ because some subtypes have only
    a handful of sequences. That makes a single rare sequence as
    influential as 400 B sequences, which destabilises training. We cap
    the weight at max_ratio times the minimum (B) weight so the effect
    is strong but bounded.
    """
    subtype_series = pd.Series(subtypes)
    counts = subtype_series.value_counts()
    n_total = len(subtype_series)
    n_subtypes = len(counts)

    subtype_weights = {}
    for sub, count in counts.items():
        subtype_weights[sub] = n_total / (n_subtypes * count)

    # Cap: scale so the maximum weight is at most max_ratio x the minimum
    min_w = min(subtype_weights.values())
    for sub in subtype_weights:
        subtype_weights[sub] = min(subtype_weights[sub], min_w * max_ratio)

    sample_weights = np.array([subtype_weights[s] for s in subtypes])

    return sample_weights, subtype_weights


# ─── SUBTYPE-AWARE SPLIT ─────────────────────────────────────────────────────

def create_subtype_aware_split(X, y, subtypes, test_size=TEST_SIZE,
                               random_state=RANDOM_STATE):
    """Create a train/test split that guarantees both B and non-B sequences
    appear in train and test, with label stratification within each group.

    WHY NOT a single StratifiedShuffleSplit on subtype+label:
    Some rare subtypes (e.g. A1) have only 1-2 members in a given label
    class. StratifiedShuffleSplit requires >= 2 members per stratum, so it
    crashes. By splitting B and non-B separately we avoid that constraint
    while still ensuring subtype diversity in both splits.

    For each group (B, non-B):
      - If both label classes have >= 2 members: stratify by label.
      - Otherwise (too few in one class): random split with fallback.
    """
    rng = np.random.RandomState(random_state)

    is_b = (subtypes == "B")
    is_nonb = ~is_b

    train_indices = []
    test_indices = []

    for mask, group_name in [(is_b, "B"), (is_nonb, "non-B")]:
        indices = np.where(mask)[0]
        if len(indices) == 0:
            continue

        y_sub = y[indices]
        n = len(indices)
        n_test = max(1, int(round(n * test_size)))
        n_train = n - n_test

        # Check if stratification is feasible (need >= 2 per class, >= 2 classes)
        unique_labels, label_counts = np.unique(y_sub, return_counts=True)

        if len(unique_labels) >= 2 and label_counts.min() >= 2 and n_train >= 1 and n_test >= 1:
            sss = StratifiedShuffleSplit(
                n_splits=1, test_size=test_size, random_state=random_state
            )
            sub_train_rel, sub_test_rel = next(sss.split(np.zeros(n), y_sub))
            train_indices.extend(indices[sub_train_rel])
            test_indices.extend(indices[sub_test_rel])
        else:
            # Fallback: random split (handles rare-subtype edge cases)
            shuffled = rng.permutation(n)
            test_idx_rel = shuffled[:n_test]
            train_idx_rel = shuffled[n_test:]
            train_indices.extend(indices[train_idx_rel])
            test_indices.extend(indices[test_idx_rel])

    train_indices = np.array(sorted(train_indices))
    test_indices = np.array(sorted(test_indices))

    return train_indices, test_indices


# ─── CV FOLD ASSIGNMENT ──────────────────────────────────────────────────────

def assign_cv_folds(y_train, sub_train, n_folds=N_CV_FOLDS,
                    random_state=RANDOM_STATE):
    """Assign 5-fold CV labels to training samples.

    Splits B and non-B separately so every fold contains non-B sequences.
    Stratifies by label within each group when feasible; falls back to
    random assignment otherwise.

    Returns an array of fold assignments (0 to n_folds-1) aligned with
    the training-set index order.
    """
    rng = np.random.RandomState(random_state)
    n = len(y_train)
    fold_ids = np.full(n, -1, dtype=int)

    is_b = (sub_train == "B")
    is_nonb = ~is_b

    for mask, group_name in [(is_b, "B"), (is_nonb, "non-B")]:
        indices = np.where(mask)[0]
        if len(indices) == 0:
            continue

        y_sub = y_train[indices]
        unique_labels, label_counts = np.unique(y_sub, return_counts=True)

        if len(unique_labels) >= 2 and label_counts.min() >= n_folds:
            # Stratified K-fold by label
            skf = StratifiedKFold(
                n_splits=n_folds, shuffle=True, random_state=random_state
            )
            for fold_id, (_, test_idx_rel) in enumerate(
                skf.split(np.zeros(len(indices)), y_sub)
            ):
                fold_ids[indices[test_idx_rel]] = fold_id
        else:
            # Fallback: random fold assignment
            shuffled = rng.permutation(len(indices))
            fold_size = len(indices) // n_folds
            for fold_id in range(n_folds):
                start = fold_id * fold_size
                end = (fold_id + 1) * fold_size if fold_id < n_folds - 1 else len(indices)
                fold_ids[indices[shuffled[start:end]]] = fold_id

    # Safety: any unassigned samples go to fold 0
    fold_ids[fold_ids == -1] = 0

    return fold_ids


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 07: Prepare Training Data with Subtype-Aware Weighting")
    print("=" * 60)

    # Load engineered features from Step 06
    stanford_path = os.path.join(INPUT_DIR, "stanford_engineered_features.joblib")
    drug_data = joblib.load(stanford_path)
    print(f"  Loaded engineered features from: {stanford_path}")

    print(f"\n  Preparing {len(TARGET_DRUGS)} drug datasets...")

    for drug in TARGET_DRUGS:
        d = drug_data[drug]
        X = np.asarray(d["X_engineered"])
        y = np.asarray(d["y"])
        subtypes = np.asarray(d["subtypes"])
        feature_names = d["feature_names"]

        # 1. Compute subtype-aware sample weights
        sample_weights, subtype_weights = compute_subtype_weights(subtypes)

        # 2. Create subtype-aware train/test split
        train_idx, test_idx = create_subtype_aware_split(X, y, subtypes)

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        w_train = sample_weights[train_idx]
        sub_train = subtypes[train_idx]
        sub_test = subtypes[test_idx]

        # 3. Assign CV folds to training set
        cv_folds = assign_cv_folds(y_train, sub_train)

        # ── Statistics ────────────────────────────────────────────────────
        n_train_b = int((sub_train == "B").sum())
        n_train_nonb = int((sub_train != "B").sum())
        n_test_b = int((sub_test == "B").sum())
        n_test_nonb = int((sub_test != "B").sum())

        b_weight = float(np.mean(w_train[sub_train == "B"])) if n_train_b > 0 else 0.0
        nonb_weight = float(np.mean(w_train[sub_train != "B"])) if n_train_nonb > 0 else 0.0

        # Non-B subtype breakdown in test set
        nonb_test_subtypes = pd.Series(sub_test[sub_test != "B"]).value_counts()

        print(f"\n    {drug}:")
        print(f"      Train: {len(y_train)} seqs ({n_train_b} B, {n_train_nonb} non-B, "
              f"{int(y_train.sum())} resistant)")
        print(f"      Test:  {len(y_test)} seqs ({n_test_b} B, {n_test_nonb} non-B, "
              f"{int(y_test.sum())} resistant)")
        print(f"      Weights: B={b_weight:.2f}, non-B={nonb_weight:.2f} "
              f"(non-B weighted {nonb_weight/b_weight:.1f}x higher)" if b_weight > 0 else
              f"      Weights: B=N/A, non-B={nonb_weight:.2f}")
        if n_test_nonb > 0:
            top_nonb = nonb_test_subtypes.head(3)
            nonb_str = ", ".join([f"{s}={c}" for s, c in top_nonb.items()])
            print(f"      Non-B in test: {nonb_str}"
                  + (" ..." if len(nonb_test_subtypes) > 3 else ""))

        # Check fold distribution
        fold_nonb = [int((sub_train[cv_folds == f] != "B").sum()) for f in range(N_CV_FOLDS)]
        print(f"      CV folds non-B per fold: {fold_nonb}")

        # ── Store in drug_data ────────────────────────────────────────────
        d["X_train"] = X_train
        d["y_train"] = y_train
        d["w_train"] = w_train
        d["sub_train"] = sub_train
        d["X_test"] = X_test
        d["y_test"] = y_test
        d["sub_test"] = sub_test
        d["cv_folds"] = cv_folds
        d["sample_weights"] = sample_weights
        d["subtype_weights"] = subtype_weights
        d["train_idx"] = train_idx
        d["test_idx"] = test_idx

    # Save prepared data
    output_path = os.path.join(OUTPUT_DIR, "stanford_training_ready.joblib")
    joblib.dump(drug_data, output_path)
    print(f"\n  Prepared training data saved: {output_path}")
    print(f"  File size: {os.path.getsize(output_path) / (1024*1024):.1f} MB")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step08_train_models.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
