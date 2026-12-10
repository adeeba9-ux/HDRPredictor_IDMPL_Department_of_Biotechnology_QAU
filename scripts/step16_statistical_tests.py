#!/usr/bin/env python3
"""
STEP 16: Formal Statistical Tests
==================================
Runs the formal hypothesis tests promised in the thesis methodology
(RQ1-RQ4) on the saved pipeline outputs. Nothing here re-trains anything:
test-set predictions are regenerated from the saved models in
models/all_models/ and the saved test matrices in
data/processed/stanford_training_ready.joblib.

TESTS PERFORMED (alpha = 0.05, Bonferroni correction within each family):

  RQ1  Subtype generalization: per drug, is AUC on subtype B test sequences
       different from AUC on non-B test sequences?
       -> Two-independent-group DeLong z-test + bootstrap 95% CI of the
          difference (1,000 resamples).

  RQ2  Algorithm comparison: per drug, do RF / XGBoost / LASSO differ?
       -> DeLong pairwise AUC tests (correlated ROC curves, same test set;
          Sun & Xu fast algorithm) + Cochran's Q on per-sequence correctness
          at the 0.5 operating point, with pairwise McNemar follow-ups when
          Cochran's Q is significant.

  RQ3  Hybrid value: does the best ML model disagree with the Stanford rules
       on the test set? -> McNemar (exact binomial) per drug: best ML model
       at its optimized threshold vs rules binary call (score >= 10),
       recomputed from the binary mutation features via step12's engine.

  RQ4  Resistance patterns: (a) chi-square / Fisher exact test of
       subtype (B vs non-B) x resistance per drug on the training data;
       (b) Fisher exact test of source (lab vs NCBI) x resistance per drug
       on the 405 Pakistani hybrid predictions.

  Plus: bootstrap 95% confidence intervals (1,000 percentile resamples) for
  each best model's test AUC.

DEPENDENCIES: numpy, pandas, scipy, joblib, scikit-learn (all already in
the hiv_research conda environment). No statsmodels needed.

Usage:
    conda activate hiv_research
    python scripts/step16_statistical_tests.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
TABLES_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
PRED_DIR = os.path.join(PROJECT_ROOT, "results", "predictions")
ALL_MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "all_models")

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
ALGORITHMS = ["RF", "XGBoost", "LASSO"]
RANDOM_STATE = 42
N_BOOTSTRAP = 1000
ALPHA = 0.05

# Import the rules engine functions from Step 12 (same pattern as Step 13).
sys.path.insert(0, SCRIPT_DIR)
from step12_stanford_rules import (  # noqa: E402
    compute_drug_score, extract_mutations_from_features,
)

rng = np.random.default_rng(RANDOM_STATE)


# ─── DeLONG'S TEST (Sun & Xu fast algorithm) ─────────────────────────────────
# Reference: DeLong ER, DeLong DM, Clarke-Pearson DL (1988) Biometrics 44:837-845;
# fast implementation per Sun X, Xu W (2014) IEEE Signal Process Lett 21:1389-1393.

def compute_midrank(x):
    """Midranks of x (1-based), handling ties — the core of DeLong."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2


def fast_delong(predictions_sorted_transposed, label_1_count):
    """AUCs and DeLong covariance matrix for k classifiers.

    predictions_sorted_transposed : (k, n) array, each row a classifier's
        scores with ALL positive-label samples first.
    label_1_count : number of positive-label samples (m).
    Returns (aucs[k], cov[k,k]).
    """
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    k = predictions_sorted_transposed.shape[0]
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    tx = np.empty([k, m])
    ty = np.empty([k, n])
    tz = np.empty([k, m + n])
    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_paired(y_true, scores_a, scores_b):
    """DeLong test for two correlated ROC curves (same samples).
    Returns (auc_a, auc_b, z, p_two_sided)."""
    order = np.argsort(-y_true)  # positives first
    y = y_true[order]
    m = int(y.sum())
    preds = np.vstack([scores_a[order], scores_b[order]])
    aucs, cov = fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return aucs[0], aucs[1], 0.0, 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    return aucs[0], aucs[1], z, p


def delong_independent(y_a, scores_a, y_b, scores_b):
    """DeLong variance-based z-test for two INDEPENDENT groups
    (e.g., subtype B vs non-B AUC of the same model)."""
    def single_auc_var(y_true, s):
        order = np.argsort(-y_true)
        y = y_true[order]
        m = int(y.sum())
        aucs, cov = fast_delong(s[order][None, :], m)
        cov = np.atleast_2d(cov)  # np.cov returns a scalar when k=1
        return aucs[0], float(cov[0, 0])
    auc_a, var_a = single_auc_var(y_a, scores_a)
    auc_b, var_b = single_auc_var(y_b, scores_b)
    var = var_a + var_b
    if var <= 0:
        return auc_a, auc_b, 0.0, 1.0
    z = (auc_a - auc_b) / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    return auc_a, auc_b, z, p


# ─── McNEMAR / COCHRAN'S Q ───────────────────────────────────────────────────

def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test on paired correctness vectors.
    Returns (b, c, p) where b = A correct & B wrong, c = A wrong & B correct."""
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return b, c, 1.0
    p = 2 * stats.binom.cdf(min(b, c), n, 0.5)
    return b, c, min(p, 1.0)


def cochrans_q(correct_matrix):
    """Cochran's Q test on an (n_samples, k) boolean correctness matrix.
    Returns (Q, df, p)."""
    X = correct_matrix.astype(float)
    n, k = X.shape
    col_sums = X.sum(axis=0)
    row_sums = X.sum(axis=1)
    denom = k * row_sums.sum() - (row_sums ** 2).sum()
    if denom == 0:
        return 0.0, k - 1, 1.0
    Q = (k - 1) * (k * (col_sums ** 2).sum() - col_sums.sum() ** 2) / denom
    return Q, k - 1, stats.chi2.sf(Q, k - 1)


# ─── BOOTSTRAP ───────────────────────────────────────────────────────────────

def bootstrap_auc_ci(y_true, scores, n_boot=N_BOOTSTRAP):
    """Percentile bootstrap 95% CI for AUC."""
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], scores[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def bootstrap_auc_diff_ci(y_b, s_b, y_nb, s_nb, n_boot=N_BOOTSTRAP):
    """Percentile bootstrap 95% CI for (AUC_B - AUC_nonB)."""
    diffs = []
    for _ in range(n_boot):
        ib = rng.integers(0, len(y_b), len(y_b))
        inb = rng.integers(0, len(y_nb), len(y_nb))
        if len(np.unique(y_b[ib])) < 2 or len(np.unique(y_nb[inb])) < 2:
            continue
        diffs.append(roc_auc_score(y_b[ib], s_b[ib])
                     - roc_auc_score(y_nb[inb], s_nb[inb]))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ─── HELPERS ─────────────────────────────────────────────────────────────────

def bonferroni(pvals, alpha=ALPHA):
    """Return significance flags under Bonferroni within a family."""
    m = len(pvals)
    return [p < alpha / m for p in pvals]


def predict_all_models(drug, X_test):
    """Predict test-set probabilities with all three saved models."""
    probs = {}
    for algo in ALGORITHMS:
        model = joblib.load(os.path.join(ALL_MODELS_DIR, f"{drug}_{algo}.joblib"))
        probs[algo] = model.predict_proba(X_test)[:, 1]
    return probs


def rules_calls_on_test(drug, X_test, feature_names):
    """Recompute Stanford rules binary calls for every test sequence."""
    calls = []
    for row in X_test:
        muts = extract_mutations_from_features(row, feature_names)
        calls.append(compute_drug_score(muts, drug)["binary"])
    return np.array(calls)


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 16: Formal Statistical Tests (RQ1-RQ4)")
    print("=" * 60)

    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)

    data = joblib.load(os.path.join(INPUT_DIR, "stanford_training_ready.joblib"))
    best = pd.read_csv(os.path.join(TABLES_DIR, "best_models.csv"))
    best_algo = dict(zip(best["drug"], best["best_algorithm"]))
    thresholds = pd.read_csv(os.path.join(TABLES_DIR, "threshold_optimization.csv"))
    thr = dict(zip(thresholds["drug"], thresholds["optimal_threshold"]))

    delong_rows, cochran_rows, mcnemar_rows = [], [], []
    boot_rows, rq1_rows, rq4_rows = [], [], []

    for drug in TARGET_DRUGS:
        print(f"\n── {drug} ──")
        d = data[drug]
        X_test, y_test = d["X_test"], np.asarray(d["y_test"])
        sub_test = np.asarray(d["sub_test"])
        feature_names = d["feature_names"]

        probs = predict_all_models(drug, X_test)
        ba = best_algo[drug]
        print(f"  Best model: {ba}; predictions regenerated for 3 algorithms "
              f"on n={len(y_test)} test sequences")

        # ── RQ2a: DeLong pairwise AUC (correlated curves) ──
        pairs = [("RF", "XGBoost"), ("RF", "LASSO"), ("XGBoost", "LASSO")]
        pvals = []
        for a, b in pairs:
            auc_a, auc_b, z, p = delong_paired(y_test, probs[a], probs[b])
            pvals.append(p)
            delong_rows.append({"drug": drug, "comparison": f"{a} vs {b}",
                                "auc_1": round(auc_a, 4), "auc_2": round(auc_b, 4),
                                "z": round(z, 4), "p_value": p})
        for row, sig in zip(delong_rows[-3:], bonferroni(pvals)):
            row["significant_bonferroni"] = sig
        print(f"  DeLong: " + "; ".join(
            f"{r['comparison']} p={r['p_value']:.4f}" for r in delong_rows[-3:]))

        # ── RQ2b: Cochran's Q on correctness @ 0.5 ──
        correct = np.column_stack([(probs[a] >= 0.5).astype(int) == y_test
                                   for a in ALGORITHMS])
        Q, df_q, p_q = cochrans_q(correct)
        cochran_rows.append({"drug": drug, "Q": round(Q, 4), "df": df_q,
                             "p_value": p_q, "significant": p_q < ALPHA})
        print(f"  Cochran's Q = {Q:.3f} (df={df_q}), p = {p_q:.4f}")

        # ── RQ2c: McNemar follow-ups (only if Q significant) ──
        if p_q < ALPHA:
            mp = []
            for a, b in pairs:
                bb, cc, p_m = mcnemar_exact(correct[:, ALGORITHMS.index(a)],
                                            correct[:, ALGORITHMS.index(b)])
                mp.append(p_m)
                mcnemar_rows.append({"drug": drug, "family": "algorithm comparison @0.5",
                                     "comparison": f"{a} vs {b}", "b": bb, "c": cc,
                                     "p_value": p_m})
            for row, sig in zip(mcnemar_rows[-3:], bonferroni(mp)):
                row["significant_bonferroni"] = sig

        # ── RQ3: McNemar best-ML (optimized threshold) vs rules ──
        rules_bin = rules_calls_on_test(drug, X_test, feature_names)
        ml_bin = (probs[ba] >= thr[drug]).astype(int)
        b_, c_, p_r = mcnemar_exact(ml_bin == y_test, rules_bin == y_test)
        mcnemar_rows.append({"drug": drug, "family": "ML vs rules",
                             "comparison": f"{ba}@opt vs Stanford rules",
                             "b": b_, "c": c_, "p_value": p_r,
                             "significant_bonferroni": p_r < ALPHA})
        print(f"  McNemar ML vs rules: b={b_}, c={c_}, p = {p_r:.4f}")

        # ── RQ1: AUC_B vs AUC_nonB (best model) ──
        mask_b = sub_test == "B"
        y_b, s_b = y_test[mask_b], probs[ba][mask_b]
        y_nb, s_nb = y_test[~mask_b], probs[ba][~mask_b]
        auc_b, auc_nb, z1, p1 = delong_independent(y_b, s_b, y_nb, s_nb)
        lo, hi = bootstrap_auc_diff_ci(y_b, s_b, y_nb, s_nb)
        rq1_rows.append({"drug": drug, "model": ba,
                         "auc_b": round(auc_b, 4), "auc_nonb": round(auc_nb, 4),
                         "diff": round(auc_b - auc_nb, 4),
                         "diff_ci95": f"[{lo:.4f}, {hi:.4f}]",
                         "z": round(z1, 4), "p_value": p1,
                         "significant": p1 < ALPHA,
                         "n_b": int(mask_b.sum()), "n_nonb": int((~mask_b).sum())})
        print(f"  RQ1: AUC_B={auc_b:.4f} vs AUC_nonB={auc_nb:.4f}, p = {p1:.4f}")

        # ── Bootstrap CI for best-model test AUC ──
        lo_a, hi_a = bootstrap_auc_ci(y_test, probs[ba])
        boot_rows.append({"drug": drug, "model": ba,
                          "test_auc": round(roc_auc_score(y_test, probs[ba]), 4),
                          "ci95_lower": round(lo_a, 4), "ci95_upper": round(hi_a, 4),
                          "n_bootstrap": N_BOOTSTRAP})

        # ── RQ4a: subtype x resistance (training data) ──
        sub_all = np.asarray(d["subtypes"])
        y_all = np.asarray(d["y"])
        tab = pd.crosstab(sub_all == "B", y_all)
        chi2, p_c, _, expected = stats.chi2_contingency(tab)
        method = "chi-square"
        if (expected < 5).any():
            _, p_c = stats.fisher_exact(tab)
            method = "Fisher exact"
        rq4_rows.append({"analysis": "subtype vs resistance (training)",
                         "drug": drug, "test": method, "p_value": p_c,
                         "significant": p_c < ALPHA,
                         "table": "; ".join(f"{int(r[0])}/{int(r[1])}" for r in tab.values)})

    # ── RQ4b: source x resistance (Pakistani predictions) ──
    print("\n── RQ4b: source (lab vs NCBI) x resistance ──")
    preds = pd.read_csv(os.path.join(PRED_DIR, "pakistani_hybrid_predictions.csv"))
    for drug in TARGET_DRUGS:
        sub = preds[preds["drug"] == drug]
        tab = pd.crosstab(sub["source"], sub["hybrid_resistance"])
        if tab.shape != (2, 2):
            tab = tab.reindex(index=["lab", "ncbi"], columns=[0, 1], fill_value=0)
        _, p_f = stats.fisher_exact(tab)
        rq4_rows.append({"analysis": "source vs resistance (Pakistani)",
                         "drug": drug, "test": "Fisher exact", "p_value": p_f,
                         "significant": p_f < ALPHA,
                         "table": "; ".join(f"{int(r[0])}/{int(r[1])}" for r in tab.values)})

    # ── Save outputs ──
    pd.DataFrame(delong_rows).to_csv(
        os.path.join(TABLES_DIR, "statistical_tests_delong.csv"), index=False)
    pd.DataFrame(cochran_rows).to_csv(
        os.path.join(TABLES_DIR, "statistical_tests_cochran.csv"), index=False)
    pd.DataFrame(mcnemar_rows).to_csv(
        os.path.join(TABLES_DIR, "statistical_tests_mcnemar.csv"), index=False)
    pd.DataFrame(boot_rows).to_csv(
        os.path.join(TABLES_DIR, "statistical_tests_bootstrap_ci.csv"), index=False)
    pd.DataFrame(rq1_rows).to_csv(
        os.path.join(TABLES_DIR, "statistical_tests_subtype_auc.csv"), index=False)
    pd.DataFrame(rq4_rows).to_csv(
        os.path.join(TABLES_DIR, "statistical_tests_resistance_rates.csv"), index=False)

    # ── Plain-text report ──
    lines = ["=" * 62,
             "STEP 16 — FORMAL STATISTICAL TESTS REPORT",
             "=" * 62, "",
             "RQ1: Subtype generalization (AUC_B vs AUC_nonB, best model)"]
    for r in rq1_rows:
        lines.append(f"  {r['drug']}: {r['auc_b']} vs {r['auc_nonb']} "
                     f"(diff {r['diff']}, 95% CI {r['diff_ci95']}), p={r['p_value']:.4f} "
                     f"-> {'SIGNIFICANT' if r['significant'] else 'ns'}")
    lines += ["", "RQ2: Algorithm comparison (DeLong, Bonferroni within drug)"]
    for r in delong_rows:
        lines.append(f"  {r['drug']} {r['comparison']}: p={r['p_value']:.4f} "
                     f"-> {'SIGNIFICANT' if r['significant_bonferroni'] else 'ns'}")
    lines += ["", "RQ2: Cochran's Q (correctness @0.5)"]
    for r in cochran_rows:
        lines.append(f"  {r['drug']}: Q={r['Q']}, p={r['p_value']:.4f} "
                     f"-> {'SIGNIFICANT' if r['significant'] else 'ns'}")
    lines += ["", "RQ3: Best ML vs Stanford rules (McNemar exact)"]
    for r in mcnemar_rows:
        if r["family"] == "ML vs rules":
            lines.append(f"  {r['drug']} {r['comparison']}: b={r['b']}, c={r['c']}, "
                         f"p={r['p_value']:.4f} "
                         f"-> {'SIGNIFICANT' if r['significant_bonferroni'] else 'ns'}")
    lines += ["", "RQ4: Resistance-rate associations"]
    for r in rq4_rows:
        lines.append(f"  {r['analysis']} | {r['drug']}: {r['test']} p={r['p_value']:.4f} "
                     f"-> {'SIGNIFICANT' if r['significant'] else 'ns'}")
    lines += ["", "Bootstrap 95% CIs for best-model test AUCs"]
    for r in boot_rows:
        lines.append(f"  {r['drug']} ({r['model']}): AUC {r['test_auc']} "
                     f"[{r['ci95_lower']}, {r['ci95_upper']}]")
    lines += ["", "=" * 62,
              "Generated by step16_statistical_tests.py",
              "Author: Adeeba Fatima (M.Phil candidate, QAU)",
              "Supervisor: Dr. Muhammad Ali", "=" * 62]
    report = "\n".join(lines)
    with open(os.path.join(PRED_DIR, "statistical_tests_report.txt"), "w") as fh:
        fh.write(report)
    print("\n" + report)
    print("\nDone. Tables saved to results/tables/statistical_tests_*.csv")


if __name__ == "__main__":
    main()
