#!/usr/bin/env python3
"""
STEP 05: Align Sequences to HXB2 RT and Encode
=================================================
Aligns each Pakistani protein sequence to the HXB2 RT reference sequence,
extracts mutations relative to HXB2, and encodes each sequence in the
Stanford P1-P560 ordinal format.

WHY THIS STEP EXISTS:
The Stanford HIVdb models expect sequences encoded as P1-P560, where each
position corresponds to a specific amino acid in the HXB2 reference
sequence (the standard HIV-1 lab strain). To use our Pakistani sequences
with these models, we need to:

1. ALIGN: Find where each Pakistani sequence matches the HXB2 RT reference
   (positions 1-440 of RT). This tells us which HXB2 positions are covered
   and what amino acid each position has.

2. EXTRACT MUTATIONS: Compare each position to HXB2. If position 103 is
   K in HXB2 but N in our sequence, that's the K103N mutation — a major
   NNRTI resistance mutation.

3. ENCODE: Convert to the P1-P560 ordinal format (0=WT, 1-20=amino acid,
   23=missing). Positions beyond the aligned region are marked as missing.

WHAT IS HXB2?
HXB2 is the standard HIV-1 reference sequence. Position numbers in all
drug resistance literature (K103N, M184V, etc.) refer to HXB2 coordinates.
Aligning to HXB2 ensures our position numbers match the published literature.

Usage:
    conda activate hiv_research
    python scripts/step05_align_and_encode.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import re
import warnings
import joblib

import pandas as pd
import numpy as np
from Bio.Align import PairwiseAligner

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

# ─── HXB2 RT REFERENCE SEQUENCE (440 amino acids) ────────────────────────────
# This is the canonical HIV-1 HXB2 reverse transcriptase protein sequence.
# All drug resistance mutation positions (K103N, M184V, etc.) are numbered
# relative to this sequence. Position 1 = P, position 103 = K, etc.

HXB2_RT_REF = (
    "PISPIETVPVKLKPGMDGPKVKQWPLTEEKIKALVEICTEMEKEGKISKIGPENPYNTPV"
    "FAIKKKDSTKWRKLVDFRELNKRTQDFWEVQLGIPHPAGLKKKKSVTVLDVGDAYFSVPL"
    "DEDFRKYTAFTIPSINNETPGIRYQYNVLPQGWKGSPAIFQSSMTKILEPFRKQNPDIVI"
    "YQYMDDLYVGSDLEIGQHRTKIEELRQHLLRWGLTTPDKKHQKEPPFLWMGYELHPDKWT"
    "VQPIVLPEKDSWTVNDIQKLVGKLNWASQIYPGIKVRQLCKLLRGTKALTEVIPLTEEAE"
    "LELAENREILKEPVHGVYYDPSKDLIAEIQKQGQGQWTYQIYQEPFKNLKTGKYARMRGA"
    "HTNDVKQLTEAVQKITTESIVIWGKTPKFKLPIQKETWETWWTEYWQATWIPEWEFVNTP"
    "PLVKLWYQLEKEPIVGAETF"
)

# ─── KEY RESISTANCE CODONS ───────────────────────────────────────────────────
# These are the positions where resistance mutations are known to occur.
# We track coverage at these positions to assess prediction confidence.

NRTI_KEY_POS = [41, 62, 65, 67, 69, 70, 74, 75, 77, 115, 151, 184, 210, 215, 219, 228]
NNRTI_KEY_POS = [100, 101, 103, 106, 108, 138, 179, 181, 188, 190, 225, 227, 230]

# ─── ORDINAL ENCODING (same as Step 02) ──────────────────────────────────────

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_NUM = {aa: i + 1 for i, aa in enumerate(AA_ORDER)}

def encode_aa(aa_char):
    if pd.isna(aa_char) or aa_char == "-" or aa_char == "":
        return 0
    if aa_char == ".":
        return 23
    if aa_char == "X":
        return 22
    if aa_char == "~":
        return 24
    if aa_char in AA_TO_NUM:
        return AA_TO_NUM[aa_char]
    return 21


# ─── ALIGNMENT ───────────────────────────────────────────────────────────────

def align_to_hxb2_rt(query_protein, hxb2_rt=HXB2_RT_REF):
    """Align a query protein sequence to the HXB2 RT reference.

    Uses local alignment (Smith-Waterman) to find the best matching region.
    Returns:
        rt_start: first HXB2 RT position covered (1-based)
        rt_end: last HXB2 RT position covered (1-based)
        muts: list of mutation strings (e.g., "K103N")
        score: alignment score (higher = better match)
    """
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -1
    aligner.match_score = 2
    aligner.mismatch_score = -1

    alignments = aligner.align(hxb2_rt, query_protein)
    if len(alignments) == 0:
        return None, None, [], 0.0

    aln = alignments[0]
    ref_start = int(aln.coordinates[0][0])
    ref_end = int(aln.coordinates[0][-1])
    rt_start = ref_start + 1  # Convert to 1-based
    rt_end = ref_end

    # Extract mutations by comparing each aligned position
    muts = []
    for block_idx in range(len(aln.coordinates[0]) - 1):
        r_s = int(aln.coordinates[0][block_idx])
        r_e = int(aln.coordinates[0][block_idx + 1])
        q_s = int(aln.coordinates[1][block_idx])
        q_e = int(aln.coordinates[1][block_idx + 1])
        ref_block = hxb2_rt[r_s:r_e]
        query_block = query_protein[q_s:q_e]
        for i in range(min(len(ref_block), len(query_block))):
            r = ref_block[i]
            q = query_block[i]
            if r != q:
                muts.append(f"{r}{r_s + i + 1}{q}")

    return rt_start, rt_end, muts, float(aln.score)


def encode_to_stanford_format(rt_start, rt_end, mutations, n_positions=560):
    """Encode aligned sequence into Stanford P1-P560 ordinal format.

    For each position 1-560:
    - If position is outside the aligned region → 23 (missing)
    - If position has a mutation → encode the mutant amino acid (1-20)
    - If position matches HXB2 → 0 (wild-type)
    """
    mut_lookup = {}
    for m in mutations:
        match = re.match(r"^([A-Z])(\d+)([A-Z])$", m)
        if match:
            pos = int(match.group(2))
            mut_aa = match.group(3)
            mut_lookup[pos] = mut_aa

    ordinal = {}
    for p in range(1, n_positions + 1):
        if rt_start is None or rt_end is None or p < rt_start or p > rt_end:
            ordinal[f"P{p}"] = 23  # Missing
        elif p in mut_lookup:
            ordinal[f"P{p}"] = encode_aa(mut_lookup[p])  # Mutation
        else:
            ordinal[f"P{p}"] = 0  # Wild-type

    return ordinal


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 05: Align to HXB2 RT and Encode")
    print("=" * 60)

    # Load combined protein sequences from Step 04
    fasta_path = os.path.join(INPUT_DIR, "pakistani_all_protein.fasta")
    from Bio import SeqIO
    records = list(SeqIO.parse(fasta_path, "fasta"))
    print(f"  Loaded {len(records)} sequences from {os.path.basename(fasta_path)}")

    ordinal_rows = []
    summary_rows = []
    mutation_rows = []

    print(f"\n  Aligning {len(records)} sequences to HXB2 RT reference...")

    for idx, record in enumerate(records):
        accession = record.id.split(".")[0]
        source = "lab" if "source=lab" in record.description else "ncbi"
        aa_seq = str(record.seq).upper().replace("-", "").replace(".", "")

        rt_start, rt_end, muts, score = align_to_hxb2_rt(aa_seq)

        if rt_start is None:
            print(f"    {accession}: ALIGNMENT FAILED")
            continue

        ordinal = encode_to_stanford_format(rt_start, rt_end, muts)

        # Compute coverage statistics
        n_wt = sum(1 for v in ordinal.values() if v == 0)
        n_mut = sum(1 for v in ordinal.values() if 1 <= v <= 20)
        n_missing = sum(1 for v in ordinal.values() if v == 23)
        missing_pct = 100 * n_missing / 560

        nrti_cov = sum(1 for p in NRTI_KEY_POS if ordinal.get(f"P{p}", 23) != 23)
        nnrti_cov = sum(1 for p in NNRTI_KEY_POS if ordinal.get(f"P{p}", 23) != 23)

        # Store ordinal row (for feature engineering)
        row = {"SeqID": accession, "Source": source}
        row.update(ordinal)
        ordinal_rows.append(row)

        # Store summary
        summary_rows.append({
            "Accession": accession,
            "Source": source,
            "RT_Start": rt_start,
            "RT_End": rt_end,
            "Alignment_Score": round(score, 1),
            "N_Mutations": len(muts),
            "Mutations": ", ".join(muts) if muts else "None",
            "Positions_WT": n_wt,
            "Positions_Mutated": n_mut,
            "Positions_Missing": n_missing,
            "Missing_Pct": round(missing_pct, 1),
            "NRTI_Key_Covered": f"{nrti_cov}/{len(NRTI_KEY_POS)}",
            "NNRTI_Key_Covered": f"{nnrti_cov}/{len(NNRTI_KEY_POS)}",
        })

        # Store individual mutations
        for m in muts:
            match = re.match(r"^([A-Z])(\d+)([A-Z])$", m)
            if match:
                pos = int(match.group(2))
                mutation_rows.append({
                    "Accession": accession,
                    "Source": source,
                    "Mutation": m,
                    "Position": pos,
                    "Ref_AA": match.group(1),
                    "Mut_AA": match.group(3),
                    "Is_NRTI_Key": pos in NRTI_KEY_POS,
                    "Is_NNRTI_Key": pos in NNRTI_KEY_POS,
                })

        status = "✓" if missing_pct < 50 else "⚠"
        print(f"    {status} {accession} ({source}): RT {rt_start}-{rt_end}, "
              f"{len(muts)} muts, {missing_pct:.1f}% missing")

    # Save ordinal-encoded feature matrix
    feature_df = pd.DataFrame(ordinal_rows)
    feature_path = os.path.join(OUTPUT_DIR, "pakistani_ordinal_encoded.csv")
    feature_df.to_csv(feature_path, index=False)
    print(f"\n  Ordinal-encoded matrix saved: {feature_path}")
    print(f"    Shape: {feature_df.shape}")

    # Save as joblib for downstream steps
    joblib_path = os.path.join(OUTPUT_DIR, "pakistani_ordinal.joblib")
    joblib.dump(feature_df, joblib_path)

    # Save summary
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(OUTPUT_DIR, "pakistani_alignment_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  Alignment summary saved: {summary_path}")

    # Save mutation table
    mut_df = pd.DataFrame(mutation_rows)
    mut_path = os.path.join(OUTPUT_DIR, "pakistani_mutations.csv")
    mut_df.to_csv(mut_path, index=False)
    print(f"  Mutation table saved: {mut_path} ({len(mut_df)} mutations)")

    # Print summary statistics
    lab_seqs = summary_df[summary_df["Source"] == "lab"]
    ncbi_seqs = summary_df[summary_df["Source"] == "ncbi"]
    print(f"\n  Summary:")
    print(f"    Lab sequences:  {len(lab_seqs)} (avg {lab_seqs['N_Mutations'].mean():.1f} mutations each)")
    print(f"    NCBI sequences: {len(ncbi_seqs)} (avg {ncbi_seqs['N_Mutations'].mean():.1f} mutations each)")

    # Show key resistance mutations found
    key_muts = mut_df[mut_df["Is_NRTI_Key"] | mut_df["Is_NNRTI_Key"]]
    if len(key_muts) > 0:
        print(f"\n  Key resistance codon mutations found ({len(key_muts)}):")
        for _, row in key_muts.iterrows():
            print(f"    {row['Accession']} ({row['Source']}): {row['Mutation']} "
                  f"({'NRTI' if row['Is_NRTI_Key'] else 'NNRTI'} key codon)")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step06_engineer_features.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
