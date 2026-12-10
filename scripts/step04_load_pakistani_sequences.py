#!/usr/bin/env python3
"""
STEP 04: Load Pakistani HIV-1 Sequences
=========================================
Loads two sets of Pakistani HIV-1 sequences:
  1. Lab sequences (21 RT/pol sequences from Dr. Ali's lab at QAU/IDMPL)
  2. NCBI Pakistani genomes (60 full-length pol proteins from NCBI GenBank)

Translates nucleotide sequences to protein if needed, and saves a combined
protein FASTA file for downstream alignment.

WHY THIS STEP EXISTS:
These are the sequences we want to predict drug resistance for. They
represent the target population — Pakistani HIV-1 isolates, predominantly
subtype A1, that the Stanford-trained model has never seen.

The lab sequences are a NOVEL component of this thesis: they are Dr. Ali's
own patient isolates, collected in Pakistan during 2022-2023, and have
never been analyzed for drug resistance using machine learning.

The NCBI sequences are publicly available Pakistani HIV-1 genomes that
provide a broader picture of resistance in the Pakistani epidemic.

WHAT THE DATA LOOKS LIKE:
- Lab sequences: 21 FASTA files in data/raw/pol/, each containing one
  partial RT or pol nucleotide sequence (~600-800 bp)
- NCBI sequences: 1 FASTA file with 60 pol protein sequences (~1000 aa each)

Usage:
    conda activate hiv_research
    python scripts/step04_load_pakistani_sequences.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import io
import warnings

from Bio import SeqIO, Seq

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
LAB_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "pol")
NCBI_FASTA = os.path.join(PROJECT_ROOT, "data", "raw", "pakistani_ncbi",
                          "pakistani_ncbi_pol_protein.fasta")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def translate_nucleotide(nt_seq):
    """Translate a nucleotide sequence to protein, choosing the reading
    frame with the fewest stop codons.

    WHY: HIV-1 sequences from NCBI may be in any of 3 reading frames.
    We pick the frame that produces the longest open reading frame
    (fewest stop codons), which is the biological coding frame.
    """
    nt_seq = nt_seq.upper().replace("-", "").replace(".", "")
    best_aa = ""
    min_stops = float("inf")
    for frame in range(3):
        translated = str(Seq.Seq(nt_seq[frame:]).translate())
        n_stops = translated.count("*")
        if n_stops < min_stops:
            min_stops = n_stops
            best_aa = translated
    # Remove trailing stop codon if present
    if best_aa.endswith("*"):
        best_aa = best_aa[:-1]
    return best_aa


def is_nucleotide(seq_str):
    """Check if a sequence is nucleotide (DNA) or protein."""
    unique_chars = set(seq_str.upper().replace("-", "").replace(".", ""))
    return unique_chars.issubset(set("ACGTNRYSWKMBDHV"))


def load_lab_sequences():
    """Load all lab FASTA files from data/raw/pol/."""
    print("\n  Loading lab sequences from data/raw/pol/...")
    records = []
    for filename in sorted(os.listdir(LAB_DIR)):
        if not filename.endswith(".fasta"):
            continue
        filepath = os.path.join(LAB_DIR, filename)
        for record in SeqIO.parse(filepath, "fasta"):
            accession = record.id.split(".")[0]
            seq_str = str(record.seq).upper()

            if is_nucleotide(seq_str):
                aa_seq = translate_nucleotide(seq_str)
                seq_type = "nucleotide"
            else:
                aa_seq = seq_str.replace("-", "").replace(".", "")
                seq_type = "protein"

            records.append({
                "accession": accession,
                "source": "lab",
                "seq_type": seq_type,
                "nt_length": len(seq_str),
                "aa_length": len(aa_seq),
                "aa_seq": aa_seq,
                "description": record.description,
            })
            print(f"    {accession}: {seq_type}, {len(seq_str)} nt → {len(aa_seq)} aa")

    print(f"  Loaded {len(records)} lab sequences")
    return records


def load_ncbi_sequences():
    """Load Pakistani NCBI pol protein sequences."""
    print(f"\n  Loading NCBI Pakistani sequences from {os.path.basename(NCBI_FASTA)}...")
    records = []
    for record in SeqIO.parse(NCBI_FASTA, "fasta"):
        accession = record.id.split(".")[0]
        seq_str = str(record.seq).upper()

        if is_nucleotide(seq_str):
            aa_seq = translate_nucleotide(seq_str)
            seq_type = "nucleotide"
        else:
            aa_seq = seq_str.replace("-", "").replace(".", "")
            seq_type = "protein"

        records.append({
            "accession": accession,
            "source": "ncbi",
            "seq_type": seq_type,
            "nt_length": len(seq_str),
            "aa_length": len(aa_seq),
            "aa_seq": aa_seq,
            "description": record.description,
        })

    print(f"  Loaded {len(records)} NCBI sequences")
    return records


def main():
    print("=" * 60)
    print("STEP 04: Load Pakistani HIV-1 Sequences")
    print("=" * 60)

    lab_records = load_lab_sequences()
    ncbi_records = load_ncbi_sequences()
    all_records = lab_records + ncbi_records

    print(f"\n  Total: {len(all_records)} Pakistani sequences")
    print(f"    Lab (Dr. Ali's isolates): {len(lab_records)}")
    print(f"    NCBI (public genomes):    {len(ncbi_records)}")

    # Save combined protein FASTA
    fasta_path = os.path.join(OUTPUT_DIR, "pakistani_all_protein.fasta")
    with open(fasta_path, "w") as f:
        for r in all_records:
            f.write(f">{r['accession']} source={r['source']} {r['description']}\n")
            seq = r["aa_seq"]
            # Write in 60-char lines (standard FASTA format)
            for i in range(0, len(seq), 60):
                f.write(seq[i:i+60] + "\n")
    print(f"\n  Combined protein FASTA saved: {fasta_path}")

    # Save summary table
    import pandas as pd
    summary_df = pd.DataFrame([
        {"Accession": r["accession"], "Source": r["source"], "Seq_Type": r["seq_type"],
         "NT_Length": r["nt_length"], "AA_Length": r["aa_length"]}
        for r in all_records
    ])
    summary_path = os.path.join(OUTPUT_DIR, "pakistani_sequence_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  Sequence summary saved: {summary_path}")

    print(f"\n{'='*60}")
    print("  Done! Next step:")
    print("  python scripts/step05_align_and_encode.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
