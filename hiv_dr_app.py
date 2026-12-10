#!/usr/bin/env python3
"""
HDRPredictor_HIV-1 Pol/RT Drug Resistance Predictor
=======================================
Standalone Streamlit web application for predicting HIV-1 drug resistance
from Pol/RT sequences (protein or DNA/RNA) using a hybrid machine-learning
+ Stanford HIVdb rules approach.

M.Phil Thesis Project
Researcher:      Ms. Adeeba Fatima
Supervisor & PI: Dr. Muhammad Ali
Infectious Diseases and Molecular Pathology Lab (IDMPL),
Department of Biotechnology, NCB, Quaid-i-Azam University, Islamabad

RUN:
    streamlit run hiv_dr_app.py

REQUIRED FILES (in the same folder as this script, or one level up):
    models/best_models/{TDF,3TC,AZT,EFV,NVP}_best.joblib
    models/best_models/{drug}_best_meta.joblib
    data/processed/optimal_thresholds.json
    data/processed/feature_names.txt
    logo_qau.png, logo_idmpl.png
"""

import io
import re
import json
import zipfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from Bio.Align import PairwiseAligner

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════
# PAGE CONFIG — no favicon / icon
# ═══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="HDRPredictor_HIV-1 Pol/RT Drug Resistance Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════
# EMBEDDED CONSTANTS (real values from the trained pipeline)
# ═══════════════════════════════════════════════════════════════════════════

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

NRTI_KEY_POS = [41, 62, 65, 67, 69, 70, 74, 75, 77, 115, 151, 184, 210, 215, 219, 228]
NNRTI_KEY_POS = [100, 101, 103, 106, 108, 138, 179, 181, 188, 190, 225, 227, 230]
ALL_KEY_POS = sorted(set(NRTI_KEY_POS + NNRTI_KEY_POS))

NRTI_MUTATIONS = [
    "M41L", "A62V",
    "K65R", "K65E", "K65N",
    "D67N", "D67E", "D67G", "D67H", "D67S",
    "T69D", "T69N", "T69I", "T69S",
    "K70R", "K70E", "K70G", "K70Q", "K70T",
    "L74V", "L74I",
    "V75I", "V75T", "V75M", "V75A", "V75S",
    "F77L",
    "Y115F", "Y115H", "F116Y",
    "Q151M",
    "M184V", "M184I",
    "H208Y",
    "L210W", "L210S",
    "T215Y", "T215F", "T215I", "T215S", "T215C", "T215D", "T215E",
    "K219Q", "K219E", "K219N", "K219R", "K219H",
]

NNRTI_MUTATIONS = [
    "L100I",
    "K101E", "K101P", "K101H", "K101Q",
    "K103N", "K103S",
    "V106A", "V106M",
    "V108I",
    "E138A", "E138G", "E138K", "E138Q", "E138R",
    "V179D", "V179F", "V179I", "V179T",
    "Y181C", "Y181I", "Y181V",
    "Y188C", "Y188H", "Y188L", "Y188S",
    "G190A", "G190C", "G190E", "G190Q", "G190R", "G190S", "G190T",
    "H221Y",
    "P225H",
    "F227C",
    "M230L", "M230I",
    "P236L",
    "K238T", "K238N",
]

ALL_MUTATIONS = NRTI_MUTATIONS + NNRTI_MUTATIONS

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_NUM = {aa: i + 1 for i, aa in enumerate(AA_ORDER)}

TARGET_DRUGS = ["TDF", "3TC", "AZT", "EFV", "NVP"]
DRUG_CLASS = {"TDF": "NRTI", "3TC": "NRTI", "AZT": "NRTI",
              "EFV": "NNRTI", "NVP": "NNRTI"}
DRUG_FULL = {"TDF": "Tenofovir", "3TC": "Lamivudine", "AZT": "Zidovudine",
             "EFV": "Efavirenz", "NVP": "Nevirapine"}

ML_WEIGHT = 0.60
RULES_WEIGHT = 0.40
RULES_OVERRIDE_THRESHOLD = 30
RULES_NORMALIZATION = 60.0
RULES_THRESHOLD = 10
PARTIAL_SEQ_THRESHOLD = 50

# ── Stanford HIVdb penalty scores (published mutation penalty tables) ───────
NRTI_PENALTIES = {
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

ALL_PENALTIES = {}
ALL_PENALTIES.update(NRTI_PENALTIES)
ALL_PENALTIES.update(NNRTI_PENALTIES)

EMBEDDED_FEATURE_NAMES = [f"B_{m}" for m in ALL_MUTATIONS] + [f"P{p}" for p in ALL_KEY_POS]

EMBEDDED_THRESHOLDS = {
    "TDF": {"algorithm": "XGBoost", "threshold": 0.28475919365882874},
    "3TC": {"algorithm": "RF",      "threshold": 0.507990534896598},
    "AZT": {"algorithm": "XGBoost", "threshold": 0.5234008324905081},
    "EFV": {"algorithm": "RF",      "threshold": 0.5162420674257066},
    "NVP": {"algorithm": "RF",      "threshold": 0.48888538319179087},
}

MODEL_PERFORMANCE = pd.DataFrame({
    "Drug":        ["TDF", "3TC", "AZT", "EFV", "NVP"],
    "Full name":   ["Tenofovir", "Lamivudine", "Zidovudine", "Efavirenz", "Nevirapine"],
    "Class":       ["NRTI", "NRTI", "NRTI", "NNRTI", "NNRTI"],
    "Best model":  ["XGBoost", "Random Forest", "XGBoost", "Random Forest", "Random Forest"],
    "CV AUC":      [0.934, 0.986, 0.950, 0.965, 0.959],
    "CV AUC (non-B)": [0.879, 0.986, 0.981, 0.948, 0.945],
    "Threshold":   [0.285, 0.508, 0.523, 0.516, 0.489],
})

DRM_NOTES = {
    "M184V": "the canonical high-level lamivudine/emtricitabine resistance mutation",
    "M184I": "a high-level lamivudine/emtricitabine resistance mutation, often an early form of M184V",
    "K65R":  "the primary tenofovir resistance mutation; also reduces susceptibility to several other NRTIs",
    "K65E":  "a tenofovir-associated resistance mutation",
    "K65N":  "a tenofovir-associated resistance mutation",
    "K103N": "the most common NNRTI mutation; confers high-level efavirenz and nevirapine resistance",
    "K103S": "confers high-level efavirenz and nevirapine resistance",
    "Y181C": "confers high-level nevirapine resistance and reduces efavirenz susceptibility",
    "Y181I": "confers high-level nevirapine resistance and reduces efavirenz susceptibility",
    "Y181V": "confers high-level nevirapine resistance and reduces efavirenz susceptibility",
    "Y188L": "confers high-level efavirenz and nevirapine resistance",
    "Y188C": "confers high-level nevirapine resistance",
    "Y188H": "reduces nevirapine and efavirenz susceptibility",
    "G190A": "confers high-level nevirapine resistance",
    "G190S": "confers high-level nevirapine and efavirenz resistance",
    "G190E": "confers high-level nevirapine and efavirenz resistance",
    "G190Q": "confers nevirapine and efavirenz resistance",
    "G190R": "confers nevirapine and efavirenz resistance",
    "G190C": "confers nevirapine and efavirenz resistance",
    "G190T": "confers nevirapine and efavirenz resistance",
    "M41L":  "a thymidine-analogue mutation (TAM) that contributes to zidovudine resistance",
    "D67N":  "a TAM that contributes to zidovudine resistance",
    "K70R":  "a TAM that contributes to zidovudine resistance",
    "L210W": "a TAM that contributes to zidovudine resistance",
    "T215Y": "a TAM conferring high-level zidovudine resistance",
    "T215F": "a TAM conferring high-level zidovudine resistance",
    "K219Q": "a TAM that contributes to zidovudine resistance",
    "K219E": "a TAM that contributes to zidovudine resistance",
    "Q151M": "the central mutation of the Q151M multi-NRTI resistance complex",
    "L74V":  "reduces tenofovir and lamivudine susceptibility",
    "L74I":  "reduces tenofovir and lamivudine susceptibility",
    "K70E":  "reduces tenofovir susceptibility",
    "L100I": "an NNRTI resistance mutation affecting efavirenz and nevirapine",
    "K101E": "an NNRTI resistance mutation affecting efavirenz and nevirapine",
    "K101P": "confers high-level efavirenz and nevirapine resistance",
    "V106A": "an NNRTI resistance mutation, primarily affecting nevirapine",
    "V106M": "an NNRTI resistance mutation, frequent in subtype C",
    "E138A": "reduces NNRTI susceptibility (etravirine-associated; low-level for EFV/NVP)",
    "V179D": "a low-level NNRTI resistance mutation",
    "V179F": "an NNRTI resistance mutation affecting efavirenz and nevirapine",
    "P225H": "an efavirenz resistance mutation",
    "F227C": "an NNRTI resistance mutation",
    "M230L": "an NNRTI resistance mutation affecting efavirenz and nevirapine",
    "M230I": "an NNRTI resistance mutation affecting efavirenz and nevirapine",
    "P236L": "a nevirapine resistance mutation",
    "K238T": "an NNRTI resistance mutation",
    "A62V":  "an NRTI-associated mutation that can accompany K65R",
    "F116Y": "contributes to the Q151M multi-NRTI resistance complex",
    "H221Y": "a minor NNRTI-associated mutation",
}

CODON_TABLE = {
    'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L', 'CTT': 'L', 'CTC': 'L',
    'CTA': 'L', 'CTG': 'L', 'ATT': 'I', 'ATC': 'I', 'ATA': 'I', 'ATG': 'M',
    'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V', 'TCT': 'S', 'TCC': 'S',
    'TCA': 'S', 'TCG': 'S', 'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
    'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T', 'GCT': 'A', 'GCC': 'A',
    'GCA': 'A', 'GCG': 'A', 'TAT': 'Y', 'TAC': 'Y', 'TAA': '*', 'TAG': '*',
    'CAT': 'H', 'CAC': 'H', 'CAA': 'Q', 'CAG': 'Q', 'AAT': 'N', 'AAC': 'N',
    'AAA': 'K', 'AAG': 'K', 'GAT': 'D', 'GAC': 'D', 'GAA': 'E', 'GAG': 'E',
    'TGT': 'C', 'TGC': 'C', 'TGA': '*', 'TGG': 'W', 'CGT': 'R', 'CGC': 'R',
    'CGA': 'R', 'CGG': 'R', 'AGT': 'S', 'AGC': 'S', 'AGA': 'R', 'AGG': 'R',
    'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G',
}

CLR_RESISTANT = "#D55E00"
CLR_RESISTANT_BG = "#FBE9DD"
CLR_SUSCEPTIBLE = "#009E73"
CLR_SUSCEPTIBLE_BG = "#E0F2EC"
CLR_SHAP_POS = "#E69F00"
CLR_SHAP_NEG = "#0072B2"

# ═══════════════════════════════════════════════════════════════════════════
# CUSTOM CSS — clean interface
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    .app-title {
        font-family: 'Helvetica Neue', 'Segoe UI', Arial, sans-serif;
        font-size: 2.0rem; font-weight: 700; color: #1B2A4A;
        text-align: center; letter-spacing: 0.3px; margin-bottom: 0.1rem;
    }
    .app-sub {
        font-family: 'Helvetica Neue', 'Segoe UI', Arial, sans-serif;
        font-size: 1.0rem; font-weight: 400; color: #5A6472;
        text-align: center; margin-top: 0; margin-bottom: 0.4rem;
    }
    .call-box {
        padding: 8px 12px; border-radius: 6px; text-align: center;
        font-weight: 700; font-size: 0.95rem; margin: 4px 0;
    }
    .call-resistant  { background-color: #FBE9DD; color: #B04A00;
                       border: 1px solid #D55E00; }
    .call-susceptible { background-color: #E0F2EC; color: #007A5A;
                        border: 1px solid #009E73; }
    .why-box {
        background-color: #F4F6F9; border-left: 4px solid #1B2A4A;
        padding: 10px 14px; border-radius: 4px; margin: 6px 0;
        font-size: 0.92rem;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# RESOURCE LOADING (cached)
# ═══════════════════════════════════════════════════════════════════════════

def find_project_root():
    script_dir = Path(__file__).resolve().parent
    candidates = [script_dir, script_dir.parent, Path.cwd(), Path.cwd().parent]
    for cand in candidates:
        if (cand / "models" / "best_models").is_dir():
            return cand
    return script_dir


@st.cache_resource(show_spinner="Loading trained models...")
def load_models():
    root = find_project_root()
    models_dir = root / "models" / "best_models"
    models, metas, missing = {}, {}, []
    for drug in TARGET_DRUGS:
        mpath = models_dir / f"{drug}_best.joblib"
        metapath = models_dir / f"{drug}_best_meta.joblib"
        if mpath.exists():
            models[drug] = joblib.load(mpath)
            metas[drug] = joblib.load(metapath) if metapath.exists() else {}
        else:
            missing.append(drug)
    return models, metas, missing, str(models_dir)


@st.cache_data(show_spinner=False)
def load_thresholds():
    root = find_project_root()
    json_path = root / "data" / "processed" / "optimal_thresholds.json"
    if json_path.exists():
        try:
            with open(json_path) as f:
                return json.load(f), "project file"
        except Exception:
            pass
    return EMBEDDED_THRESHOLDS, "embedded defaults"


@st.cache_data(show_spinner=False)
def load_feature_names():
    root = find_project_root()
    txt_path = root / "data" / "processed" / "feature_names.txt"
    if txt_path.exists():
        try:
            names = [ln.strip() for ln in txt_path.read_text().splitlines() if ln.strip()]
            if len(names) == 118:
                return names, "project file"
        except Exception:
            pass
    return EMBEDDED_FEATURE_NAMES, "embedded defaults"


# ═══════════════════════════════════════════════════════════════════════════
# SEQUENCE INPUT PARSING & TRANSLATION
# ═══════════════════════════════════════════════════════════════════════════

def parse_fasta_text(text, fallback_id="sequence"):
    records, current_id, current_seq = [], None, []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_id is not None or current_seq:
                records.append((current_id or fallback_id, "".join(current_seq)))
            header = line[1:].strip()
            current_id = header.split()[0] if header else fallback_id
            current_seq = []
        else:
            current_seq.append(line)
    if current_id is not None or current_seq:
        records.append((current_id or fallback_id, "".join(current_seq)))
    return records


def clean_sequence(raw):
    return re.sub(r"[^A-Za-z]", "", raw).upper()


def looks_like_nucleotide(seq):
    if not seq:
        return False
    frac = sum(1 for c in seq if c in "ACGTUN") / len(seq)
    return frac > 0.95


def translate_frame(nt_seq, frame):
    nt = nt_seq.replace("U", "T")
    protein = []
    for i in range(frame, len(nt) - 2, 3):
        aa = CODON_TABLE.get(nt[i:i + 3], "X")
        protein.append("X" if aa == "*" else aa)
    return "".join(protein)


# ═══════════════════════════════════════════════════════════════════════════
# ALIGNMENT & ENCODING
# ═══════════════════════════════════════════════════════════════════════════

def encode_aa(aa_char):
    if aa_char in (None, "", "-"):
        return 0
    if aa_char == ".":
        return 23
    if aa_char == "X":
        return 22
    if aa_char == "~":
        return 24
    return AA_TO_NUM.get(aa_char, 21)


def align_to_hxb2_rt(query_protein, hxb2_rt=HXB2_RT_REF):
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

    muts = []
    for block_idx in range(len(aln.coordinates[0]) - 1):
        r_s = int(aln.coordinates[0][block_idx])
        r_e = int(aln.coordinates[0][block_idx + 1])
        q_s = int(aln.coordinates[1][block_idx])
        q_e = int(aln.coordinates[1][block_idx + 1])
        ref_block = hxb2_rt[r_s:r_e]
        query_block = query_protein[q_s:q_e]
        for i in range(min(len(ref_block), len(query_block))):
            r, q = ref_block[i], query_block[i]
            if r != q:
                muts.append(f"{r}{r_s + i + 1}{q}")

    return ref_start + 1, ref_end, muts, float(aln.score)


def encode_to_stanford_format(rt_start, rt_end, mutations, n_positions=560):
    mut_lookup = {}
    for m in mutations:
        match = re.match(r"^([A-Z])(\d+)([A-Z])$", m)
        if match:
            mut_lookup[int(match.group(2))] = match.group(3)

    ordinal = {}
    for p in range(1, n_positions + 1):
        if rt_start is None or rt_end is None or p < rt_start or p > rt_end:
            ordinal[f"P{p}"] = 23
        elif p in mut_lookup:
            ordinal[f"P{p}"] = encode_aa(mut_lookup[p])
        else:
            ordinal[f"P{p}"] = 0
    return ordinal


def engineer_features(ordinal, feature_names):
    values = []
    for name in feature_names:
        if name.startswith("B_"):
            match = re.match(r"^([A-Z])(\d+)([A-Z])$", name[2:])
            if not match:
                values.append(0)
                continue
            pos = int(match.group(2))
            target = AA_TO_NUM.get(match.group(3), -1)
            values.append(1 if ordinal.get(f"P{pos}", 23) == target else 0)
        elif name.startswith("P"):
            values.append(ordinal.get(name, 23))
        else:
            values.append(0)
    return np.array(values, dtype=float)


# ═══════════════════════════════════════════════════════════════════════════
# RULES ENGINE + HYBRID PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

def score_to_level(score):
    if score < 10:
        return "Susceptible"
    elif score < 15:
        return "Low-Level"
    elif score < 30:
        return "Intermediate"
    return "High-Level"


def compute_drug_score(mutations, drug):
    total, contributing = 0, []
    for mut in mutations:
        if mut in ALL_PENALTIES and drug in ALL_PENALTIES[mut]:
            penalty = ALL_PENALTIES[mut][drug]
            if penalty > 0:
                total += penalty
                contributing.append((mut, penalty))
    return {"score": total, "level": score_to_level(total),
            "binary": 1 if total >= RULES_THRESHOLD else 0,
            "contributing_mutations": contributing}


def process_sequence(seq_id, raw_seq, models, thresholds, feature_names):
    seq = clean_sequence(raw_seq)
    if len(seq) < 50:
        raise ValueError(f"sequence too short ({len(seq)} residues; need ≥50)")

    if looks_like_nucleotide(seq):
        best, best_score, best_frame = None, -np.inf, None
        for frame in range(3):
            prot = translate_frame(seq, frame)
            rs, re_, muts, score = align_to_hxb2_rt(prot)
            if rs is not None and score > best_score:
                best, best_score, best_frame = (rs, re_, muts, prot), score, frame
        if best is None:
            raise ValueError("no reading frame aligned to HXB2 RT")
        rt_start, rt_end, mutations, protein = best
        input_type = f"Nucleotide → translated (frame +{best_frame + 1})"
        input_len = len(seq)
    else:
        protein = seq
        rt_start, rt_end, mutations, best_score = align_to_hxb2_rt(protein)
        if rt_start is None:
            raise ValueError("alignment to HXB2 RT failed")
        input_type = "Protein"
        input_len = len(seq)

    aligned_len = rt_end - rt_start + 1
    if aligned_len < 50:
        raise ValueError(f"only {aligned_len} residues aligned to HXB2 RT — too short")

    ordinal = encode_to_stanford_format(rt_start, rt_end, mutations)
    x = engineer_features(ordinal, feature_names)
    n_missing = sum(1 for v in ordinal.values() if v == 23)
    missing_pct = 100 * n_missing / 560
    is_partial = missing_pct > PARTIAL_SEQ_THRESHOLD

    per_drug = {}
    for drug in TARGET_DRUGS:
        if drug not in models:
            continue
        ml_prob = float(models[drug].predict_proba(x.reshape(1, -1))[0, 1])
        ml_threshold = float(thresholds[drug]["threshold"])
        ml_label = 1 if ml_prob >= ml_threshold else 0

        rule = compute_drug_score(mutations, drug)
        rule_norm = min(rule["score"] / RULES_NORMALIZATION, 1.0)
        hybrid_prob = ML_WEIGHT * ml_prob + RULES_WEIGHT * rule_norm

        if rule["score"] >= RULES_OVERRIDE_THRESHOLD:
            hybrid_label, override = 1, True
        else:
            hybrid_label = 1 if hybrid_prob >= ml_threshold else 0
            override = False

        if is_partial:
            confidence = "Partial-seq"
        elif ml_label == rule["binary"]:
            confidence = "High"
        elif ml_label == 1:
            confidence = "ML-only"
        else:
            confidence = "Rules-only"

        per_drug[drug] = {
            "ml_prob": ml_prob, "ml_threshold": ml_threshold, "ml_label": ml_label,
            "rule_score": rule["score"], "rule_level": rule["level"],
            "rule_label": rule["binary"],
            "rule_muts": rule["contributing_mutations"],
            "hybrid_prob": hybrid_prob, "hybrid_label": hybrid_label,
            "override": override, "confidence": confidence,
            "algorithm": thresholds[drug].get("algorithm", "RF"),
        }

    return {
        "seq_id": seq_id, "input_type": input_type, "input_len": input_len,
        "protein": protein, "rt_start": rt_start, "rt_end": rt_end,
        "aligned_len": aligned_len, "align_score": best_score,
        "mutations": mutations, "missing_pct": missing_pct,
        "is_partial": is_partial, "x": x, "per_drug": per_drug,
    }


def build_explanation(drug, p):
    call = "RESISTANT" if p["hybrid_label"] == 1 else "SUSCEPTIBLE"
    parts = [f"**{drug} ({DRUG_FULL[drug]}, {DRUG_CLASS[drug]}) — {call}.**"]

    if p["rule_muts"]:
        mut_str = ", ".join(f"{m} (+{pen})" for m, pen in p["rule_muts"])
        parts.append(
            f"Stanford HIVdb rules score **{p['rule_score']}** ({p['rule_level']}) "
            f"from: {mut_str}."
        )
        notes = [f"{m} is {DRM_NOTES[m]}" for m, _ in p["rule_muts"] if m in DRM_NOTES]
        if notes:
            parts.append(" ".join(notes[:3]) + ".")
    else:
        parts.append(f"No known {DRUG_CLASS[drug]} resistance mutations with a "
                     f"{drug} penalty were detected (rules score 0).")

    parts.append(
        f"ML model ({p['algorithm']}) resistance probability "
        f"**{p['ml_prob']:.3f}** vs optimised threshold **{p['ml_threshold']:.3f}** "
        f"→ ML calls {'resistant' if p['ml_label'] else 'susceptible'}."
    )
    parts.append(f"Hybrid probability **{p['hybrid_prob']:.3f}** "
                 f"(0.60 × ML + 0.40 × rules).")

    if p["override"]:
        parts.append("Rules override applied: a rules score ≥ 30 (high-level "
                     "resistance) forces the final call to Resistant.")
    if p["confidence"] == "ML-only":
        parts.append("Confidence note: the ML model detects a resistance-associated "
                     "pattern that the rules do not capture — interpret with care.")
    elif p["confidence"] == "Rules-only":
        parts.append("Confidence note: known resistance mutations are present but the "
                     "ML probability is below threshold — a conservative call.")
    elif p["confidence"] == "Partial-seq":
        parts.append("Confidence note: the sequence covers only part of RT, so "
                     "mutations outside the covered region cannot be assessed.")
    return " ".join(parts)


# ═══════════════════════════════════════════════════════════════════════════
# SHAP & VISUALIZATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def compute_shap_values(model, x):
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(x.reshape(1, -1))
    if isinstance(sv, list):
        vals = sv[1][0] if len(sv) == 2 else sv[0][0]
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        vals = sv[0, :, 1] if sv.shape[2] == 2 else sv[0, :, -1]
    else:
        vals = sv[0]
    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        base = float(np.ravel(ev)[1] if len(np.ravel(ev)) == 2 else np.ravel(ev)[0])
    else:
        base = float(ev)
    return np.asarray(vals, dtype=float), base


def pretty_feature_name(fname):
    if fname.startswith("B_"):
        return f"{fname[2:]} (mutation)"
    if fname.startswith("P"):
        return f"Codon {fname[1:]} (AA state)"
    return fname


def fig_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def plot_shap_bar(vals, feature_names, drug, seq_id, top_n=15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.family"] = ["Liberation Sans", "Arimo", "DejaVu Sans"]

    order = np.argsort(np.abs(vals))[::-1][:top_n]
    names = [pretty_feature_name(feature_names[i]) for i in order][::-1]
    values = vals[order][::-1]
    colors = [CLR_SHAP_POS if v > 0 else CLR_SHAP_NEG for v in values]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(range(len(values)), values, color=colors, edgecolor="white")
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(names, fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on predicted resistance)")
    ax.set_title(f"{drug} — {seq_id}")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=CLR_SHAP_POS, label="Toward Resistant"),
                       Patch(color=CLR_SHAP_NEG, label="Toward Susceptible")],
              loc="lower right", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_drug_wise_shap_bar(shap_matrix, feature_names, drug, top_n=15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.family"] = ["Liberation Sans", "Arimo", "DejaVu Sans"]

    mean_abs_vals = np.mean(np.abs(shap_matrix), axis=0)
    mean_vals = np.mean(shap_matrix, axis=0)

    order = np.argsort(mean_abs_vals)[::-1][:top_n]
    names = [pretty_feature_name(feature_names[i]) for i in order][::-1]
    abs_values = mean_abs_vals[order][::-1]
    directional_vals = mean_vals[order][::-1]
    colors = [CLR_SHAP_POS if v > 0 else CLR_SHAP_NEG for v in directional_vals]

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    ax.barh(range(len(abs_values)), abs_values, color=colors, edgecolor="white")
    ax.set_yticks(range(len(abs_values)))
    ax.set_yticklabels(names, fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(f"Mean |SHAP value| across all sequences (Overall impact on {drug} resistance)")
    ax.set_title(f"Drug-Wise SHAP Analysis: {drug} ({DRUG_FULL[drug]}) — All Sequences (N={shap_matrix.shape[0]})")
    
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=CLR_SHAP_POS, label="Avg pushes toward Resistant"),
                       Patch(color=CLR_SHAP_NEG, label="Avg pushes toward Susceptible")],
              loc="lower right", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_resistance_counts(summary_df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.family"] = ["Liberation Sans", "Arimo", "DejaVu Sans"]

    drugs = TARGET_DRUGS
    res_counts = [(summary_df[f"{d}_call"] == "Resistant").sum() for d in drugs]
    sus_counts = [(summary_df[f"{d}_call"] == "Susceptible").sum() for d in drugs]

    xpos = np.arange(len(drugs))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    b1 = ax.bar(xpos - width / 2, res_counts, width, color=CLR_RESISTANT,
                edgecolor="white", label="Resistant")
    b2 = ax.bar(xpos + width / 2, sus_counts, width, color=CLR_SUSCEPTIBLE,
                edgecolor="white", label="Susceptible")
    ax.bar_label(b1, padding=2, fontsize=9)
    ax.bar_label(b2, padding=2, fontsize=9)
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{d}\n({DRUG_FULL[d]})" for d in drugs], fontsize=9)
    ax.set_ylabel("Number of sequences")
    ax.set_title("Predicted resistance per drug")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, max(res_counts + sus_counts + [1]) * 1.18)
    fig.tight_layout()
    return fig


def plot_probability_distribution(long_df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.family"] = ["Liberation Sans", "Arimo", "DejaVu Sans"]

    drug_colors = {"TDF": "#0072B2", "3TC": "#E69F00", "AZT": "#009E73",
                   "EFV": "#CC79A7", "NVP": "#56B4E9"}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = np.linspace(0, 1, 21)
    for drug in TARGET_DRUGS:
        vals = long_df.loc[long_df["Drug"] == drug, "Hybrid probability"]
        if len(vals):
            ax.hist(vals, bins=bins, alpha=0.55, label=drug,
                    color=drug_colors[drug], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Hybrid resistance probability")
    ax.set_ylabel("Number of sequences")
    ax.set_title("Distribution of hybrid resistance probabilities")
    ax.legend(frameon=False, fontsize=9, title="Drug")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_drm_heatmap(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    if not results:
        return None, None

    seq_ids = [r["seq_id"] for r in results]
    n_seqs = len(seq_ids)
    drugs = TARGET_DRUGS
    n_drugs = len(drugs)

    prob_matrix = np.zeros((n_seqs, n_drugs))
    cell_labels = []

    for i, r in enumerate(results):
        row_labels = []
        for j, d in enumerate(drugs):
            p = r["per_drug"][d]
            prob = p["hybrid_prob"]
            prob_matrix[i, j] = prob
            
            drug_drms = [m for m, pen in p["rule_muts"] if pen > 0]
            call_str = "R" if p["hybrid_label"] == 1 else "S"
            
            if drug_drms:
                drm_str = ",".join(drug_drms)
                if len(drm_str) > 14:
                    drm_str = drm_str[:12] + ".."
                text = f"{prob:.2f} ({call_str})\n[{drm_str}]"
            else:
                text = f"{prob:.2f} ({call_str})"
            
            row_labels.append(text)
        cell_labels.append(row_labels)

    fig_width = 8.5
    fig_height = max(4.0, n_seqs * 0.75 + 1.5)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    colors = ["#009E73", "#82c46c", "#f6e885", "#e69f00", "#d55e00"]
    cmap = LinearSegmentedColormap.from_list("resistance_cmap", colors, N=256)

    im = ax.imshow(prob_matrix, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)

    ax.set_xticks(range(n_drugs))
    ax.set_xticklabels([f"{d}\n({DRUG_FULL[d]})" for d in drugs], fontsize=10, fontweight="bold")
    ax.set_yticks(range(n_seqs))
    ax.set_yticklabels(seq_ids, fontsize=10, fontweight="bold")

    ax.set_title("HIV-1 Drug Resistance Heatmap\n(Cell Annotations: Probability (Call) & Drug-Specific DRMs)",
                 fontsize=12, fontweight="bold", pad=15)

    for i in range(n_seqs):
        for j in range(n_drugs):
            val = prob_matrix[i, j]
            txt = cell_labels[i][j]
            txt_color = "white" if (val > 0.75 or val < 0.20) else "black"
            
            ax.text(j, i, txt, ha="center", va="center",
                    color=txt_color, fontsize=9, fontweight="bold" if "(R)" in txt else "normal")

    ax.set_xticks(np.arange(n_drugs + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_seqs + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.5)
    ax.tick_params(which="minor", size=0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Resistance Probability (0.0 = Susceptible, 1.0 = Resistant)", fontsize=9.5, fontweight="bold")
    cbar.ax.tick_params(labelsize=9)

    fig.tight_layout()

    export_dict = {}
    for r in results:
        s_id = r["seq_id"]
        row = {}
        for d in drugs:
            p = r["per_drug"][d]
            drms = [m for m, pen in p["rule_muts"] if pen > 0]
            row[f"{d}_Probability"] = round(p["hybrid_prob"], 4)
            row[f"{d}_Call"] = "Resistant" if p["hybrid_label"] == 1 else "Susceptible"
            row[f"{d}_Specific_DRMs"] = "; ".join(drms) if drms else "none"
        row["All_Known_DRMs"] = "; ".join([m for m in r["mutations"] if m in ALL_PENALTIES]) or "none"
        export_dict[s_id] = row

    df_export = pd.DataFrame.from_dict(export_dict, orient="index")
    df_export.index.name = "Sequence_ID"

    return fig, df_export


# ═══════════════════════════════════════════════════════════════════════════
# ZIP BUNDLE CREATION
# ═══════════════════════════════════════════════════════════════════════════

def create_results_zip(results, long_df, fig_hm, df_hm, summary_for_counts, models, feature_names):
    """Bundles all tables, figures, matrixes, and SHAP data into a single downloadable ZIP buffer."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        # 1. Main Detailed CSV
        zf.writestr("hiv_resistance_predictions_detailed.csv", long_df.to_csv(index=False))

        # 2. Heatmap Image & Matrix Data
        if fig_hm is not None:
            zf.writestr("charts/resistance_and_drm_heatmap.png", fig_to_png_bytes(fig_hm))
        if df_hm is not None:
            zf.writestr("heatmap_results_matrix.csv", df_hm.to_csv())

        # 3. Overview Charts
        fig1 = plot_resistance_counts(summary_for_counts)
        zf.writestr("charts/resistance_counts_per_drug.png", fig_to_png_bytes(fig1))
        
        fig2 = plot_probability_distribution(long_df)
        zf.writestr("charts/hybrid_probability_distribution.png", fig_to_png_bytes(fig2))

        # 4. Drug-Wise SHAP plots and data tables
        for drug in TARGET_DRUGS:
            if drug in models:
                try:
                    shap_list = []
                    for r in results:
                        vals, _ = compute_shap_values(models[drug], r["x"])
                        shap_list.append(vals)
                    shap_matrix = np.vstack(shap_list)

                    # Drug SHAP Chart
                    fig_shap = plot_drug_wise_shap_bar(shap_matrix, feature_names, drug)
                    zf.writestr(f"shap/shap_{drug}_all_sequences.png", fig_to_png_bytes(fig_shap))

                    # SHAP Matrix CSV
                    wide_rows = []
                    for seq_idx, r in enumerate(results):
                        w_dict = {"Sequence_ID": r["seq_id"], "Drug": drug}
                        for f_idx, fname in enumerate(feature_names):
                            w_dict[f"{fname}_SHAP"] = round(float(shap_matrix[seq_idx, f_idx]), 6)
                        wide_rows.append(w_dict)
                    wide_shap_df = pd.DataFrame(wide_rows)
                    zf.writestr(f"shap/shap_matrix_{drug}.csv", wide_shap_df.to_csv(index=False))
                except Exception:
                    pass

    buf.seek(0)
    return buf.getvalue()


# ═══════════════════════════════════════════════════════════════════════════
# UI — HEADER & SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

def find_logo(name):
    script_dir = Path(__file__).resolve().parent
    for cand in [script_dir / name, script_dir.parent / name, Path.cwd() / name]:
        if cand.exists():
            return str(cand)
    return None


def render_header():
    logo_qau = find_logo("logo_qau.png")
    logo_idmpl = find_logo("logo_idmpl.png")

    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if logo_qau:
            st.image(logo_qau, use_container_width=True)
    with c3:
        if logo_idmpl:
            st.image(logo_idmpl, use_container_width=True)
    with c2:
        st.markdown('<p class="app-title">HDRPredictor_HIV-1 Pol/RT Drug Resistance Predictor</p>',
                    unsafe_allow_html=True)
        st.markdown('<p class="app-sub">Infectious Diseases and Molecular Pathology Lab, '
                    'Department of Biotechnology, NCB, QAU</p>', unsafe_allow_html=True)
    st.markdown("---")


def render_sidebar(metas):
    with st.sidebar:
        st.header("MPhil Thesis Project")
        st.markdown("**Researcher:** Ms. Adeeba Fatima")
        st.markdown("**Supervisor & PI:** Dr. Muhammad Ali")
        st.markdown("**Lab:** Infectious Diseases and Molecular Pathology Lab (IDMPL)")
        st.markdown("**Institution:** Department of Biotechnology, National Centre for "
                    "Bioinformatics (NCB), Quaid-i-Azam University, Islamabad")
        st.markdown("---")

        st.subheader("Drugs covered")
        st.dataframe(
            pd.DataFrame({
                "Drug": TARGET_DRUGS,
                "Full name": [DRUG_FULL[d] for d in TARGET_DRUGS],
                "Class": [DRUG_CLASS[d] for d in TARGET_DRUGS],
            }),
            hide_index=True, use_container_width=True,
        )

        st.subheader("Best models (cross-validation)")
        st.dataframe(MODEL_PERFORMANCE, hide_index=True, use_container_width=True)
        st.caption("AUC from 5-fold cross-validation on held-out folds; "
                   "non-B = sequences of non-B subtypes. Thresholds optimised "
                   "with Youden's J statistic.")

        st.subheader("How a prediction is made")
        st.markdown(
            "1. Input sequence is translated to protein if DNA/RNA (best of 3 "
            "reading frames)\n"
            "2. Local alignment to the **HXB2 RT reference** (440 aa)\n"
            "3. All amino-acid substitutions vs HXB2 are extracted\n"
            "4. A **118-feature subtype-agnostic vector** is built (89 binary "
            "resistance-mutation indicators + 29 key-codon ordinal features)\n"
            "5. The **best ML model per drug** outputs a resistance probability\n"
            "6. **Stanford HIVdb rules** sum drug-specific mutation penalties\n"
            "7. **Hybrid call** = 0.60 × ML + 0.40 × rules; a rules score ≥ 30 "
            "overrides to Resistant"
        )

        st.subheader("Datasets and bias-mitigation strategy")
        n_train = {d: metas.get(d, {}).get("n_train", "—") for d in TARGET_DRUGS}
        n_test = {d: metas.get(d, {}).get("n_test", "—") for d in TARGET_DRUGS}
        st.markdown(
            "- **Training:** Stanford HIVdb genotype–phenotype correlations "
            "(" + ", ".join(f"{d}: {n_train[d]} train / {n_test[d]} test"
                            for d in TARGET_DRUGS) + ")\n"
            "- **Independent validation:** 81 Pakistani HIV-1 sequences "
            "(21 lab isolates + 60 NCBI entries)\n"
            "- **Bias mitigation:** features are restricted to known resistance "
            "mutations and key resistance codons rather than the full sequence, so "
            "the models learn mutation→resistance relationships instead of subtype "
            "background; performance on non-B subtypes is measured separately\n"
            "- **Limitation:** Stanford HIVdb training data remain predominantly "
            "subtype B, so subtype bias is *reduced, not eliminated*; predictions "
            "for rare subtypes should be interpreted with appropriate caution"
        )


# ═══════════════════════════════════════════════════════════════════════════
# UI — INPUT
# ═══════════════════════════════════════════════════════════════════════════

def collect_sequences():
    seq_text = st.text_area(
        "Paste sequence(s) — protein or DNA/RNA, single or multi-record FASTA",
        height=170, key="seq_input",
        placeholder=">sequence_1\nPISPIETVPVKLKPGMDGPKVKQWPLTEEKIKALVEICTEMEKEGKISKI...",
    )
    uploaded = st.file_uploader(
        "and/or upload FASTA file(s) — multiple files allowed",
        type=["fasta", "fa", "faa", "txt"], accept_multiple_files=True,
    )

    pairs = []
    if seq_text and seq_text.strip():
        pairs.extend(parse_fasta_text(seq_text, fallback_id="pasted_sequence"))
    for up in uploaded or []:
        content = up.read().decode("utf-8", errors="replace")
        base = Path(up.name).stem
        for i, (rid, s) in enumerate(parse_fasta_text(content, fallback_id=base)):
            pairs.append((rid if rid != base or i == 0 else f"{base}_{i + 1}", s))

    seen, unique = {}, []
    for rid, s in pairs:
        s_clean = clean_sequence(s)
        if not s_clean:
            continue
        rid = rid.strip() or "sequence"
        if rid in seen:
            seen[rid] += 1
            rid = f"{rid}_{seen[rid]}"
        else:
            seen[rid] = 1
        unique.append((rid, s_clean))
    return unique


# ═══════════════════════════════════════════════════════════════════════════
# UI — RESULTS RENDERING
# ═══════════════════════════════════════════════════════════════════════════

def style_call(val):
    if val == "Resistant":
        return f"background-color: {CLR_RESISTANT_BG}; color: #B04A00; font-weight: bold"
    if val == "Susceptible":
        return f"background-color: {CLR_SUSCEPTIBLE_BG}; color: #007A5A; font-weight: bold"
    return ""


def render_batch_summary(results, failures, models, feature_names):
    st.subheader("1. Batch summary")

    matrix_rows = []
    for r in results:
        row = {"Sequence": r["seq_id"],
               "RT coverage": f"{r['rt_start']}–{r['rt_end']}",
               "Substitutions": len(r["mutations"])}
        for d in TARGET_DRUGS:
            row[d] = "Resistant" if r["per_drug"][d]["hybrid_label"] == 1 else "Susceptible"
        matrix_rows.append(row)
    matrix_df = pd.DataFrame(matrix_rows)

    st.markdown("**Resistance calls** (colour-coded)")
    st.dataframe(
        matrix_df.style.map(style_call, subset=TARGET_DRUGS),
        hide_index=True, use_container_width=True,
    )

    if failures:
        with st.expander(f"{len(failures)} sequence(s) could not be processed"):
            for fid, reason in failures:
                st.markdown(f"- **{fid}**: {reason}")

    # Build long-format detailed dataframe
    long_rows = []
    for r in results:
        known = [m for m in r["mutations"] if m in ALL_PENALTIES]
        for d in TARGET_DRUGS:
            p = r["per_drug"][d]
            long_rows.append({
                "Sequence": r["seq_id"],
                "Input type": r["input_type"],
                "RT coverage": f"{r['rt_start']}-{r['rt_end']}",
                "Missing %": round(r["missing_pct"], 1),
                "Drug": d,
                "Full name": DRUG_FULL[d],
                "Class": DRUG_CLASS[d],
                "Algorithm": p["algorithm"],
                "ML probability": round(p["ml_prob"], 4),
                "ML threshold": round(p["ml_threshold"], 3),
                "ML call": "Resistant" if p["ml_label"] else "Susceptible",
                "Rules score": p["rule_score"],
                "Rules level": p["rule_level"],
                "Rules call": "Resistant" if p["rule_label"] else "Susceptible",
                "Contributing DRMs": "; ".join(m for m, _ in p["rule_muts"]) or "none",
                "Hybrid probability": round(p["hybrid_prob"], 4),
                "Final call": "Resistant" if p["hybrid_label"] else "Susceptible",
                "Confidence": p["confidence"],
                "Rules override": "Yes" if p["override"] else "No",
                "All substitutions": "; ".join(r["mutations"]) or "none",
                "Known DRMs": "; ".join(known) or "none",
            })
    long_df = pd.DataFrame(long_rows)

    summary_for_counts = pd.DataFrame([
        {**{"seq": r["seq_id"]},
         **{f"{d}_call": ("Resistant" if r["per_drug"][d]["hybrid_label"] else "Susceptible")
            for d in TARGET_DRUGS}}
        for r in results
    ])

    fig_hm, df_hm = plot_drm_heatmap(results)

    # ── BULK DOWNLOAD ALL BUTTON ─────────────────────────────────────────────
    zip_bytes = create_results_zip(results, long_df, fig_hm, df_hm, summary_for_counts, models, feature_names)

    d_col1, d_col2 = st.columns([2, 1])
    with d_col1:
        st.download_button(
            "📦 Download All Results (Complete ZIP Archive)",
            zip_bytes,
            file_name="hiv_drug_resistance_complete_results.zip",
            mime="application/zip",
            type="primary",
            use_container_width=True,
            key="dl_zip_all",
        )
    with d_col2:
        st.download_button(
            "Download Detailed CSV Only",
            long_df.to_csv(index=False).encode("utf-8"),
            file_name="hiv_resistance_predictions.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_detailed_csv",
        )

    # ── RICH DRM & MUTATION HEATMAP ──────────────────────────────────────────
    st.markdown("#### Integrated Resistance Probability & DRM Heatmap")
    if fig_hm is not None:
        st.pyplot(fig_hm)
        col_hm1, col_hm2 = st.columns(2)
        with col_hm1:
            st.download_button("Download Heatmap (PNG)", fig_to_png_bytes(fig_hm),
                               file_name="resistance_and_drm_heatmap.png",
                               mime="image/png", key="dl_hm_png")
        with col_hm2:
            st.download_button("Download Heatmap Data (CSV)", df_hm.to_csv().encode("utf-8"),
                               file_name="heatmap_results_matrix.csv",
                               mime="text/csv", key="dl_hm_csv")
    else:
        st.info("No sequences processed for heatmap visualization.")

    # Overview histograms
    st.markdown("#### Resistance overview charts")
    ch1, ch2 = st.columns(2)
    with ch1:
        fig1 = plot_resistance_counts(summary_for_counts)
        st.pyplot(fig1)
        st.download_button("Download chart (PNG)", fig_to_png_bytes(fig1),
                           file_name="resistance_counts_per_drug.png",
                           mime="image/png", key="dl_hist1")
    with ch2:
        fig2 = plot_probability_distribution(long_df)
        st.pyplot(fig2)
        st.download_button("Download chart (PNG)", fig_to_png_bytes(fig2),
                           file_name="hybrid_probability_distribution.png",
                           mime="image/png", key="dl_hist2")

    return long_df


def render_sequence_detail(r):
    st.markdown(f"### {r['seq_id']}")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Input", r["input_type"].split(" (")[0])
    c2.metric("RT coverage", f"{r['rt_start']}–{r['rt_end']}")
    c3.metric("Alignment score", f"{r['align_score']:.0f}")
    c4.metric("Substitutions", len(r["mutations"]))
    c5.metric("Missing positions", f"{r['missing_pct']:.0f}%")
    if r["is_partial"]:
        st.warning("Partial sequence: more than half of the 560 reference positions are "
                   "outside the aligned region, so predictions are lower confidence "
                   "(flagged Partial-seq).")

    st.markdown("#### Mutations")
    known = [m for m in r["mutations"] if m in ALL_PENALTIES]
    col_all, col_known = st.columns(2)
    with col_all:
        st.markdown(f"**All substitutions vs HXB2 ({len(r['mutations'])})**")
        st.text(", ".join(r["mutations"]) if r["mutations"] else "none")
    with col_known:
        st.markdown(f"**Known drug-resistance mutations ({len(known)})**")
        if known:
            st.error(", ".join(known))
        else:
            st.success("none")

    if r["mutations"]:
        mut_rows = []
        for m in sorted(r["mutations"],
                        key=lambda s: int(re.match(r"^[A-Z](\d+)", s).group(1))):
            pos = int(re.match(r"^[A-Z](\d+)", m).group(1))
            is_drm = m in ALL_PENALTIES
            affected = [d for d in TARGET_DRUGS if is_drm and ALL_PENALTIES[m].get(d, 0) > 0]
            mut_rows.append({
                "Mutation": m, "Position": pos,
                "Region": ("NRTI key codon" if pos in NRTI_KEY_POS else
                           "NNRTI key codon" if pos in NNRTI_KEY_POS else "Other"),
                "Known DRM": "Yes" if is_drm else "No",
                "Affects drugs": ", ".join(affected) if affected else "—",
            })
        mut_df = pd.DataFrame(mut_rows)

        def highlight_drm(row):
            return ([f"background-color: {CLR_RESISTANT_BG}"] * len(row)
                    if row["Known DRM"] == "Yes" else [""] * len(row))

        st.dataframe(mut_df.style.apply(highlight_drm, axis=1),
                     hide_index=True, use_container_width=True, height=300)

    st.markdown("#### Drug-resistance predictions")
    cols = st.columns(5)
    for i, d in enumerate(TARGET_DRUGS):
        p = r["per_drug"][d]
        with cols[i]:
            st.markdown(f"**{d}** — {DRUG_FULL[d]}")
            st.caption(f"{DRUG_CLASS[d]} · {p['algorithm']}")
            if p["hybrid_label"] == 1:
                st.markdown('<div class="call-box call-resistant">RESISTANT</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="call-box call-susceptible">SUSCEPTIBLE</div>',
                            unsafe_allow_html=True)
            st.markdown(f"ML prob: **{p['ml_prob']:.3f}** (thr {p['ml_threshold']:.3f})")
            st.markdown(f"Rules: **{p['rule_score']}** ({p['rule_level']})")
            st.markdown(f"Hybrid: **{p['hybrid_prob']:.3f}**")
            st.caption(f"Confidence: {p['confidence']}"
                       + (" · rules override" if p["override"] else ""))

    st.markdown("#### Why these calls?")
    for d in TARGET_DRUGS:
        st.markdown(f'<div class="why-box">{build_explanation(d, r["per_drug"][d])}</div>',
                    unsafe_allow_html=True)


def render_shap_section(results, models, feature_names):
    st.subheader("3. Drug-Wise SHAP Analysis (All Sequences)")
    st.markdown(
        "Select a drug to view feature importances computed across **all processed sequences** for that drug. "
        "The plot displays average feature contributions, and the complete SHAP values for all sequences are available for download as a CSV."
    )
    
    sel_drug = st.selectbox(
        "Select Drug for Batch SHAP Analysis", TARGET_DRUGS, key="shap_drug_wise",
        format_func=lambda d: f"{d} ({DRUG_FULL[d]}, {DRUG_CLASS[d]})",
    )

    if sel_drug not in models:
        st.info(f"Model for {sel_drug} is not loaded.")
        return

    try:
        shap_list = []
        base_vals = []
        for r in results:
            vals, base = compute_shap_values(models[sel_drug], r["x"])
            shap_list.append(vals)
            base_vals.append(base)

        shap_matrix = np.vstack(shap_list)

        fig = plot_drug_wise_shap_bar(shap_matrix, feature_names, sel_drug)
        st.pyplot(fig)
        st.caption(f"Base value (expected model output for {sel_drug}): {np.mean(base_vals):.3f}")

        rows = []
        for seq_idx, r in enumerate(results):
            for f_idx, fname in enumerate(feature_names):
                rows.append({
                    "Sequence_ID": r["seq_id"],
                    "Drug": sel_drug,
                    "Feature": fname,
                    "Description": pretty_feature_name(fname),
                    "Feature_Value": float(r["x"][f_idx]),
                    "SHAP_Value": round(float(shap_matrix[seq_idx, f_idx]), 6),
                })
        drug_shap_df = pd.DataFrame(rows)

        wide_rows = []
        for seq_idx, r in enumerate(results):
            w_dict = {"Sequence_ID": r["seq_id"], "Drug": sel_drug}
            for f_idx, fname in enumerate(feature_names):
                w_dict[f"{fname}_SHAP"] = round(float(shap_matrix[seq_idx, f_idx]), 6)
            wide_rows.append(w_dict)
        wide_shap_df = pd.DataFrame(wide_rows)

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button("Download Drug SHAP Chart (PNG)", fig_to_png_bytes(fig),
                               file_name=f"shap_{sel_drug}_all_sequences.png",
                               mime="image/png", key="dl_shap_drug_png")
        with d2:
            st.download_button("Download All Sequences SHAP Data - Long Format (CSV)",
                               drug_shap_df.to_csv(index=False).encode("utf-8"),
                               file_name=f"shap_all_sequences_{sel_drug}_long.csv",
                               mime="text/csv", key="dl_shap_drug_long_csv")
        with d3:
            st.download_button("Download All Sequences SHAP Data - Wide Matrix (CSV)",
                               wide_shap_df.to_csv(index=False).encode("utf-8"),
                               file_name=f"shap_all_sequences_{sel_drug}_matrix.csv",
                               mime="text/csv", key="dl_shap_drug_wide_csv")

        with st.expander(f"Inspect Individual Sequence SHAP Plot for {sel_drug}"):
            sel_seq_id = st.selectbox("Select Sequence", [r["seq_id"] for r in results], key="shap_single_seq")
            seq_idx = next(i for i, r in enumerate(results) if r["seq_id"] == sel_seq_id)
            single_fig = plot_shap_bar(shap_matrix[seq_idx], feature_names, sel_drug, sel_seq_id)
            st.pyplot(single_fig)

    except Exception as e:
        st.info(f"SHAP analysis unavailable for {sel_drug}: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    render_header()

    models, metas, missing, models_dir = load_models()
    thresholds, _ = load_thresholds()
    feature_names, _ = load_feature_names()

    render_sidebar(metas)

    if missing:
        st.error("Model files not found for: **" + ", ".join(missing) + "**. "
                 f"Expected them under `{models_dir}` (e.g. `TDF_best.joblib`). "
                 "Place this script in the project root — alongside the `models/` "
                 "and `data/` folders — and rerun.")
        st.stop()

    pairs = collect_sequences()
    run = st.button("Predict drug resistance", type="primary", use_container_width=True)

    if run:
        if not pairs:
            st.warning("Please paste at least one sequence or upload a FASTA file.")
            st.stop()
        results, failures = [], []
        progress = st.progress(0.0, text="Analysing sequences...")
        for i, (rid, s) in enumerate(pairs):
            try:
                results.append(process_sequence(rid, s, models, thresholds, feature_names))
            except ValueError as e:
                failures.append((rid, str(e)))
            except Exception as e:
                failures.append((rid, f"unexpected error: {e}"))
            progress.progress((i + 1) / len(pairs),
                              text=f"Analysing sequences... {i + 1}/{len(pairs)}")
        progress.empty()
        st.session_state["batch_results"] = results
        st.session_state["batch_failures"] = failures

    if "batch_results" in st.session_state and st.session_state["batch_results"]:
        results = st.session_state["batch_results"]
        failures = st.session_state.get("batch_failures", [])

        render_batch_summary(results, failures, models, feature_names)

        st.subheader("2. Per-sequence detail")
        sel = st.selectbox("Select a sequence for full detail",
                           [r["seq_id"] for r in results], key="detail_seq")
        render_sequence_detail(next(r for r in results if r["seq_id"] == sel))

        render_shap_section(results, models, feature_names)
    elif "batch_results" in st.session_state:
        st.error("No sequences could be processed. "
                 + "; ".join(f"{rid}: {why}" for rid, why in
                             st.session_state.get("batch_failures", [])))


if __name__ == "__main__":
    main()