# HDRPredictor — HIV-1 Pol/RT Drug Resistance Predictor

A web-based decision-support prototype that predicts HIV-1 drug resistance from **pol/RT sequences** using a **hybrid machine-learning + expert-rules framework**, developed as part of an MPhil Biotechnology thesis (Quaid-i-Azam University, Islamabad).

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-TBD-lightgrey)](#license)

**Live app:** [[insert your Streamlit Community Cloud URL here after deployment](https://hdrpredictoridmpldepartmentofbiotechnologyappu-vjg2epwkzh8cvxj.streamlit.app/)]

---

## Overview

This tool predicts resistance to five first-line reverse transcriptase (RT) inhibitors:

| Drug | Class | Best model | Test AUC |
|------|-------|-----------|----------|
| Tenofovir disoproxil fumarate (TDF) | NtRTI | XGBoost | 0.961 |
| Lamivudine (3TC) | NRTI | Random Forest | 0.985 |
| Zidovudine (AZT) | NRTI | XGBoost | 0.950 |
| Efavirenz (EFV) | NNRTI | Random Forest | 0.953 |
| Nevirapine (NVP) | NNRTI | Random Forest | 0.964 |

Models were trained on the Stanford HIV Drug Resistance Database (HIVdb) genotype–phenotype datasets. Because these data are overwhelmingly subtype B, the pipeline uses **subtype-aware sample weighting** and a deliberately compact set of **118 subtype-agnostic features** (binary resistance-position indicators plus ordinal amino-acid states after alignment to the HXB2 reference), so that predictions generalise to non-B subtypes such as those circulating in Pakistan.

## How it works

1. **Input** — one or more HIV-1 pol/RT sequences (protein or DNA/RNA) in FASTA format.
2. **Alignment** — each sequence is aligned to the HXB2 RT reference (GenBank K03455).
3. **Feature engineering** — 118 subtype-agnostic features are derived (no subtype-background polymorphisms).
4. **ML prediction** — the best validated model per drug (Random Forest, XGBoost or L1-regularised logistic regression) returns a resistance probability at its optimised decision threshold (Youden's J).
5. **Rules engine** — a reimplementation of the Stanford HIVdb penalty-score system (Tang et al., 2012) returns an interpretation band per drug.
6. **Hybrid call** — the ML call and rules call are combined, and each prediction is labelled with a confidence class reflecting sequence coverage (full-length vs. partial RT).
7. **Explainability** — SHAP values show which mutations drive each prediction.

Models are frozen at deployment (loaded read-only from `models/best_models/`); no retraining or data storage occurs on the server.

## Repository structure

```
hiv-dr-predictor/
├── hiv_dr_app.py              # Streamlit application (HDRPredictor)
├── requirements.txt           # Python dependencies (app)
├── packages.txt               # System packages (Streamlit Cloud)
├── environment.yml            # Conda environment (offline use)
├── logo_qau.png, logo_idmpl.png
├── models/best_models/        # Frozen per-drug models + metadata
├── data/
│   ├── raw/                   # Stanford HIVdb datasets, HXB2 reference, Pakistani sequences
│   └── processed/             # Thresholds and feature names used by the app
└── scripts/                   # Steps 01–16 of the reproducible pipeline
```

## Running locally

```bash
git clone https://github.com/<username>/hiv-dr-predictor.git
cd hiv-dr-predictor
pip install -r requirements.txt
streamlit run hiv_dr_app.py
```

## Data sources

- Training data: [Stanford HIV Drug Resistance Database (HIVdb)](https://hivdb.stanford.edu/) genotype–phenotype datasets.
- Application sequences: 60 HIV-1 pol sequences from NCBI GenBank and 21 laboratory-generated sequences (Infectious Diseases and Molecular Pathology Lab, Quaid-i-Azam University, Islamabad).

## Citation

If you use this tool or the pipeline, please cite:

> Fatima, A. Subtype-aware machine learning prediction of HIV-1 reverse transcriptase drug resistance in Pakistani isolates, with structure-based rationalisation of key resistance mutations. MPhil Thesis, Quaid-i-Azam University, Islamabad (in preparation, 2026).

## Disclaimer

This application is a **research prototype for surveillance and research use only**. It is **not** a clinically validated diagnostic and must not be used for individual treatment decisions. Predictions on partial sequences carry lower confidence. Uploads to the public Streamlit Community Cloud instance are not privacy-protected.

## License

To be chosen by the author (e.g., MIT) before making the repository public.

## Contact
Dr. Muhammad Ali (Supervisor & PI) - alibiotech01@gmail.com
Adeeba Fatima — adeeba.22511007@bit.qau.edu.pk
