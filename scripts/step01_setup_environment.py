#!/usr/bin/env python3
"""
STEP 01: Environment Setup
===========================
Verifies that all required Python packages are installed in your conda
environment and creates the project directory structure.

WHY THIS STEP EXISTS:
Before running any analysis, we need to make sure the computational
environment is reproducible. This script checks every package the pipeline
needs and tells you exactly what to install if anything is missing.

Usage:
    conda activate hiv_research
    python scripts/step01_setup_environment.py

Author: Adeeba Fatima (M.Phil candidate, QAU)
        Supervisor: Dr. Muhammad Ali
"""

import os
import sys
import subprocess

# ─── CONFIGURATION ───────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# All packages the pipeline needs, grouped by purpose
REQUIRED_PACKAGES = {
    # Core data science
    "pandas": "Data manipulation (DataFrames, CSV/TSV reading)",
    "numpy": "Numerical arrays and math",
    "scipy": "Statistics",

    # Machine learning
    "sklearn": "Random Forest, LASSO, cross-validation, metrics",
    "xgboost": "Gradient boosting (XGBoost algorithm)",
    "joblib": "Saving/loading trained models",

    # Bioinformatics
    "Bio": "Biopython — sequence parsing, translation, alignment",

    # Visualization
    "matplotlib": "Plotting figures",
    "seaborn": "Statistical visualizations",

    # Interpretability
    "shap": "SHAP values for explaining model predictions",

    # Web app
    "streamlit": "Interactive web application",
    "PIL": "Image handling (logos, figures)",
}

# Directory structure the project needs
DIRECTORIES = [
    "data/raw",
    "data/raw/pol",
    "data/raw/pakistani_ncbi",
    "data/processed",
    "scripts",
    "models/best_models",
    "models/all_models",
    "results/tables",
    "results/figures",
    "results/predictions",
    "app",
]


def check_packages():
    """Check each required package and report what's missing."""
    print("=" * 60)
    print("STEP 01: Environment Setup")
    print("=" * 60)

    missing = []
    installed = []

    for package, purpose in REQUIRED_PACKAGES.items():
        try:
            __import__(package)
            installed.append(f"  ✓ {package:15s} — {purpose}")
        except ImportError:
            missing.append(package)
            print(f"  ✗ {package:15s} — MISSING — {purpose}")
        except Exception as e:
            # Some packages (e.g., streamlit) may fail due to dependency
            # conflicts (protobuf version mismatch), not missing install
            print(f"  ⚠ {package:15s} — INSTALLED BUT ERROR — {purpose}")
            print(f"    Error: {str(e)[:80]}")
            print(f"    Try: pip install --upgrade protobuf")
            missing.append(package)

    print(f"\n  {len(installed)} packages found, {len(missing)} missing.")

    if missing:
        print(f"\n  Install missing packages with:")
        print(f"  pip install {' '.join(missing)}")
        print("\n  Or with conda:")
        for pkg in missing:
            print(f"  conda install -c conda-forge {pkg}")
        print("\n  After installing, re-run this script to verify.")
        return False

    print("\n  All packages installed correctly!")
    return True


def create_directories():
    """Create the project directory structure."""
    print("\n  Creating directory structure...")
    for d in DIRECTORIES:
        full_path = os.path.join(PROJECT_ROOT, d)
        os.makedirs(full_path, exist_ok=True)
        # Check if directory has any files
        contents = os.listdir(full_path) if os.path.exists(full_path) else []
        status = " (empty)" if not contents else f" ({len(contents)} files)"
        print(f"    {d}{status}")

    print("\n  Directory structure ready!")


def write_requirements():
    """Write a requirements.txt file with exact package versions."""
    import importlib
    req_path = os.path.join(PROJECT_ROOT, "requirements.txt")

    lines = ["# HIV-1 Drug Resistance Prediction Pipeline", "# Install with: pip install -r requirements.txt", ""]

    for package in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(package)
            version = getattr(mod, "__version__", "unknown")
            # Map import name to pip name
            pip_name = {
                "sklearn": "scikit-learn",
                "Bio": "biopython",
                "PIL": "Pillow",
            }.get(package, package)
            lines.append(f"{pip_name}=={version}")
        except ImportError:
            lines.append(f"# {package} — NOT INSTALLED")

    with open(req_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n  requirements.txt written to: {req_path}")


def verify_data_files():
    """Check that required data files exist."""
    print("\n  Checking data files...")

    checks = [
        ("data/raw/NRTI_dataset_complete.txt", "Stanford HIVdb NRTI dataset"),
        ("data/raw/NNRTI_dataset_complete.txt", "Stanford HIVdb NNRTI dataset"),
        ("data/raw/pakistani_ncbi/pakistani_ncbi_pol_protein.fasta", "Pakistani NCBI pol proteins"),
    ]

    all_found = True
    for rel_path, description in checks:
        full_path = os.path.join(PROJECT_ROOT, rel_path)
        if os.path.exists(full_path):
            size_mb = os.path.getsize(full_path) / (1024 * 1024)
            print(f"    ✓ {rel_path} ({size_mb:.1f} MB) — {description}")
        else:
            print(f"    ✗ {rel_path} — MISSING — {description}")
            all_found = False

    # Check lab sequences
    pol_dir = os.path.join(PROJECT_ROOT, "data/raw/pol")
    if os.path.exists(pol_dir):
        fasta_count = len([f for f in os.listdir(pol_dir) if f.endswith(".fasta")])
        print(f"    ✓ data/raw/pol/ ({fasta_count} FASTA files) — Lab RT/pol sequences")
    else:
        print(f"    ✗ data/raw/pol/ — MISSING — Lab RT/pol sequences")
        all_found = False

    if not all_found:
        print("\n  WARNING: Some data files are missing. The pipeline will fail")
        print("  at the step that needs them. See README.md for data sources.")

    return all_found


def main():
    ok = check_packages()
    create_directories()

    if ok:
        write_requirements()

    verify_data_files()

    print("\n" + "=" * 60)
    if ok:
        print("  Environment ready! Next step:")
        print("  python scripts/step02_load_stanford_data.py")
    else:
        print("  Install missing packages, then re-run this script.")
    print("=" * 60)


if __name__ == "__main__":
    main()
