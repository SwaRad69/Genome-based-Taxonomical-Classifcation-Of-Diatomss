# Diatom *rbcL* DNA Barcode Classification & Extractor

An end-to-end bioinformatics and machine learning pipeline for retrieving, cleaning, merging, and classifying diatom (*Bacillariophyta*) DNA sequences using the *rbcL* marker gene and k-mer feature representation.

---

## Project Overview

Diatoms (*Bacillariophyta*) are single-celled photosynthetic microalgae used extensively as bioindicators for aquatic health and water quality monitoring. Species identification via conventional microscopy can be time-consuming and requires specialized taxonomic expertise.

This repository provides a complete automated pipeline that:
1. Retrieves public diatom barcode data directly from the **BOLD Systems Portal API**.
2. Integrates and standardizes data from **GenBank** and **BOLD Systems**.
3. Cleans sequences by length, base ambiguity, and taxonomic accuracy.
4. Builds threshold-filtered datasets (`min5`, `min10`, `min20` sequences per species).
5. Converts DNA sequences into **k-mer count features** ($k=6$).
6. Trains and benchmarks four machine learning classifiers (**Multinomial Naive Bayes**, **Linear SVM**, **Random Forest**, and **XGBoost**) across 12 automated experiments.

---

## Features

- **Automated Data Retrieval**: Fetches *Bacillariophyta* metadata and sequences using the 3-step BOLD Systems Portal API flow (`preprocessor` $\rightarrow$ `query` $\rightarrow$ `download`).
- **Rigorous Data Quality Control**:
  - Filters strictly for the *rbcL* chloroplast marker gene.
  - Strips non-definitive taxonomy (`sp.`, `cf.`, `aff.`, `complex`, `uncultured`, `environmental`, `unknown`).
  - Validates IUPAC nucleotide base codes (`ACGTNRYKMSWBDHV`).
  - Removes short sequences ($< 400$ bp) and high-ambiguity reads ($N > 5\%$).
- **Multi-Source Data Integration**: Combines GenBank and BOLD records into a single deduplicated dataset.
- **Species Abundance Filtering**: Generates balanced subsets based on species frequency thresholds ($\ge 5$, $\ge 10$, and $\ge 20$ sequences/species).
- **k-Mer Feature Representation**: Tokenizes raw DNA sequences into overlapping $6$-mers for numerical vectorization.
- **Automated ML Benchmarking**: Executes 12 experiments (3 datasets $\times$ 4 models) with stratified 80/10/10 train/validation/test splits.
- **Reproducible Metrics Export**: Outputs comprehensive metrics (Accuracy, Precision, Recall, F1-Score) to `experiment_results.csv`.

---

## File Structure

```text
.
├── bold_downloader.py          # Streams metadata & sequences from BOLD Portal API
├── bold_cleaner.py             # Cleans raw BOLD dataset (marker, taxonomy, length, N-fraction)
├── data_clean.py               # Cleans raw GenBank diatom dataset
├── merge_datasets.py           # Merges GenBank & BOLD datasets and removes duplicate sequences
├── species_filer.py            # Calculates species counts and generates min5, min10, min20 subsets
├── models.ipynb                # Modular Jupyter notebook executing the 12 ML experiments
├── checknum.py                 # Utility script to inspect dataset columns and missing species
├── diatom_rbcl_dataset.csv     # Raw GenBank rbcL dataset
├── bold_raw.tsv                # Raw BOLD Portal metadata export
├── merged_rbcl_clean.csv       # Unified deduplicated dataset
├── merged_rbcl_min5.csv        # Dataset filtered for species with >= 5 sequences (195 species)
├── merged_rbcl_min10.csv       # Dataset filtered for species with >= 10 sequences (59 species)
├── merged_rbcl_min20.csv       # Dataset filtered for species with >= 20 sequences (17 species)
├── species_counts.csv          # Species frequency abundance table
└── experiment_results.csv      # Exported evaluation metrics for all 12 experiments
```

---

## Dataset

### Data Sources
1. **GenBank**: Public diatom *rbcL* sequence records (`diatom_rbcl_dataset.csv`).
2. **BOLD Systems**: Public barcode records retrieved for phylum *Bacillariophyta* via BOLD Portal API (`bold_raw.tsv`).

### Data Cleaning & Filtering Pipeline
- **Marker Code Filter**: Retains only records where the marker is `rbcL`.
- **Taxonomic Cleaning**: Excludes entries containing uncertain species designations using regular expression patterns (`\bsp\.`, `\bcf\.`, `\baff\.`, `\bcomplex\b`, `uncultured`, `environmental`, `unknown`).
- **Sequence Processing**:
  - Converts sequence text to uppercase and removes whitespaces.
  - Length Threshold: Sequence length $\ge 400$ bp.
  - Base Validation: Ensures sequences contain valid IUPAC nucleotide characters (`ACGTNRYKMSWBDHV`).
  - Ambiguity Threshold: Fraction of ambiguous `$N$` bases $\le 5\%$.
- **Deduplication**: Removes duplicate DNA sequences across GenBank and BOLD sources.

### Final Datasets
| Dataset File | Min. Sequences / Species | Total Sequences | Total Species |
|---|:---:|:---:|:---:|
| `merged_rbcl_min5.csv` | $\ge 5$ | 2,281 | 195 |
| `merged_rbcl_min10.csv` | $\ge 10$ | 1,413 | 59 |
| `merged_rbcl_min20.csv` | $\ge 20$ | 867 | 17 |

---

## Machine Learning Pipeline

### Preprocessing & Feature Extraction
1. **k-Mer Generation**: DNA sequences are converted into overlapping 6-mers (`k=6`). For example:
   $$\text{Sequence: } \texttt{ATGCGT} \longrightarrow \text{k-mers: } \texttt{"ATGCGT TGCGTA ..."}$$
2. **Target Encoding**: Species scientific names are integer-encoded using `LabelEncoder`.
3. **Vectorization**: Extracted 6-mers are vectorized into term-frequency matrices using `CountVectorizer()`.
4. **Data Splitting**: Stratified split into **80% Training**, **10% Validation**, and **10% Test** sets (`random_state=42`).

### Machine Learning Models Evaluated
- **Multinomial Naive Bayes**: `MultinomialNB()`
- **Linear SVM**: `LinearSVC(random_state=42, max_iter=2000)`
- **Random Forest**: `RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)`
- **XGBoost**: `XGBClassifier(eval_metric="mlogloss", random_state=42, n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8)`

---

## Workflow

```mermaid
flowchart TD
    A[BOLD Portal API / GenBank] --> B[bold_downloader.py]
    B --> C[bold_cleaner.py & data_clean.py]
    C --> D[merge_datasets.py]
    D --> E[merged_rbcl_clean.csv]
    E --> F[species_filer.py]
    F --> G1[merged_rbcl_min5.csv]
    F --> G2[merged_rbcl_min10.csv]
    F --> G3[merged_rbcl_min20.csv]
    G1 & G2 & G3 --> H[models.ipynb]
    H --> I[experiment_results.csv]
```

1. **Download Data**: Stream metadata and sequences from BOLD Systems API.
2. **Clean Datasets**: Filter sequence length, ambiguity, and uncertain taxonomies for both GenBank and BOLD sources.
3. **Merge Datasets**: Concatenate sources and deduplicate DNA sequences.
4. **Filter Thresholds**: Generate `min5`, `min10`, and `min20` species abundance subsets.
5. **Train & Evaluate**: Run `models.ipynb` to execute 12 automated experiments and export metrics.

---

## Results Summary

Metrics from `experiment_results.csv`:

| Dataset | Model | Classes | Train Size | Test Size | Val Accuracy | Test Accuracy | Test F1-Score |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`merged_rbcl_min5.csv`** | Multinomial Naive Bayes | 195 | 1824 | 229 | 29.39% | 28.38% | 0.2028 |
| | **Linear SVM** | 195 | 1824 | 229 | **92.98%** | **94.32%** | **0.9291** |
| | Random Forest | 195 | 1824 | 229 | 90.79% | 93.01% | 0.9132 |
| | XGBoost | 195 | 1824 | 229 | 90.79% | 90.83% | 0.8952 |
| **`merged_rbcl_min10.csv`** | Multinomial Naive Bayes | 59 | 1129 | 142 | 45.77% | 49.30% | 0.4085 |
| | **Linear SVM** | 59 | 1129 | 142 | **99.30%** | **98.59%** | **0.9803** |
| | Random Forest | 59 | 1129 | 142 | 99.30% | 97.18% | 0.9598 |
| | XGBoost | 59 | 1129 | 142 | 97.89% | 96.48% | 0.9530 |
| **`merged_rbcl_min20.csv`** | Multinomial Naive Bayes | 17 | 693 | 87 | 81.61% | 86.21% | 0.8202 |
| | **Linear SVM** | 17 | 693 | 87 | **100.00%** | **100.00%** | **1.0000** |
| | **Random Forest** | 17 | 693 | 87 | **98.85%** | **100.00%** | **1.0000** |
| | **XGBoost** | 17 | 693 | 87 | **98.85%** | **100.00%** | **1.0000** |

---

## Installation

### Prerequisites
- Python 3.10+

### Clone & Install Dependencies
```bash
# Clone repository
git clone https://github.com/your-username/diatom-rbcl-classifier.git
cd diatom-rbcl-classifier

# Install required Python packages
pip install pandas numpy scikit-learn xgboost biopython requests
```

---

## Requirements

The required Python packages for this repository are:
```text
pandas
numpy
scikit-learn
xgboost
biopython
requests
```

---

## Usage

### 1. Download BOLD Systems Data
```bash
python bold_downloader.py
```

### 2. Clean GenBank & BOLD Datasets
```bash
python data_clean.py
python bold_cleaner.py
```

### 3. Merge & Deduplicate Datasets
```bash
python merge_datasets.py
```

### 4. Create Abundance Subsets (`min5`, `min10`, `min20`)
```bash
python species_filer.py
```

### 5. Execute Machine Learning Experiments
Open and execute `models.ipynb` in Jupyter Notebook / JupyterLab, or run via Python:
```bash
python -c "
import json
with open('models.ipynb') as f:
    nb = json.load(f)
code = '\n\n'.join([''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'])
exec(code)
"
```

---

## Future Work

- **Multi-Marker Integration**: Combine *rbcL* with additional marker genes (e.g., 18S rDNA, COI) to improve resolution for closely related species.
- **Deep Learning Architectures**: Explore 1D Convolutional Neural Networks (1D-CNN) and transformer-based DNA foundation models (e.g., DNABERT).
- **Hyperparameter Optimization**: Perform systematic grid/random search tuning on SVM and XGBoost models.
- **Cross-Validation**: Incorporate $k$-fold cross-validation to evaluate model variance across dataset folds.

---

