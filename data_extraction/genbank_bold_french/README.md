# genbank_bold_french

## Purpose

The `genbank_bold_french` folder manages the cleaning and taxonomic standardization of the French **Diat.barcode** database (`french.xlsx`), executes the **three-way integration** with the previously merged GenBank + BOLD dataset into a single master reference dataset (`merged_with_french.csv`), and generates the final abundance-thresholded datasets (`merged_min5.csv`, `merged_min10.csv`, `merged_min20.csv`) used across all downstream machine learning benchmarks.

## Folder Contents

| File | Purpose | Input | Output |
|---|---|---|---|
| [`french.xlsx`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/french.xlsx) | Primary raw external data file containing the Diat.barcode database export | External download (INRAE Diat.barcode) | N/A (Source data) |
| [`french_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/french_cleaner.py) | Parses raw Excel data, filters for *rbcL*, applies basic QC, and standardizes column schema | `french.xlsx` | `french_rbcl_clean.csv` |
| [`species_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/species_cleaner.py) | Filters out 15 confirmed non-diatom contaminant genera from the cleaned French data | `french_rbcl_clean.csv` | `french_rbcl_clean_diatoms.csv`, `removed_non_diatoms.csv` |
| [`non_standard_yeet.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/non_standard_yeet.py) | Removes specific non-diatom species and non-standard taxonomic names (`cf.`, `aff.`, `group`, `lineage`) | `french_rbcl_clean_diatoms.csv` | `french_rbcl_standard.csv`, `removed_nonstandard.csv`, `removed_non_diatoms.csv` |
| [`merge_data.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/merge_data.py) | Merges the 2-way GenBank+BOLD dataset with the standardized French dataset into a single deduplicated master dataset | `merged_rbcl_clean.csv`, `french_rbcl_standard.csv` | `merged_with_french.csv` |
| [`data_splitter.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/data_splitter.py) | Partitions the master dataset by species abundance thresholds into `min5`, `min10`, and `min20` subsets | `merged_with_french.csv` | `merged_min5.csv`, `merged_min10.csv`, `merged_min20.csv` |
| [`species_count.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/species_count.py) | Reporting utility computing sequence counts per species for the master merged dataset | `merged_with_french.csv` | `species_counts.csv` |
| [`experiment_results.csv`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/experiment_results.csv) | Empirical benchmark results table recording performance across 12 experiments on the thresholded datasets | Benchmark evaluation runs | N/A (Result artifact) |

## Workflow

The processing and integration workflow executes in sequential phases:

```mermaid
flowchart TD
    A[french.xlsx] -->|french_cleaner.py| B[french_rbcl_clean.csv]
    B -->|species_cleaner.py| C[french_rbcl_clean_diatoms.csv]
    C -->|non_standard_yeet.py| D[french_rbcl_standard.csv]
    E[merged_rbcl_clean.csv] & D -->|merge_data.py| F[merged_with_french.csv]
    F -->|data_splitter.py| G1[merged_min5.csv]
    F -->|data_splitter.py| G2[merged_min10.csv]
    F -->|data_splitter.py| G3[merged_min20.csv]
    F -->|species_count.py| H[species_counts.csv]
    G1 & G2 & G3 -.-> I[Classical_Benchmark]
```

1. **Initial Cleaning (`french_cleaner.py`):** Loads `french.xlsx`, filters for marker `rbcL`, standardizes sequences, applies length ($\ge 400$ bp) and ambiguity ($N \le 5\%$) criteria, and aligns schema.
2. **Genus Curation (`species_cleaner.py`):** Excludes 15 contaminant plant and algal genera that are not diatoms.
3. **Taxonomic Standardization (`non_standard_yeet.py`):** Removes confirmed non-diatom species and non-standard nomenclature patterns (`cf.`, `aff.`, `group`, `lineage`, `complex`, `/`).
4. **Three-Way Merge (`merge_data.py`):** Combines `merged_rbcl_clean.csv` (GenBank + BOLD) with `french_rbcl_standard.csv`, deduplicates accessions and sequences, and exports `merged_with_french.csv`.
5. **Threshold Partitioning (`data_splitter.py`):** Subsets `merged_with_french.csv` into `min5`, `min10`, and `min20` sequence-per-species datasets for modeling.
6. **Reporting (`species_count.py`):** Generates an abundance frequency summary of the master dataset.

## Data Processing

- **French Database Cleaning (`french_cleaner.py`):**
  - Renames `Sequence ID` $\rightarrow$ `Accession`, `Amplified region` $\rightarrow$ `Marker`.
  - Filters strictly for `Marker.str.lower() == "rbcl"`.
  - Removes rows with missing or blank `Species` or `Sequence`.
  - Filters uncertain taxonomy with regex:
    ```python
    bad_patterns = [r"\bsp\.", r"\bcf\.", r"\baff\.", r"\bcomplex\b", r"uncultured", r"environmental", r"unknown"]
    ```
  - Standardizes sequences: uppercase, whitespace stripped.
  - Length filter: length $\ge 400$ bp.
  - Base validation: `VALID = set("ACGTNRYKMSWBDHV")`.
  - Ambiguity filter: $N_{\text{fraction}} \le 0.05$.
  - Adds standard taxonomy columns (`Kingdom`, `Phylum`, `Class`, `Order`, `Family` = `pd.NA`) and sets `Source = "FrenchDB"`.

- **Contaminant Removal (`species_cleaner.py` & `non_standard_yeet.py`):**
  - The Diat.barcode database contains barcode records of outgroup non-diatom organisms.
  - `species_cleaner.py` filters out 15 non-diatom genera: *Azolla*, *Bangia*, *Bolidomonas*, *Chara*, *Mougeotia*, *Pinus*, *Pseudictyota*, *Quercus*, *Ralfsiella*, *Solanum*, *Spirogyra*, *Trigonium*, *Ulothrix*, *Zea*, *Zygnema*.
  - `non_standard_yeet.py` explicitly drops 14 specific non-diatom species (*Azolla rubra*, *Bangia atropurpurea*, *Chilomonas paramecium*, *Danthonia intermedia*, *Dinobryon sociale*, *Mougeotia transeaui*, *Pinus pinea*, *Quercus monimotricha*, *Quercus robur*, *Solanum lycopersicum*, *Spirogyra gracilis*, *Ulothrix zonata*, *Zea mays*, *Zygnema aplanosporum*) and purges non-standard designations (`\bsp\b`, `\bgroup\b`, `\blineage\b`, `complex`, `/`, `\bcf\b`, `\baff\b`).

- **Master Dataset Merge (`merge_data.py`):**
  - Concatenates `merged_rbcl_clean.csv` (GenBank + BOLD) and `french_rbcl_standard.csv` (French).
  - Deduplicates accessions (`drop_duplicates(subset="Accession")`).
  - Deduplicates exact DNA sequences (`drop_duplicates(subset="Sequence")`).
  - Checks for conflicting taxonomic labels across identical sequences.
  - Sorts by `Species` and `Accession`, saving `merged_with_french.csv`.

- **Abundance Filtering (`data_splitter.py`):**
  - Computes sequence frequency per species using `value_counts()`.
  - Extracts subsets meeting minimum sequence thresholds:
    - `merged_min5.csv`: species with $\ge 5$ sequences (279 species, 3,665 sequences).
    - `merged_min10.csv`: species with $\ge 10$ sequences (97 species, 2,482 sequences).
    - `merged_min20.csv`: species with $\ge 20$ sequences (28 species, 1,562 sequences).

## Dependencies

- **Python Libraries:** `pandas`, `openpyxl` (required for reading `french.xlsx`).
- **Dependencies on Other Folders:** Requires `merged_rbcl_clean.csv` generated by `data_extraction/GenBank_and_BOLD/merge_datasets.py`.
- **Static Assets:** Requires `french.xlsx` located in this folder.

## Outputs

- `french_rbcl_clean.csv`: Cleaned French database export.
- `french_rbcl_clean_diatoms.csv`: French dataset with non-diatom genera removed.
- `removed_non_diatoms.csv`: Log of removed non-diatom records.
- `removed_nonstandard.csv`: Log of removed non-standard taxonomy records.
- `french_rbcl_standard.csv`: Standardized, curated French barcode dataset.
- `merged_with_french.csv`: Master 3-database merged dataset (GenBank + BOLD + French Diat.barcode).
- `merged_min5.csv`: Benchmark dataset with $\ge 5$ sequences per species (279 species).
- `merged_min10.csv`: Benchmark dataset with $\ge 10$ sequences per species (97 species).
- `merged_min20.csv`: Benchmark dataset with $\ge 20$ sequences per species (28 species).
- `species_counts.csv`: Frequency table of species in `merged_with_french.csv`.
- `experiment_results.csv`: Empirical evaluation metrics across 12 classical ML baseline experiments.

## Reproducibility Notes

- **Working Directory:** Run all scripts with the working directory set to `data_extraction/genbank_bold_french/`.
- **Execution Pipeline:**
  ```bash
  python french_cleaner.py
  python species_cleaner.py
  python non_standard_yeet.py
  python merge_data.py
  python data_splitter.py
  python species_count.py
  ```

## Relationship to the Overall Pipeline

`genbank_bold_french` is the **final data integration stage** of the project:
- Its outputs `merged_min5.csv` and `merged_min10.csv` are the production datasets loaded directly by `Classical_Benchmark/Naive_Bayes/nb_benchmark.ipynb` and `Classical_Benchmark/XGBoost/XGBoost_Benchmark_Results.ipynb`.
- These datasets form the foundation for all upcoming statistical significance testing (McNemar's, Cochran's Q) and transformer-based DNABERT fine-tuning as outlined in the root `README.md`.
