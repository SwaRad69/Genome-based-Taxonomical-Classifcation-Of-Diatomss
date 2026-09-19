# Data Extraction

## 1. Overview

The `data_extraction` component is responsible for the end-to-end bioinformatics pipeline that collects, parses, cleans, taxonomically standardizes, and integrates diatom (*Bacillariophyta*) chloroplast *rbcL* DNA barcode sequences. 

The pipeline ingests records from three primary public repositories:
1. **NCBI GenBank** (via Entrez API)
2. **BOLD Systems** (Barcode of Life Data System, via Portal API)
3. **Diat.barcode** (INRAE French Diatom Barcode Database, via curated Excel export)

It harmonizes their divergent schemas, enforces stringent molecular and taxonomic quality controls, eliminates duplicate sequences across databases, and partitions the resulting master dataset into standardized abundance-thresholded subsets (`min5`, `min10`, `min20`) used for downstream classical machine learning benchmarks and deep learning foundation models (e.g., DNABERT).

---

## 2. Directory Structure

The actual structure of `data_extraction` following the conservative cleanup is:

```text
data_extraction/
├── genbank_only/
│   ├── data_clean.py
│   ├── data_download.py
│   ├── data_extractor.py
│   └── README.md
├── GenBank_and_BOLD/
│   ├── bold_cleaner.py
│   ├── bold_downloader.py
│   ├── checking.ipynb
│   ├── merge_datasets.py
│   └── README.md
├── genbank_bold_french/
│   ├── data_splitter.py
│   ├── experiment_results.csv
│   ├── french.xlsx
│   ├── french_cleaner.py
│   ├── merge_data.py
│   ├── non_standard_yeet.py
│   ├── README.md
│   ├── species_cleaner.py
│   └── species_count.py
└── README.md
```

---

## 3. Pipeline Overview

Data extraction operates as a 3-stage progressive integration pipeline:

```mermaid
flowchart TD
    subgraph Stage1["Stage 1: NCBI GenBank (genbank_only/)"]
        A1[NCBI Entrez API] --> A2[data_download.py]
        A2 -->|diatom_rbcl_all_records.gb| A3[data_extractor.py]
        A3 -->|diatom_rbcl_dataset.csv| A4[data_clean.py]
        A4 -->|diatom_rbcl_dataset_clean.csv| A5[Clean GenBank Dataset]
    end

    subgraph Stage2["Stage 2: BOLD Systems & 2-Way Merge (GenBank_and_BOLD/)"]
        B1[BOLD Portal API] --> B2[bold_downloader.py]
        B2 -->|bold_raw.tsv| B3[bold_cleaner.py]
        B3 -->|bold_rbcl_clean.csv| B4[Clean BOLD Dataset]
        A5 & B4 --> B5[merge_datasets.py]
        B5 -->|merged_rbcl_clean.csv| B6[Merged GenBank + BOLD]
    end

    subgraph Stage3["Stage 3: French Diat.barcode & Final Merge (genbank_bold_french/)"]
        C1[french.xlsx] --> C2[french_cleaner.py]
        C2 -->|french_rbcl_clean.csv| C3[species_cleaner.py]
        C3 -->|french_rbcl_clean_diatoms.csv| C4[non_standard_yeet.py]
        C4 -->|french_rbcl_standard.csv| C5[merge_data.py]
        B6 & C5 --> C5
        C5 -->|merged_with_french.csv| C6[data_splitter.py]
        C6 --> D1[merged_min5.csv]
        C6 --> D2[merged_min10.csv]
        C6 --> D3[merged_min20.csv]
    end

    subgraph Downstream["Downstream Consumers"]
        D1 & D2 --> E1[Classical_Benchmark/Naive_Bayes]
        D1 & D2 --> E2[Classical_Benchmark/XGBoost]
        D1 & D2 --> E3[Future DNABERT Fine-Tuning]
    end
```

1. **Stage 1 (GenBank):** Connects to NCBI Entrez, downloads raw GenBank flat files (`.gb`), parses *rbcL* gene features and taxonomy into CSV, and filters sequence length, ambiguous base fraction, and duplicate accessions.
2. **Stage 2 (GenBank + BOLD):** Queries the BOLD Systems Portal API across its 3-step endpoint sequence, cleans BOLD metadata to match the GenBank schema, and executes a deduplicated two-way merge resulting in `merged_rbcl_clean.csv`.
3. **Stage 3 (French Diat.barcode & Final Master Merge):** Ingests raw `french.xlsx`, strips non-diatom contaminant plant/algal taxa, removes non-standard nomenclature, performs the master three-way merge into `merged_with_french.csv`, and partitions the final datasets by species sequence count thresholds.

---

## 4. Folder-by-Folder Description

### [`genbank_only/`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only)
* **Purpose:** Handles direct API retrieval, record extraction, and biological QC for all NCBI GenBank diatom *rbcL* sequences.
* **Important Files:**
  - [`data_download.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_download.py)
  - [`data_extractor.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_extractor.py)
  - [`data_clean.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_clean.py)
  - [`README.md`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/README.md)
* **Inputs:** NCBI Entrez API (`nucleotide` database).
* **Outputs:** `diatom_rbcl_all_records.gb`, `diatom_rbcl_dataset.csv`, `diatom_rbcl_dataset_clean.csv`.
* **Dependencies:** `Bio.Entrez`, `Bio.SeqIO`, `pandas`, `tqdm`, `urllib`, `ssl`.

### [`GenBank_and_BOLD/`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD)
* **Purpose:** Downloads and curates BOLD Systems Portal records, aligns BOLD attributes with the GenBank schema, and merges the two databases with exact sequence deduplication.
* **Important Files:**
  - [`bold_downloader.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/bold_downloader.py)
  - [`bold_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/bold_cleaner.py)
  - [`merge_datasets.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/merge_datasets.py)
  - [`checking.ipynb`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/checking.ipynb)
  - [`README.md`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/README.md)
* **Inputs:** BOLD Systems Portal API (`tax:Bacillariophyta`), `genbank_rbcl_dataset_clean.csv` (from `genbank_only`).
* **Outputs:** `bold_raw.tsv`, `bold_rbcl_metadata.csv`, `bold_rbcl.fasta`, `bold_rbcl_clean.csv`, `merged_rbcl_clean.csv`.
* **Dependencies:** `requests`, `pandas`, `Bio.SeqIO`, `matplotlib`.

### [`genbank_bold_french/`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french)
* **Purpose:** Parses and curates the French Diat.barcode database export, executes the master three-way merge with the GenBank + BOLD dataset, and splits the final master dataset into abundance-filtered subsets.
* **Important Files:**
  - [`french.xlsx`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/french.xlsx)
  - [`french_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/french_cleaner.py)
  - [`species_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/species_cleaner.py)
  - [`non_standard_yeet.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/non_standard_yeet.py)
  - [`merge_data.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/merge_data.py)
  - [`data_splitter.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/data_splitter.py)
  - [`species_count.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/species_count.py)
  - [`experiment_results.csv`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/experiment_results.csv)
  - [`README.md`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/README.md)
* **Inputs:** `french.xlsx` (static source export), `merged_rbcl_clean.csv` (from `GenBank_and_BOLD`).
* **Outputs:** `french_rbcl_clean.csv`, `french_rbcl_clean_diatoms.csv`, `french_rbcl_standard.csv`, `merged_with_french.csv`, `merged_min5.csv`, `merged_min10.csv`, `merged_min20.csv`, `species_counts.csv`.
* **Dependencies:** `pandas`, `openpyxl`.

---

## 5. Script Overview

| Script | Purpose | Inputs | Outputs | Pipeline Stage |
|---|---|---|---|---|
| [`data_download.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_download.py) | Queries NCBI Entrez API and downloads raw flat files | NCBI Entrez Nucleotide Database | `diatom_rbcl_all_records.gb` | Stage 1 — GenBank Download |
| [`data_extractor.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_extractor.py) | Parses GenBank flat files into structured CSV with taxonomy and *rbcL* sequence | `diatom_rbcl_all_records.gb` | `diatom_rbcl_dataset.csv` | Stage 1 — GenBank Parsing |
| [`data_clean.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_clean.py) | Applies quality filters (length $\ge 400$, ambiguity $\le 5\%$, valid bases, deduplication) | `diatom_rbcl_dataset.csv` | `diatom_rbcl_dataset_clean.csv` | Stage 1 — GenBank Cleaning |
| [`bold_downloader.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/bold_downloader.py) | Streams BOLD Systems records via 3-step Portal API flow | BOLD Portal API | `bold_raw.tsv`, `bold_rbcl_metadata.csv`, `bold_rbcl.fasta` | Stage 2 — BOLD Download |
| [`bold_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/bold_cleaner.py) | Cleans BOLD metadata, removes uncertain taxonomy, and maps columns to GenBank schema | `bold_raw.tsv` | `bold_rbcl_clean.csv` | Stage 2 — BOLD Cleaning |
| [`merge_datasets.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/merge_datasets.py) | Merges GenBank + BOLD data and deduplicates exact DNA sequences | `genbank_rbcl_dataset_clean.csv`, `bold_rbcl_clean.csv` | `merged_rbcl_clean.csv` | Stage 2 — Two-Way Integration |
| [`french_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/french_cleaner.py) | Reads `french.xlsx`, filters *rbcL*, applies basic QC, aligns schema | `french.xlsx` | `french_rbcl_clean.csv` | Stage 3 — French Ingestion |
| [`species_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/species_cleaner.py) | Filters out 15 confirmed non-diatom contaminant genera from French data | `french_rbcl_clean.csv` | `french_rbcl_clean_diatoms.csv`, `removed_non_diatoms.csv` | Stage 3 — Contaminant Removal |
| [`non_standard_yeet.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/non_standard_yeet.py) | Purges 14 specific non-diatom species and non-standard taxonomic names (`cf.`, `aff.`, etc.) | `french_rbcl_clean_diatoms.csv` | `french_rbcl_standard.csv`, `removed_nonstandard.csv`, `removed_non_diatoms.csv` | Stage 3 — Taxonomic Standardization |
| [`merge_data.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/merge_data.py) | Master merge of GenBank+BOLD with French data, deduplicating accessions and sequences | `merged_rbcl_clean.csv`, `french_rbcl_standard.csv` | `merged_with_french.csv` | Stage 3 — Master Three-Way Integration |
| [`data_splitter.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/data_splitter.py) | Partitions master dataset into abundance subsets: min 5, min 10, min 20 sequences/species | `merged_with_french.csv` | `merged_min5.csv`, `merged_min10.csv`, `merged_min20.csv` | Stage 3 — Final Abundance Partitioning |
| [`species_count.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/species_count.py) | Computes species sequence frequency table for master dataset | `merged_with_french.csv` | `species_counts.csv` | Stage 3 — Reporting Utility |

---

## 6. Data Flow

The exact file-to-file data handoffs across the pipeline are:

1. `data_download.py` produces `diatom_rbcl_all_records.gb` $\rightarrow$ consumed by `data_extractor.py`.
2. `data_extractor.py` produces `diatom_rbcl_dataset.csv` $\rightarrow$ consumed by `data_clean.py`.
3. `data_clean.py` produces `diatom_rbcl_dataset_clean.csv` $\rightarrow$ transferred as `genbank_rbcl_dataset_clean.csv` $\rightarrow$ consumed by `merge_datasets.py`.
4. `bold_downloader.py` produces `bold_raw.tsv` $\rightarrow$ consumed by `bold_cleaner.py`.
5. `bold_cleaner.py` produces `bold_rbcl_clean.csv` $\rightarrow$ consumed by `merge_datasets.py`.
6. `merge_datasets.py` consumes `genbank_rbcl_dataset_clean.csv` + `bold_rbcl_clean.csv` $\rightarrow$ produces `merged_rbcl_clean.csv`.
7. `french.xlsx` $\rightarrow$ consumed by `french_cleaner.py` $\rightarrow$ produces `french_rbcl_clean.csv`.
8. `french_cleaner.py` produces `french_rbcl_clean.csv` $\rightarrow$ consumed by `species_cleaner.py`.
9. `species_cleaner.py` produces `french_rbcl_clean_diatoms.csv` $\rightarrow$ consumed by `non_standard_yeet.py`.
10. `non_standard_yeet.py` produces `french_rbcl_standard.csv` $\rightarrow$ consumed by `merge_data.py`.
11. `merge_data.py` consumes `merged_rbcl_clean.csv` + `french_rbcl_standard.csv` $\rightarrow$ produces `merged_with_french.csv`.
12. `data_splitter.py` consumes `merged_with_french.csv` $\rightarrow$ produces `merged_min5.csv`, `merged_min10.csv`, and `merged_min20.csv`.
13. `merged_min5.csv` and `merged_min10.csv` $\rightarrow$ consumed by `Classical_Benchmark/Naive_Bayes/nb_benchmark.ipynb` and `Classical_Benchmark/XGBoost/XGBoost_Benchmark_Results.ipynb`.

---

## 7. Data Processing

The actual code across the pipeline enforces the following operations:

### Extraction & Parsing
* **NCBI Entrez Query:** Queries NCBI Nucleotide with organism filter `"Bacillariophyta"`, gene field `rbcL`, and property tags `protists`, `biomol_genomic`, `ddbj_embl_genbank`, `is_nuccore`, and `chloroplast`.
* **GenBank Feature Extraction:** Traverses Biopython `SeqIO` records, locating features where `feature.type == "gene"` and `feature.qualifiers["gene"] == "rbcl"`. Extracts sub-features corresponding specifically to the coding region.
* **BOLD 3-Step Retrieval:** Resolves formal taxon query via `/api/query/preprocessor`, obtains tokenized query ID via `/api/query`, and streams chunked TSV/JSON payloads from `/api/documents/<id>/download`. Sequences are extracted from BCDM columns (`nuc`/`nucleotides`).

### Quality Control & Sequence Cleaning
* **Length Filtering:** Sequences shorter than 400 bp are dropped (`len(sequence) >= 400`).
* **Ambiguous Nucleotide Filter:** Sequences where ambiguous bases exceed 5% are excluded ($N_{\text{fraction}} = \frac{\text{count}(N)}{\text{length}} \le 0.05$).
* **Character Set Validation:**
  - GenBank cleaner checks strict base membership: `VALID = set("ATGCN")`.
  - BOLD and French cleaners validate against extended IUPAC characters: `VALID = set("ACGTNRYKMSWBDHV")`.
* **Standardization:** All nucleotide strings are stripped of internal/trailing whitespace and converted to uppercase.

### Taxonomic Processing & Contaminant Purging
* **Uncertain Label Purging:** Regular expression filtering eliminates unresolved species designations:
  ```python
  bad_patterns = [r"\bsp\.", r"\bcf\.", r"\baff\.", r"\bcomplex\b", r"uncultured", r"environmental", r"unknown"]
  ```
  In `non_standard_yeet.py`, this is extended to catch `\bsp\b`, `\bgroup\b`, `\blineage\b`, `/`, and `complex`.
* **Contaminant Genera Removal (`species_cleaner.py`):** Excludes 15 confirmed outgroup contaminant genera present in Diat.barcode: *Azolla*, *Bangia*, *Bolidomonas*, *Chara*, *Mougeotia*, *Pinus*, *Pseudictyota*, *Quercus*, *Ralfsiella*, *Solanum*, *Spirogyra*, *Trigonium*, *Ulothrix*, *Zea*, *Zygnema*.
* **Contaminant Species Removal (`non_standard_yeet.py`):** Explicitly drops 14 non-diatom species: *Azolla rubra*, *Bangia atropurpurea*, *Chilomonas paramecium*, *Danthonia intermedia*, *Dinobryon sociale*, *Mougeotia transeaui*, *Pinus pinea*, *Quercus monimotricha*, *Quercus robur*, *Solanum lycopersicum*, *Spirogyra gracilis*, *Ulothrix zonata*, *Zea mays*, *Zygnema aplanosporum*.

### Deduplication & Merging
* **Accession Deduplication:** Eliminates repeated entries sharing identical accession IDs within and across sources.
* **Sequence Deduplication:** Exact DNA sequence strings are deduplicated (`drop_duplicates(subset="Sequence", keep="first")`), preventing identical barcodes from inflating support or leaking across training splits.
* **Conflict Validation:** Identifies duplicate sequences mapped to conflicting species annotations.

### Abundance Thresholding (`data_splitter.py`)
* Computes species frequency with `df["Species"].value_counts()`.
* Subsets classes having $\ge 5$, $\ge 10$, and $\ge 20$ sequences per species, preserving all sequences belonging to compliant taxa.

---

## 8. Reproducibility

### Environment & Package Requirements
* Python $\ge$ 3.10
* Required packages:
  ```text
  biopython
  pandas
  requests
  openpyxl
  tqdm
  matplotlib  # (for checking.ipynb)
  ```

### External APIs
* **NCBI Entrez API:** Requires internet connection and a valid contact email configured in `data_download.py` (`Entrez.email = "..."`). Optional NCBI API key increases throughput limit from 3 to 10 requests/sec.
* **BOLD Systems Portal API:** `https://portal.boldsystems.org`. No API key required; rate-limited by standard server timeouts (configured to 120s timeout, 600s for large downloads).

### Execution Sequence
To reproduce the pipeline from scratch:

```bash
# Step 1: GenBank Data Extraction
cd data_extraction/genbank_only
python data_download.py
python data_extractor.py
python data_clean.py
cp diatom_rbcl_dataset_clean.csv ../GenBank_and_BOLD/genbank_rbcl_dataset_clean.csv

# Step 2: BOLD Data Retrieval & GenBank + BOLD Merge
cd ../GenBank_and_BOLD
python bold_downloader.py
python bold_cleaner.py
python merge_datasets.py
cp merged_rbcl_clean.csv ../genbank_bold_french/merged_rbcl_clean.csv

# Step 3: French Database Curation & Final Master Merge
cd ../genbank_bold_french
python french_cleaner.py
python species_cleaner.py
python non_standard_yeet.py
python merge_data.py
python data_splitter.py
python species_count.py
```

---

## 9. Final Outputs

The pipeline produces the following production datasets:

1. **`merged_with_french.csv`** — The complete master reference dataset containing all cleaned and deduplicated sequences from NCBI GenBank, BOLD Systems, and Diat.barcode.
2. **`merged_min5.csv`** — Benchmark dataset containing species with $\ge 5$ sequences:
   * Total sequences: **3,665**
   * Total species: **279**
   * Total genera: **75**
3. **`merged_min10.csv`** — Benchmark dataset containing species with $\ge 10$ sequences:
   * Total sequences: **2,482**
   * Total species: **97**
   * Total genera: **44**
4. **`merged_min20.csv`** — Benchmark dataset containing species with $\ge 20$ sequences:
   * Total sequences: **1,562**
   * Total species: **28**
   * Total genera: **18**
5. **`experiment_results.csv`** — Recorded evaluation metrics (Val/Test Accuracy, Precision, Recall, F1) across 12 experiments (3 datasets $\times$ 4 classical models: MultinomialNB, LinearSVC, RandomForest, XGBoost).

---

## 10. Cleanup Notes

During repository maintenance, redundant and non-essential files were removed to ensure clean execution and prevent confusion across iterative versions:

* **Obsolete Phase 1 Partitioners:** Removed `genbank_only/data_divider.py` and `genbank_only/train_split.py`, which created static train/test CSVs from the obsolete GenBank-only data.
* **Obsolete Phase 2 Partitioner & Stale Output:** Removed `GenBank_and_BOLD/species_filer.py` and its stale output `GenBank_and_BOLD/species_counts.csv` (1,318 species), which was superseded by the 3-database merge.
* **Diagnostic & Debug Scripts:** Removed `genbank_bold_french/french_species_list.py` (a one-off inspection script) and `genbank_bold_french/check.py` (a 10-line row-counting debug script).
* **Git Placeholders:** Removed empty 1-byte placeholder `genbank_only/filler.txt`.

All core downloaders, parsers, cleaning filters, primary raw data (`french.xlsx`), and production splitting tools remain intact and fully functional.
