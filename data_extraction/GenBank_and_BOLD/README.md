# GenBank_and_BOLD

## Purpose

The `GenBank_and_BOLD` folder manages the retrieval, cleaning, and integration of diatom (*Bacillariophyta*) barcode records from the **BOLD Systems Portal API**, and performs the **two-way merge** between cleaned NCBI GenBank sequences and BOLD Systems sequences into a unified, deduplicated dataset (`merged_rbcl_clean.csv`).

## Folder Contents

| File | Purpose | Input | Output |
|---|---|---|---|
| [`bold_downloader.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/bold_downloader.py) | Queries BOLD Systems Portal API (3-step pipeline) to stream metadata and *rbcL* sequence records | BOLD Portal API (`tax:Bacillariophyta`) | `bold_raw.tsv`, `bold_rbcl_metadata.csv`, `bold_rbcl.fasta` |
| [`bold_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/bold_cleaner.py) | Cleans BOLD metadata, validates nucleotide characters, removes uncertain taxonomy, and maps columns to GenBank schema | `bold_raw.tsv` | `bold_rbcl_clean.csv` |
| [`merge_datasets.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/merge_datasets.py) | Merges cleaned GenBank and BOLD datasets, generates duplicate reports, and deduplicates exact DNA sequences | `genbank_rbcl_dataset_clean.csv`, `bold_rbcl_clean.csv` | `merged_rbcl_clean.csv` |
| [`checking.ipynb`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/checking.ipynb) | Exploratory data analysis notebook evaluating class imbalance, sequence length distributions, and taxonomic label cleanliness | `merged_rbcl_min10.csv`, `merged_rbcl_min5.csv`, `merged_rbcl_min20.csv` | Distribution plots, imbalance statistics, and verification outputs |

## Workflow

The integration pipeline in this folder proceeds in three functional stages:

```mermaid
flowchart TD
    A[BOLD Portal API] -->|bold_downloader.py| B[bold_raw.tsv]
    B -->|bold_cleaner.py| C[bold_rbcl_clean.csv]
    D[genbank_rbcl_dataset_clean.csv] & C -->|merge_datasets.py| E[merged_rbcl_clean.csv]
    E -.->|checking.ipynb| F[Visual EDA & Validation]
```

1. **Download (`bold_downloader.py`):** Streams raw *Bacillariophyta* barcode data from the BOLD Portal API into `bold_raw.tsv`. Extracts *rbcL* records to `bold_rbcl_metadata.csv` and `bold_rbcl.fasta`.
2. **Clean & Harmonize (`bold_cleaner.py`):** Reads `bold_raw.tsv`, restricts records to marker `rbcL`, strips ambiguous taxonomies, filters sequence length and ambiguity, and aligns column naming with the GenBank schema, outputting `bold_rbcl_clean.csv`.
3. **Merge & Deduplicate (`merge_datasets.py`):** Merges the cleaned GenBank dataset (`genbank_rbcl_dataset_clean.csv` from `genbank_only`) with `bold_rbcl_clean.csv`, removes duplicate sequences, and exports `merged_rbcl_clean.csv`.
4. **Validation (`checking.ipynb`):** An exploratory notebook used to verify that no ambiguous labels remain and to inspect sequence distributions.

## Data Processing

- **BOLD Systems Portal API 3-Step Flow (`bold_downloader.py`):**
  1. `/api/query/preprocessor?query=tax:Bacillariophyta` — Resolves the taxon query to the formal BOLD query triplet.
  2. `/api/query?query=<formal_query>&extent=full` — Registers the query and obtains a unique `query_id` token.
  3. `/api/documents/<query_id>/download?format=tsv` — Streams the full BCDM TSV export with chunked download progress.
  - Sequences are extracted from the `nuc`/`nucleotides` column of the BCDM TSV or cross-referenced against FASTA exports.

- **Quality Control & Taxonomic Cleaning (`bold_cleaner.py`):**
  - **Marker Filter:** Strictly matches `marker_code.str.lower() == "rbcl"`.
  - **Taxonomic Curation:** Discards records with unresolved or non-species designations using regular expression patterns:
    ```python
    bad_patterns = [r"\bsp\.", r"\bcf\.", r"\baff\.", r"\bcomplex\b", r"uncultured", r"environmental", r"unknown"]
    ```
  - **Sequence Standardization:** Sequences are converted to uppercase and whitespace is removed.
  - **Length Filter:** Length $\ge 400$ bp (`MIN_LENGTH = 400`).
  - **IUPAC Base Validation:** Confirms valid nucleotide characters matching `VALID = set("ACGTNRYKMSWBDHV")`.
  - **Ambiguity Filter:** Ambiguous base ratio $N_{\text{fraction}} \le 0.05$.
  - **Schema Alignment:** Renames BOLD fields (`processid` $\rightarrow$ `Accession`, `species` $\rightarrow$ `Species`, `nuc` $\rightarrow$ `Sequence`, etc.) to match GenBank columns.

- **Multi-Source Deduplication (`merge_datasets.py`):**
  - Concatenates the GenBank and BOLD dataframes.
  - Reports duplicate accessions and duplicate sequences across both sources.
  - Deduplicates identical DNA sequences (`drop_duplicates(subset="Sequence", keep="first")`), ensuring the model does not train on identical duplicates from different databases.
  - Sorts output by `Species` and `Accession`.

## Dependencies

- **Python Libraries:** `requests`, `pandas`, `biopython` (`Bio.SeqIO`), `matplotlib` (for notebook).
- **External Services:** BOLD Systems Portal API (`https://portal.boldsystems.org`).
- **Dependencies on Other Folders:** Requires the cleaned GenBank dataset produced by `data_extraction/genbank_only/data_clean.py` (referenced as `genbank_rbcl_dataset_clean.csv`).

## Outputs

- `bold_raw.tsv`: Raw TSV export from BOLD Systems Portal API.
- `bold_rbcl_metadata.csv`: Raw metadata filtered for *rbcL* records.
- `bold_rbcl.fasta`: FASTA file of extracted BOLD *rbcL* sequences.
- `bold_rbcl_clean.csv`: Cleaned, standardized BOLD *rbcL* dataset.
- `merged_rbcl_clean.csv`: Master 2-way merged and deduplicated dataset combining GenBank and BOLD records.

## Reproducibility Notes

- **Working Directory:** Run scripts from `data_extraction/GenBank_and_BOLD/`.
- **Input File Name Requirement:** `merge_datasets.py` expects the cleaned GenBank file to be named `genbank_rbcl_dataset_clean.csv`. When copying the output from `genbank_only/data_clean.py`, ensure the file is named accordingly:
  ```bash
  # Step 1: Download and clean BOLD
  python bold_downloader.py
  python bold_cleaner.py

  # Step 2: Merge with cleaned GenBank data
  python merge_datasets.py
  ```
- **Offline Mode:** `bold_downloader.py` supports `--from-files` to skip network downloads and re-parse an existing `bold_raw.tsv` or `bold_raw.json`.

## Relationship to the Overall Pipeline

`GenBank_and_BOLD` is the **second stage** of the data-extraction workflow:
- It produces `merged_rbcl_clean.csv`, which is the primary input consumed by `data_extraction/genbank_bold_french/merge_data.py`.
- Without this folder, the 3-database final dataset cannot be synthesized.
