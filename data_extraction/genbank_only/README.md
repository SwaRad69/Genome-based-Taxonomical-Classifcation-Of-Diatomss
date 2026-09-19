# genbank_only

## Purpose

The `genbank_only` folder contains the ingestion, parsing, and quality-filtering pipeline for retrieving diatom (*Bacillariophyta*) chloroplast *rbcL* DNA sequences directly from the **NCBI GenBank Nucleotide Database**. It serves as the primary GenBank data collection module for the entire repository.

## Folder Contents

| File | Purpose | Input | Output |
|---|---|---|---|
| [`data_download.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_download.py) | Queries NCBI Entrez API and bulk-downloads raw GenBank flat files for diatom *rbcL* records | NCBI Entrez Nucleotide Database | `diatom_rbcl_all_records.gb` |
| [`data_extractor.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_extractor.py) | Parses GenBank flat files to extract complete taxonomic lineage and nucleotide sequences | `diatom_rbcl_all_records.gb` | `diatom_rbcl_dataset.csv` |
| [`data_clean.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_clean.py) | Quality-filters sequences by length, base validity, ambiguous base ratio, and duplicates | `diatom_rbcl_dataset.csv` | `diatom_rbcl_dataset_clean.csv` |

## Workflow

The scripts in this folder execute sequentially to transform remote NCBI database records into a clean, structured tabular dataset:

```mermaid
flowchart TD
    A[NCBI Entrez API] -->|data_download.py| B[diatom_rbcl_all_records.gb]
    B -->|data_extractor.py| C[diatom_rbcl_dataset.csv]
    C -->|data_clean.py| D[diatom_rbcl_dataset_clean.csv]
```

1. **`data_download.py`** searches NCBI Nucleotide with an Entrez query and downloads raw records into `diatom_rbcl_all_records.gb`.
2. **`data_extractor.py`** reads `diatom_rbcl_all_records.gb`, traverses feature annotations to extract *rbcL* gene sequences and taxonomic rankings, outputting `diatom_rbcl_dataset.csv`.
3. **`data_clean.py`** reads `diatom_rbcl_dataset.csv`, applies biological quality-control filters, deduplicates entries, and outputs `diatom_rbcl_dataset_clean.csv`.

## Data Processing

- **Search & Retrieval (`data_download.py`):**
  - Entrez search term:
    ```text
    "Bacillariophyta"[Organism] AND rbcL[All Fields] AND (protists[filter] AND biomol_genomic[PROP] AND ddbj_embl_genbank[filter] AND is_nuccore[filter] AND chloroplast[filter])
    ```
  - Downloads are batched in chunks of 200 records using `efetch` with a 0.34s delay between requests to comply with NCBI rate limits.
  - Implements custom SSL handlers via `truststore` and `certifi` to prevent TLS handshake failures behind corporate proxies.

- **Feature Parsing (`data_extractor.py`):**
  - Traverses `SeqIO` records.
  - Extracts organism annotations: Kingdom, Phylum, Class, Order, Family, Genus, Species.
  - Matches features where `feature.type == "gene"` and `feature.qualifiers["gene"] == "rbcl"`.
  - Extracts the exact nucleotide sequence for the annotated *rbcL* region.

- **Sequence & Quality Control (`data_clean.py`):**
  - **Deduplication:** Removes duplicate accession numbers and identical (Species, Sequence) pairs.
  - **Sequence Standardization:** Sequences are converted to uppercase and whitespace is stripped.
  - **Character Validation:** Filters out sequences containing non-IUPAC bases; only characters in `VALID = set("ATGCN")` are retained.
  - **Length Threshold:** Sequences shorter than 400 bp (`MIN_LENGTH = 400`) are removed.
  - **Ambiguity Filter:** Ambiguous base ratio $N_{\text{fraction}} = \frac{\text{count}(N)}{\text{length}}$ must satisfy $N_{\text{fraction}} \le 0.05$ (maximum 5% ambiguous bases).
  - **Exact Duplicate Removal:** Drops redundant identical sequences within the same species.
  - **Sorting:** Results are sorted by `Species` and `Length`.

## Dependencies

- **Python Libraries:** `biopython`, `pandas`, `tqdm`, `urllib`, `ssl`. Optional: `certifi`, `truststore`.
- **External Services:** NCBI Entrez E-Utilities API (requires internet connectivity).
- **Folder Dependencies:** None. This folder acts as a self-contained initial ingestion stage.

## Outputs

- `diatom_rbcl_all_records.gb`: Raw GenBank flat file containing all downloaded diatom chloroplast records.
- `diatom_rbcl_dataset.csv`: Tabular export containing raw parsed taxonomy and sequences (Columns: `Accession`, `Species`, `Genus`, `Kingdom`, `Phylum`, `Class`, `Order`, `Family`, `Length`, `Sequence`).
- `diatom_rbcl_dataset_clean.csv`: Cleaned, quality-filtered GenBank diatom *rbcL* reference dataset.

## Reproducibility Notes

- **NCBI Email Configuration:** In `data_download.py`, set `Entrez.email` to a valid email address before running. An NCBI API key can optionally be assigned to `Entrez.api_key` to increase the request rate limit from 3 to 10 requests/second.
- **Working Directory:** Scripts must be run with the current working directory set to `data_extraction/genbank_only` (or input/output file paths adjusted accordingly).
- **Execution Order:**
  ```bash
  python data_download.py
  python data_extractor.py
  python data_clean.py
  ```

## Relationship to the Overall Pipeline

`genbank_only` is the **first stage** of the multi-database data-extraction architecture:
- The output file `diatom_rbcl_dataset_clean.csv` provides the GenBank reference sequences consumed by `data_extraction/GenBank_and_BOLD/merge_datasets.py` (where it is referenced as `genbank_rbcl_dataset_clean.csv`).
- Without this folder, the downstream multi-source merged datasets (`GenBank + BOLD` and `GenBank + BOLD + French`) cannot be reconstructed from primary public repository sources.
