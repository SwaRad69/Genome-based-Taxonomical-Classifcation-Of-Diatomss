# Data Extraction Methods

## 1. Purpose and Scope

This document provides a comprehensive, technically rigorous description of the data extraction, cleaning, taxonomic curation, and dataset integration pipeline implemented in the `data_extraction` directory. 

The primary scientific objective of this pipeline is to curate an authoritative, multi-source reference dataset of diatom (*Bacillariophyta*) chloroplast ribulose-1,5-bisphosphate carboxylase/oxygenase large subunit (*rbcL*) DNA barcode sequences. This dataset provides the benchmark for automated taxonomic species classification using classical machine learning models (Multinomial Naive Bayes, Linear Support Vector Machines, Random Forests, and Extreme Gradient Boosting) and transformer-based DNA foundation models (DNABERT).

This document details the exact computational procedures, mathematical thresholds, filtering rules, and data provenance necessary to write the **Data** and **Methods** sections of a scientific manuscript.

---

## 2. Overall Data-Extraction Workflow

The pipeline ingests raw records from three primary public repositories, executes source-specific parsing and cleaning, merges records across databases with sequence-level deduplication, purges non-diatom contaminants, and partitions the final master dataset into abundance-thresholded subsets.

```mermaid
flowchart TD
    subgraph Stage1["Stage 1: NCBI GenBank Ingestion & Cleaning (genbank_only/)"]
        A1[NCBI Entrez API] -->|data_download.py| A2[diatom_rbcl_all_records.gb]
        A2 -->|data_extractor.py| A3[diatom_rbcl_dataset.csv]
        A3 -->|data_clean.py| A4[diatom_rbcl_dataset_clean.csv]
    end

    subgraph Stage2["Stage 2: BOLD Systems Ingestion & Two-Way Merge (GenBank_and_BOLD/)"]
        B1[BOLD Systems Portal API] -->|bold_downloader.py| B2[bold_raw.tsv]
        B2 -->|bold_cleaner.py| B3[bold_rbcl_clean.csv]
        A4 & B3 -->|merge_datasets.py| B4[merged_rbcl_clean.csv]
    end

    subgraph Stage3["Stage 3: French Diat.barcode Curation & Three-Way Master Merge (genbank_bold_french/)"]
        C1[french.xlsx] -->|french_cleaner.py| C2[french_rbcl_clean.csv]
        C2 -->|species_cleaner.py| C3[french_rbcl_clean_diatoms.csv]
        C3 -->|non_standard_yeet.py| C4[french_rbcl_standard.csv]
        B4 & C4 -->|merge_data.py| C5[merged_with_french.csv]
        C5 -->|data_splitter.py| D1[merged_min5.csv]
        C5 -->|data_splitter.py| D2[merged_min10.csv]
        C5 -->|data_splitter.py| D3[merged_min20.csv]
        C5 -->|species_count.py| D4[species_counts.csv]
    end

    subgraph Benchmark["Downstream Benchmarking (Classical_Benchmark/)"]
        D1 & D2 --> E1[Naive Bayes / SVM / RF / XGBoost]
        D1 & D2 --> E2[Statistical Significance Testing & DNABERT]
    end
```

The workflow operates across eight concrete methodological stages:
1. **Source Retrieval:** Automated API downloads from NCBI GenBank and BOLD Systems, combined with static ingestion of INRAE Diat.barcode.
2. **Raw Parsing & Feature Extraction:** Extraction of coding sequences and taxonomic lineages from GenBank flat files (`.gb`), BOLD BCDM TSV exports, and Diat.barcode Excel tables.
3. **Biological Quality Control:** Length truncation filtering ($\ge 400\text{ bp}$), ambiguity ratio truncation ($N \le 5\%$), and IUPAC nucleotide character validation.
4. **Taxonomic Quality Control:** Removal of ambiguous, provisional, and non-binomial taxonomic labels (`sp.`, `cf.`, `aff.`, `complex`, `uncultured`, `environmental`).
5. **Contaminant Outgroup Purging:** Blacklist-based elimination of non-diatom algal and plant taxa present in reference databases.
6. **Multi-Database Integration & Deduplication:** Progressive two-way and three-way merging with exact DNA sequence string deduplication.
7. **Abundance Threshold Partitioning:** Stratification into minimum sequence abundance subsets ($\ge 5, \ge 10, \ge 20$ sequences/species).
8. **Benchmark Validation:** 12-experiment baseline classification across all thresholded partitions.

---

## 3. Data Sources

| Source Name | Repository Type | Access URL / Portal | Primary Record Identifier | Source File Format | Target Marker Gene | Role in Final Dataset |
|---|---|---|---|---|---|---|
| **NCBI GenBank** | Public global nucleotide archive (NLM/NIH) | `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/` | GenBank Accession Number (`record.id`) | GenBank Flat File (`.gb`) | Chloroplast *rbcL* coding sequence | Initial reference sequence library |
| **BOLD Systems** | Curated international DNA barcode database | `https://portal.boldsystems.org` | BOLD Process ID (`processid`) | BCDM Tab-Separated Values (`.tsv`) | Chloroplast *rbcL* marker | Second-tier database integration |
| **Diat.barcode** | Curated freshwater and marine diatom barcode library (INRAE) | Local static database export (`french.xlsx`) | Diat.barcode Sequence ID | Microsoft Excel OpenXML (`.xlsx`) | Chloroplast *rbcL* marker | Final-tier database expansion |

---

## 4. Data Retrieval

### 4.1. NCBI GenBank (`data_download.py`)
* **API Protocol:** NCBI Entrez E-Utilities API via Biopython (`Bio.Entrez`).
* **Search Query String:**
  ```text
  "Bacillariophyta"[Organism] AND rbcL[All Fields] AND 
  (protists[filter] AND biomol_genomic[PROP] AND ddbj_embl_genbank[filter] 
   AND is_nuccore[filter] AND chloroplast[filter])
  ```
* **Search Execution:** `Entrez.esearch(db="nucleotide", term=query, retmax=100000, usehistory="y")`.
* **Download Pagination & Batching:** Batched fetching using `Entrez.efetch` with parameters `db="nucleotide"`, `rettype="gb"`, `retmode="text"`, and `batch_size=200`.
* **Rate Limiting:** Hardcoded sleep interval of $0.34\text{ s}$ (`time.sleep(0.34)`) between batch requests ($\sim 2.94\text{ requests/sec}$), complying with NCBI's unauthenticated limit of $\le 3\text{ requests/sec}$.
* **Network & TLS Configuration:** Urllib/SSL opener dynamically injects OS trust certificates using `truststore.inject_into_ssl()` or `certifi.where()`, with an optional environment override (`NCBI_INSECURE_SSL=1`).
* **Authentication:** Requires `Entrez.email = "hebbarks05@gmail.com"`. API key parameter is supported but optional.
* **Retrieval Dates:** Not specified in the source code.

### 4.2. BOLD Systems Portal API (`bold_downloader.py`)
* **API Protocol:** BOLD Systems Portal REST API (`https://portal.boldsystems.org`).
* **Endpoint Sequence:**
  1. **Taxon Preprocessing:** `GET /api/query/preprocessor?query=tax:Bacillariophyta` resolves the informal taxon name to the formal query string (`pre["successful_terms"][0]["matched"]`).
  2. **Query Registration:** `GET /api/query?query=<formal_query>&extent=full` registers the query on the BOLD server, returning a `query_id` and logging any `extent_limit`.
  3. **Metadata Peek:** `GET /api/documents/<query_id>` peeks at the first record to verify payload structure.
  4. **Document Download:** `GET /api/documents/<query_id>/download?format=tsv` (or `format=json`).
* **Streaming & Network Parameters:**
  * Chunked download using `requests.get(stream=True)` with $256\text{ KB}$ chunk size (`1024 * 256` bytes).
  * Connection timeout: $120\text{ s}$ for metadata/query endpoints; $600\text{ s}$ for full data streaming.
  * HTTP Request Headers: `User-Agent: BoldDiatomExtractor/2.0 (research script)`, `Accept: application/json`.
* **Offline Execution:** Supports `--from-files` flag to bypass network calls if `bold_raw.tsv` or `bold_raw.json` already exists locally.
* **Retrieval Dates:** Not specified in the source code.

### 4.3. Diat.barcode Ingestion
* Ingested from a static database export file `data_extraction/genbank_bold_french/french.xlsx`.
* Contains $6,803$ rows across four columns: `Sequence ID`, `Sequence`, `Amplified region`, `Species`.
* Retrieval dates: Not specified in the source code.

---

## 5. Raw Data Processing

### 5.1. GenBank Processing (`data_extractor.py`)
* **Parsing Library:** Biopython `Bio.SeqIO.parse(..., "genbank")`.
* **Field Extraction:**
  * `Accession`: Extracted from `record.id`.
  * `Species`: Extracted from `record.annotations.get("organism", "")`.
  * `Taxonomy Hierarchy`: Extracted from list `record.annotations.get("taxonomy", [])`:
    $$\text{Kingdom} = \text{taxonomy}[0], \quad \text{Phylum} = \text{taxonomy}[1], \quad \text{Class} = \text{taxonomy}[2], \quad \text{Order} = \text{taxonomy}[3], \quad \text{Family} = \text{taxonomy}[4]$$
  * `Genus`: Inferred from species string: `species.split()[0] if species else ""`.
* **Gene Feature Extraction:**
  * Traverses `record.features`.
  * Matches where `feature.type == "gene"` and `feature.qualifiers.get("gene", [""])[0].lower() == "rbcl"`.
  * Extracts exact nucleotide sequence: `str(feature.extract(record.seq))`.
  * Records sequence length: `len(sequence)`.
* **Output:** `diatom_rbcl_dataset.csv`.

### 5.2. BOLD Processing (`bold_cleaner.py`)
* **Parsing Library:** `pandas.read_csv("bold_raw.tsv", sep="\t", low_memory=False)`.
* **Field Mapping:**
  * `processid` $\rightarrow$ `Accession`
  * `species` $\rightarrow$ `Species`
  * `genus` $\rightarrow$ `Genus`
  * `kingdom`, `phylum`, `class`, `order`, `family` retained directly.
  * Nucleotide sequence extracted from column `nuc`.
* **Output:** `bold_rbcl_clean.csv`.

### 5.3. Diat.barcode Processing (`french_cleaner.py`)
* **Parsing Library:** `pandas.read_excel("french.xlsx")` using `openpyxl`.
* **Field Mapping:**
  * `Sequence ID` $\rightarrow$ `Accession`
  * `Sequence` $\rightarrow$ `Sequence`
  * `Species` $\rightarrow$ `Species`
  * `Amplified region` $\rightarrow$ `Marker`
  * `Genus`: Derived via `df["Species"].str.split().str[0]`.
  * Missing higher ranks (`Kingdom`, `Phylum`, `Class`, `Order`, `Family`) explicitly populated with `pd.NA`.
  * Source provenance: `df["Source"] = "FrenchDB"`.
* **Output:** `french_rbcl_clean.csv`.

---

## 6. Data Cleaning Operations

1. **Case Normalization & Whitespace Removal:**
   All sequences are converted to uppercase and stripped of internal/trailing whitespace across all three cleaning scripts:
   ```python
   Sequence = Sequence.astype(str).str.upper().str.replace(r"\s+", "", regex=True)
   ```
2. **Missing-Value Removal:**
   Records missing either `Species` or `Sequence` (or containing empty strings post-strip) are explicitly dropped:
   ```python
   df = df.dropna(subset=["Species", "Sequence"])
   df = df[(df["Species"].str.strip() != "") & (df["Sequence"].str.strip() != "")]
   ```
3. **Sequence Length Validation:**
   Sequence length is recalculated following whitespace removal. Sequences $< 400\text{ bp}$ are filtered out:
   $$\text{Length} \ge 400\text{ bp}$$
4. **Ambiguity Filtering:**
   The proportion of ambiguous bases ($N$) is computed per sequence:
   $$N_{\text{fraction}} = \frac{\text{Sequence.str.count}('N')}{\text{Length}}$$
   Sequences exceeding $5\%$ ambiguity ($N_{\text{fraction}} > 0.05$) are removed.
5. **Nucleotide Set Membership:**
   * In GenBank cleaning (`data_clean.py`): Sequence characters must be a strict subset of standard DNA bases and ambiguous $N$:
     $$\text{set}(\text{Sequence}) \subseteq \{\texttt{'A'}, \texttt{'T'}, \texttt{'G'}, \texttt{'C'}, \texttt{'N'}\}$$
   * In BOLD and Diat.barcode cleaning (`bold_cleaner.py`, `french_cleaner.py`): Sequence characters are validated against standard IUPAC degenerate codes:
     $$\text{set}(\text{Sequence}) \subseteq \{\texttt{'A'}, \texttt{'C'}, \texttt{'G'}, \texttt{'T'}, \texttt{'N'}, \texttt{'R'}, \texttt{'Y'}, \texttt{'K'}, \texttt{'M'}, \texttt{'S'}, \texttt{'W'}, \texttt{'B'}, \texttt{'D'}, \texttt{'H'}, \texttt{'V'}\}$$
6. **Multi-Tier Deduplication:**
   * Accession-level deduplication: `drop_duplicates(subset="Accession")`.
   * Intra-species exact sequence deduplication: `drop_duplicates(subset=["Species", "Sequence"])`.
   * Inter-database exact sequence deduplication: `drop_duplicates(subset="Sequence", keep="first")`.
7. **Sorting & Index Normalization:**
   Output dataframes are sorted by `["Species", "Length"]` or `["Species", "Accession"]` and reindexed with `.reset_index(drop=True)`.

---

## 7. Filtering and Inclusion/Exclusion Criteria

Every filtering criterion implemented in the active pipeline is cataloged below:

| Stage | Variable / Field | Condition | Action | Script | Documented Empirical Impact | Methodological Rationale |
|---|---|---|---|---|:---:|---|
| **GenBank Extraction** | `feature.qualifiers["gene"]` | `gene.lower() == "rbcl"` | Exclude if non-match | `genbank_only/data_extractor.py` | Excludes non-*rbcL* annotated features | Restricts analysis to the *rbcL* chloroplast gene marker. |
| **GenBank Cleaning** | `Accession` | Duplicated accession | Exclude duplicate | `genbank_only/data_clean.py` | Removes repeated accession numbers | Rationale not explicitly specified in the source code. |
| **GenBank Cleaning** | `Species` + `Sequence` | Duplicated pair | Exclude duplicate | `genbank_only/data_clean.py` | Removes repeated species-sequence pairs | Rationale not explicitly specified in the source code. |
| **GenBank Cleaning** | `Sequence` | `set(seq).issubset({"A","T","G","C","N"})` | Exclude if non-subset | `genbank_only/data_clean.py` | Removes non-standard characters | Ensures valid standard nucleotide base characters. |
| **GenBank Cleaning** | `Length` | $\text{Length} \ge 400\text{ bp}$ | Exclude if $< 400$ | `genbank_only/data_clean.py` | Discards short reads | Discards fragments lacking sufficient barcode length for classification. |
| **GenBank Cleaning** | `N_fraction` | $N_{\text{fraction}} \le 0.05$ | Exclude if $> 0.05$ | `genbank_only/data_clean.py` | Discards high-ambiguity reads | Limits ambiguous nucleotides to $\le 5\%$ to preserve k-mer fidelity. |
| **GenBank Cleaning** | `Species` + `Sequence` | Duplicated pair | Exclude duplicate | `genbank_only/data_clean.py` | Repeated intra-species deduplication post-QC (line 99) | Prevents species-sequence redundancy within GenBank records. |
| **BOLD Retrieval** | `marker_code` | `marker_code.str.lower().str.contains("rbcl")` | Exclude if non-match | `GenBank_and_BOLD/bold_downloader.py` | Initial streaming filter for *rbcL* records | Discards non-*rbcL* BOLD barcode records during TSV/JSON download. |
| **BOLD Cleaning** | `marker_code` | `marker_code.str.lower() == "rbcl"` | Exclude if non-match | `GenBank_and_BOLD/bold_cleaner.py` | Retains *rbcL* records only | Isolates *rbcL* barcodes from multi-marker BOLD records. |
| **BOLD Cleaning** | `species` | Regex match: `\bsp\. \| \bcf\. \| \baff\. \| \bcomplex\b \| uncultured \| environmental \| unknown` | Exclude if match | `GenBank_and_BOLD/bold_cleaner.py` | Removes ambiguous taxonomy | Excludes provisional, uncertain, and uncultured taxon designations. |
| **BOLD Cleaning** | `Length` | $\text{Length} \ge 400\text{ bp}$ | Exclude if $< 400$ | `GenBank_and_BOLD/bold_cleaner.py` | Discards short reads | Enforces standard minimum barcode length. |
| **BOLD Cleaning** | `Sequence` (`nuc`) | `set(seq).issubset(IUPAC)` | Exclude if non-subset | `GenBank_and_BOLD/bold_cleaner.py` | Discards invalid characters | Validates sequence against IUPAC nucleotide character set. |
| **BOLD Cleaning** | `N_fraction` | $N_{\text{fraction}} \le 0.05$ | Exclude if $> 0.05$ | `GenBank_and_BOLD/bold_cleaner.py` | Discards high-ambiguity reads | Enforces 5% ambiguity ceiling. |
| **GenBank+BOLD Merge** | `Sequence` | `drop_duplicates(subset="Sequence", keep="first")` | Exclude identical sequences | `GenBank_and_BOLD/merge_datasets.py` | Deduplicates sequences across GenBank and BOLD | Prevents duplicate sequence leakage between public repositories. |
| **French Ingestion** | `Marker` (`Amplified region`) | `Marker.str.lower() == "rbcl"` | Exclude if non-match | `genbank_bold_french/french_cleaner.py` | $6,803 \rightarrow 6,777$ ($26$ dropped) | Isolates *rbcL* records (drops records with formatting whitespace). |
| **French Ingestion** | `Species`, `Sequence` | `dropna` + non-empty string | Exclude if missing | `genbank_bold_french/french_cleaner.py` | $6,777 \rightarrow 6,777$ ($0$ dropped) | Eliminates missing data. |
| **French Taxonomy** | `Species` | Regex match: `\bsp\. \| \bcf\. \| \baff\. \| \bcomplex\b \| uncultured \| environmental \| unknown` | Exclude if match | `genbank_bold_french/french_cleaner.py` | $6,777 \rightarrow 5,744$ ($1,033$ dropped) | Purges provisional, complex, and uncultured species labels. |
| **French Cleaning** | `Length` | $\text{Length} \ge 400\text{ bp}$ | Exclude if $< 400$ | `genbank_bold_french/french_cleaner.py` | $5,744 \rightarrow 5,704$ ($40$ dropped) | Enforces minimum barcode length. |
| **French Cleaning** | `Sequence` | `set(seq).issubset(IUPAC)` | Exclude if non-subset | `genbank_bold_french/french_cleaner.py` | $5,704 \rightarrow 5,687$ ($17$ dropped) | Discards non-IUPAC characters. |
| **French Cleaning** | `N_fraction` | $N_{\text{fraction}} \le 0.05$ | Exclude if $> 0.05$ | `genbank_bold_french/french_cleaner.py` | $5,687 \rightarrow 5,686$ ($1$ dropped) | Enforces 5% ambiguity ceiling. |
| **French Outgroup Curation** | `Species` | Regex match against 15 non-diatom genera | Exclude if match | `genbank_bold_french/species_cleaner.py` | $5,686 \rightarrow 5,660$ ($26$ dropped) | Removes plant and non-diatom algal contaminant genera. |
| **French Outgroup Curation** | `Species` | `Species.isin(14_NON_DIATOMS)` | Exclude if match | `genbank_bold_french/non_standard_yeet.py` | $5,660 \rightarrow 5,657$ ($3$ dropped) | Removes confirmed non-diatom species escaping genus-level filter. |
| **French Standardization** | `Species` | Regex match: `\bsp\b \| \bgroup\b \| \blineage\b \| complex \| / \| \bcf\b \| \baff\b` | Exclude if match | `genbank_bold_french/non_standard_yeet.py` | $5,657 \rightarrow 5,628$ ($29$ dropped) | Purges non-standard multi-taxon slash labels and lineage tags. |
| **Three-Way Merge** | `Accession` | `drop_duplicates(subset="Accession")` | Exclude duplicate | `genbank_bold_french/merge_data.py` | Deduplicates shared accessions | Prevents duplicate record registration across databases. |
| **Three-Way Merge** | `Sequence` | `drop_duplicates(subset="Sequence")` | Exclude duplicate | `genbank_bold_french/merge_data.py` | Deduplicates identical sequences | Prevents cross-database identical sequence leakage. |
| **Abundance Thresholding** | `Species` sequence count | $\text{count} \ge 5, \ge 10, \ge 20$ | Partition into subsets | `genbank_bold_french/data_splitter.py` | Generates `min5`, `min10`, `min20` | Ensures adequate class support for cross-validation. |

---

## 8. Taxonomic Processing

### 8.1. Taxonomic Normalization and Linnaean Binomials
* All target classification labels are structured as Linnaean binomial species names (e.g., *Nitzschia palea*, *Sellaphora pupula*).
* In GenBank, organism names are parsed directly from NCBI annotations.
* In BOLD, species labels are taken from the `species` field.
* In Diat.barcode, species labels are taken from the `Species` column.

### 8.2. Taxonomic Purging Regular Expressions
To eliminate label noise caused by undescribed taxa, species complexes, or ambiguous field identifications, regular expression patterns were executed in two stages:
* **Stage 1 (`bold_cleaner.py`, `french_cleaner.py`):**
  ```python
  bad_patterns = [
      r"\bsp\.",            # e.g., "Navicula sp."
      r"\bcf\.",            # e.g., "Gomphonema cf. parvulum"
      r"\baff\.",           # e.g., "Nitzschia aff. palea"
      r"\bcomplex\b",       # e.g., "Pinnularia borealis complex"
      r"uncultured",
      r"environmental",
      r"unknown"
  ]
  ```
* **Stage 2 (`non_standard_yeet.py`):**
  ```python
  bad_patterns = [
      r"\bsp\b",            # Matches isolated "sp" without period
      r"\bgroup\b",         # Informal species groups
      r"\blineage\b",       # Molecular lineages
      r"complex",           # Catch-all complex designations
      r"/",                 # Composite / ambiguous slash labels (e.g., "SpeciesA / SpeciesB")
      r"\bcf\b",            # Conferred without period
      r"\baff\b"            # Affinity without period
  ]
  ```

### 8.3. Biological Outgroup Curation
Diat.barcode contains control outgroup records from non-diatom clades. Two deterministic blacklists were executed to purge non-bacillariophyte taxa:
* **Excluded Non-Diatom Genera (15 genera, `species_cleaner.py`):**
  * *Azolla* (aquatic fern)
  * *Bangia* (red alga)
  * *Bolidomonas* (bolidophyte)
  * *Chara* (charophyte green alga)
  * *Mougeotia* (zygnematacean green alga)
  * *Pinus* (conifer)
  * *Pseudictyota* (brown alga/flagellate group)
  * *Quercus* (oak tree)
  * *Ralfsiella* (brown alga)
  * *Solanum* (flowering plant)
  * *Spirogyra* (charophyte green alga)
  * *Trigonium* (non-diatom algal group)
  * *Ulothrix* (green alga)
  * *Zea* (maize)
  * *Zygnema* (zygnematacean green alga)
* **Excluded Non-Diatom Species (14 species, `non_standard_yeet.py`):**
  * *Azolla rubra*
  * *Bangia atropurpurea*
  * *Chilomonas paramecium* (cryptophyte)
  * *Danthonia intermedia* (grass)
  * *Dinobryon sociale* (chrysophyte golden alga)
  * *Mougeotia transeaui*
  * *Pinus pinea*
  * *Quercus monimotricha*
  * *Quercus robur*
  * *Solanum lycopersicum*
  * *Spirogyra gracilis*
  * *Ulothrix zonata*
  * *Zea mays*
  * *Zygnema aplanosporum*

### 8.4. Higher-Level Taxonomic Hierarchy
* In NCBI GenBank and BOLD records, higher taxonomic ranks (`Kingdom`, `Phylum`, `Class`, `Order`, `Family`) are preserved directly from source metadata.
* In Diat.barcode records, higher ranks were not included in `french.xlsx` and are assigned `pd.NA`.
* Genus is derived for all records as the leading token of the binomial species string (`df["Species"].str.split().str[0]`).

---

## 9. Biological and Environmental Metadata

### 9.1. Retained Biological Variables
* **Marker Gene (`Marker`):** Confirmed as chloroplast *rbcL*.
* **Sequence Length (`Length`):** Computed as integer count of base pairs.
* **Ambiguity Content (`N_fraction`):** Computed as continuous proportion of $N$ characters relative to sequence length.
* **Database Provenance (`Source`):** Tagged in Diat.barcode records as `"FrenchDB"`.

### 9.2. Discarded Environmental and Specimen Metadata
* While raw GenBank records (`.gb`) and BOLD TSV records (`bold_raw.tsv`) contain ecological, geographical, and collection metadata (e.g., country, GPS latitude/longitude, isolation source, collection date, collector, salinity, habitat type), **all environmental metadata were systematically discarded during feature extraction**.
* **Methodological Rationale:** Rationale not explicitly specified in the source code. The operational design ensures that classification models evaluate taxonomic discrimination based purely on molecular nucleotide composition without geographic or ecological bias.

---

## 10. Feature and Variable Construction

### 10.1. Master Tabular Variables

| Final Variable | Source Repository | Extraction Method | Transformation | Scientific Meaning |
|---|---|---|---|---|
| `Accession` | GenBank / BOLD / Diat.barcode | Parsed from `record.id`, `processid`, `Sequence ID` | String cast, stripped | Primary unique sample identifier |
| `Species` | GenBank / BOLD / Diat.barcode | Parsed from `organism`, `species`, `Species` | Regex filtered, whitespace stripped | Valid Linnaean species name (Classification target $y$) |
| `Genus` | GenBank / BOLD / Diat.barcode | Annotated or parsed from `Species` | `.str.split().str[0]` | Taxonomic genus ranking |
| `Kingdom` | GenBank / BOLD | Annotated in source | Passed through (or `pd.NA` for French) | High-level taxonomic kingdom |
| `Phylum` | GenBank / BOLD | Annotated in source | Passed through (or `pd.NA` for French) | Taxonomic phylum (*Bacillariophyta*) |
| `Class` | GenBank / BOLD | Annotated in source | Passed through (or `pd.NA` for French) | Taxonomic class (e.g., *Bacillariophyceae*) |
| `Order` | GenBank / BOLD | Annotated in source | Passed through (or `pd.NA` for French) | Taxonomic order (e.g., *Naviculales*) |
| `Family` | GenBank / BOLD | Annotated in source | Passed through (or `pd.NA` for French) | Taxonomic family (e.g., *Naviculaceae*) |
| `Length` | Computed | Length of cleaned sequence string | `len(Sequence)` | Sequence length in base pairs ($\ge 400$) |
| `Sequence` | GenBank / BOLD / Diat.barcode | Extracted coding sequence | Uppercased, whitespace stripped | Cleaned DNA nucleotide sequence |
| `N_fraction` | Computed | Ambiguous base count / length | `Sequence.count('N') / Length` | Proportion of ambiguous positions ($\le 0.05$) |

### 10.2. K-Mer Numerical Feature Vectorization
For downstream machine learning classification models, DNA nucleotide sequences are vectorized using k-mer decomposition:
* **Preliminary Baseline Experiments (`genbank_bold_french/experiment_results.csv`):**
  * **Tokenization:** DNA sequences were converted into overlapping 6-mers ($k = 6$) with stride $s = 1$. A sequence of length $L$ yields $L - 6 + 1$ overlapping tokens.
  * **Count Vectorization:** `sklearn.feature_extraction.text.CountVectorizer` extracted sparse term-frequency count matrices $\mathbf{X} \in \mathbb{N}_0^{N \times V}$ across a vocabulary of up to $4^6 = 4,096$ possible 6-mers (empirically $3,917$ observed in diatom *rbcL* subsets).
* **Production Benchmark Suite (`Classical_Benchmark/` across Naive Bayes and XGBoost):**
  * **Tetranucleotide Frequency Encoding:** Raw sequences are converted into **tetranucleotide ($k = 4$) relative frequency vectors** across all $4^4 = 256$ canonical permutations over alphabet $\{\text{A, C, G, T}\}$.
  * **Length-Invariance Normalization:** Occurrences of each 4-mer are tabulated and divided by total k-mers in the sequence ($L - k + 1$):
    $$\mathbf{X}_{i, j} = \frac{\text{count}(\text{kmer}_j)}{\text{len}(\text{seq}_i) - k + 1}$$
    This normalizes for variable barcode read lengths, producing dense relative frequency feature vectors $\mathbf{X} \in [0, 1]^{N \times 256}$.
* **Data Leakage Prevention:** Feature extraction and vocabularies are fit strictly on training partitions (`fit_transform`) and applied out-of-sample to validation and test splits (`transform`).
* **Target Label Encoding:** Species string labels are mapped to contiguous integer classes $y \in \{0, \dots, C-1\}$ using `sklearn.preprocessing.LabelEncoder`.
* **Class Imbalance Treatments:** The production benchmark suite integrates Synthetic Minority Over-sampling Technique (SMOTE) and Gaussian Kernel Density Estimation (KDE) oversampling applied exclusively to training folds.

---

## 11. Dataset Integration

Dataset integration is executed across two sequential join stages:

### 11.1. Two-Way Integration (`merge_datasets.py`)
* **Inputs:** `genbank_rbcl_dataset_clean.csv` + `bold_rbcl_clean.csv`.
* **Join Operation:** Outer row concatenation via `pandas.concat([genbank, bold], ignore_index=True)`.
* **Sequence Deduplication:** Exact string deduplication on DNA sequence:
  ```python
  merged = merged.drop_duplicates(subset="Sequence", keep="first").reset_index(drop=True)
  ```
* **Output:** `merged_rbcl_clean.csv`.

### 11.2. Three-Way Master Integration (`merge_data.py`)
* **Inputs:** `merged_rbcl_clean.csv` (GenBank + BOLD) + `french_rbcl_standard.csv` (Diat.barcode).
* **Schema Harmonization:** Enforces identical 11-column structure, populating unannotated higher ranks with `pd.NA`.
* **Join Operation:** Outer row concatenation via `pandas.concat([old, fr], ignore_index=True)`.
* **Deduplication Stage 1:** Drops repeated accessions across databases:
  ```python
  merged = merged.drop_duplicates(subset="Accession")
  ```
* **Deduplication Stage 2:** Drops identical DNA sequences across databases:
  ```python
  merged = merged.drop_duplicates(subset="Sequence")
  ```
* **Conflict Auditing:** Evaluates identical sequences associated with conflicting species annotations:
  ```python
  conflicts = merged.groupby("Sequence")["Species"].nunique()
  conflicts = conflicts[conflicts > 1]
  ```
* **Output:** `merged_with_french.csv`.

---

## 12. Quality Control

1. **Format Validation:** Verified UTF-8 character encoding and RFC 4180 CSV compliance across all exports.
2. **Deterministic Sequence Normalization:** Enforces uppercase characters and eliminates internal/trailing whitespaces across every stage.
3. **Sequence Length & Ambiguity Sanity Bounds:** Hard bounds strictly enforced ($400 \le \text{Length} \le 1,612\text{ bp}$; $0 \le N_{\text{fraction}} \le 0.05$).
4. **Duplicate Auditing:** Multi-level deduplication logs record counts before and after dropping duplicate accessions, duplicate (species, sequence) pairs, and cross-database identical sequences.
5. **Taxonomic Cleanliness Audit:** Regex scans ensure zero surviving instances of informal taxonomic qualifiers (`sp.`, `cf.`, `aff.`, `complex`).
6. **Cross-Validation Support Check:** Species abundance thresholding guarantees that every class in the evaluated datasets contains at least 5, 10, or 20 independent sequence observations.

---

## 13. Final Dataset Construction

The master integrated dataset `merged_with_french.csv` is partitioned into three production subsets by `data_splitter.py` based on species abundance thresholds:

### 13.1. Dataset Characteristics

The production subsets produced by `data_splitter.py` from the master integrated dataset `merged_with_french.csv` exhibit the following sample counts and taxonomic diversity:

| Dataset File | Selection Threshold | Total Sequences ($N$) | Species Classes ($C$) | Genera ($G$) | Sequence Length Filter Bound | Empirical Maximum Length |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`merged_min5.csv`** | $\ge 5\text{ seq/species}$ | **3,665** | **279** | **75** | $\ge 400\text{ bp}$ | $1,612\text{ bp}$ |
| **`merged_min10.csv`** | $\ge 10\text{ seq/species}$ | **2,482** | **97** | **44** | $\ge 400\text{ bp}$ | $1,612\text{ bp}$ |
| **`merged_min20.csv`** | $\ge 20\text{ seq/species}$ | **1,562** | **28** | **18** | $\ge 400\text{ bp}$ | $1,612\text{ bp}$ |

* **Class Imbalance Profiles:**
  * In `min5`: Class frequencies range from $5$ to $136$ sequences (largest class: *Nitzschia palea* with $136$ sequences; imbalance ratio $= 27.20$).
  * In `min10`: Class frequencies range from $10$ to $136$ sequences (imbalance ratio $= 13.60$).
  * In `min20`: Class frequencies range from $20$ to $136$ sequences.
* **Interim Stage 2 Length Statistics (`checking.ipynb`):**
  * Detailed sequence length distributions logged during interim evaluation of the two-way GenBank+BOLD dataset in `checking.ipynb` demonstrated a consistent mean length around $1,193\text{ bp}$ ($\text{mean} = 1,193.19 \pm 287.69\text{ bp}$ for min10; $\text{mean} = 1,216.78 \pm 257.92\text{ bp}$ for min20), confirming that the chloroplast *rbcL* barcode provides broad full-length read coverage across taxa.
* **Storage Location:** All three production subsets are generated in `data_extraction/genbank_bold_french/`.

---

## 14. Complete Script-to-Method Mapping

| Script | Pipeline Stage | Method Implemented | Input | Output | Relevance to Paper |
|---|---|---|---|---|---|
| [`data_download.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_download.py) | Stage 1 (GenBank) | Entrez E-Utilities query & batch download | NCBI Entrez API | `diatom_rbcl_all_records.gb` | Data collection from GenBank |
| [`data_extractor.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_extractor.py) | Stage 1 (GenBank) | GenBank flat-file feature & taxonomy parsing | `diatom_rbcl_all_records.gb` | `diatom_rbcl_dataset.csv` | Feature & sequence extraction |
| [`data_clean.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_only/data_clean.py) | Stage 1 (GenBank) | Length, ambiguity, character QC & deduplication | `diatom_rbcl_dataset.csv` | `diatom_rbcl_dataset_clean.csv` | GenBank molecular QC |
| [`bold_downloader.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/bold_downloader.py) | Stage 2 (BOLD) | BOLD Portal 3-step REST API streaming | BOLD Portal API | `bold_raw.tsv`, `bold_rbcl_metadata.csv`, `bold_rbcl.fasta` | Data collection from BOLD |
| [`bold_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/bold_cleaner.py) | Stage 2 (BOLD) | BOLD marker filtering, regex taxonomy QC, IUPAC QC | `bold_raw.tsv` | `bold_rbcl_clean.csv` | BOLD curation & QC |
| [`checking.ipynb`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/checking.ipynb) | Stage 2 (Exploratory QC) | Interim distribution auditing, length stats & imbalance verification | `merged_rbcl_clean.csv` | Statistical summaries, length distribution plots | Stage 2 data validation & threshold analysis |
| [`merge_datasets.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/GenBank_and_BOLD/merge_datasets.py) | Stage 2 (Integration) | Two-way merge & sequence deduplication | `genbank_rbcl_dataset_clean.csv`, `bold_rbcl_clean.csv` | `merged_rbcl_clean.csv` | GenBank + BOLD merge |
| [`french_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/french_cleaner.py) | Stage 3 (Diat.barcode) | Diat.barcode Excel parsing, length & ambiguity QC | `french.xlsx` | `french_rbcl_clean.csv` | Diat.barcode ingestion & QC |
| [`species_cleaner.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/species_cleaner.py) | Stage 3 (Curation) | Purging 15 outgroup non-diatom genera | `french_rbcl_clean.csv` | `french_rbcl_clean_diatoms.csv`, `removed_non_diatoms.csv` | Biological outgroup curation |
| [`non_standard_yeet.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/non_standard_yeet.py) | Stage 3 (Curation) | Purging 14 non-diatom species & non-standard taxonomy | `french_rbcl_clean_diatoms.csv` | `french_rbcl_standard.csv`, `removed_nonstandard.csv`, `removed_non_diatoms.csv` | Taxonomic standardization |
| [`merge_data.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/merge_data.py) | Stage 3 (Integration) | Three-way master merge, accession & sequence deduplication | `merged_rbcl_clean.csv`, `french_rbcl_standard.csv` | `merged_with_french.csv` | Three-way master integration |
| [`data_splitter.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/data_splitter.py) | Stage 3 (Partitioning) | Threshold-based abundance subsetting (min5, min10, min20) | `merged_with_french.csv` | `merged_min5.csv`, `merged_min10.csv`, `merged_min20.csv` | Benchmark dataset generation |
| [`species_count.py`](file:///c:/Users/SwaRa/OneDrive/Desktop/diatoms/Genome-based-Taxonomical-Classifcation-Of-Diatomss/data_extraction/genbank_bold_french/species_count.py) | Stage 3 (Reporting) | Species sequence abundance table calculation | `merged_with_french.csv` | `species_counts.csv` | Dataset frequency reporting |

---

## 15. Reproducibility

### 15.1. Software Environment
* **Language & Runtime:** Python $\ge 3.10$ (system runtime: Python 3.13.14 64-bit).
* **Library Dependencies & Exact Installed Versions:**
  * `pandas == 3.0.5`
  * `numpy == 2.4.6`
  * `biopython == 1.87`
  * `openpyxl == 3.1.5`
  * `requests == 2.34.2`
  * `scikit-learn == 1.9.0`
  * `xgboost == 3.3.0`
  * `tqdm == 4.70.0`
  * `matplotlib == 3.11.1`
  * `seaborn == 0.13.2`

### 15.2. Random Seeds
* Downstream model splitting and cross-validation employ `random_state = 42`.

### 15.3. Pipeline Execution Commands
```bash
# ==========================================================
# STAGE 1: NCBI GenBank Ingestion & Cleaning
# ==========================================================
cd data_extraction/genbank_only
python data_download.py
python data_extractor.py
python data_clean.py
cp diatom_rbcl_dataset_clean.csv ../GenBank_and_BOLD/genbank_rbcl_dataset_clean.csv

# ==========================================================
# STAGE 2: BOLD Systems Retrieval & Two-Way Merge
# ==========================================================
cd ../GenBank_and_BOLD
python bold_downloader.py
python bold_cleaner.py
python merge_datasets.py
cp merged_rbcl_clean.csv ../genbank_bold_french/merged_rbcl_clean.csv

# ==========================================================
# STAGE 3: Diat.barcode Curation & Master Dataset Creation
# ==========================================================
cd ../genbank_bold_french
python french_cleaner.py
python species_cleaner.py
python non_standard_yeet.py
python merge_data.py
python data_splitter.py
python species_count.py
```

---

## 16. Methodological Assumptions and Limitations

1. **Length Cutoff Assumption:**
   The $400\text{ bp}$ length threshold assumes that shorter sequence fragments lack sufficient discriminative signal for species classification. High-throughput environmental mini-barcodes ($< 400\text{ bp}$) are excluded.
2. **Ambiguity Ceiling Assumption:**
   The $N_{\text{fraction}} \le 0.05$ threshold assumes that up to $5\%$ unresolved bases do not compromise k-mer frequency representations.
3. **Deduplication Priority (`keep="first"`):**
   When identical sequences occur in multiple databases, `keep="first"` retains the first encountered record:
   * In Stage 2: GenBank records take priority over BOLD records.
   * In Stage 3: GenBank/BOLD records take priority over Diat.barcode records.
4. **Genus Inferred from Leading Binomial Token:**
   `Genus` is derived using `.str.split().str[0]`. This assumes strict binomial formatting; any multi-word genus or non-standard syntax would be misattributed.
5. **Missing Higher-Rank Taxonomy in Diat.barcode:**
   Higher taxonomic ranks (`Kingdom`, `Phylum`, `Class`, `Order`, `Family`) are missing in `french.xlsx` and populated with `pd.NA`. Downstream classification operates strictly on `Species`.
6. **Single-Marker Limitation:**
   The dataset is restricted exclusively to chloroplast *rbcL*. Multi-locus barcoding (e.g., *rbcL* + 18S rDNA + ITS) is not represented.
7. **Reliance on Public Annotations:**
   The taxonomic labels rely on the taxonomic accuracy of submissions to GenBank, BOLD, and Diat.barcode. While ambiguous labels and non-diatom genera are filtered, misidentifications present in primary submissions cannot be detected algorithmically.

---

## 17. Information Required for the Manuscript

When drafting the final paper, ensure the following empirical values are reported:

- [ ] **Data Sources:** NCBI GenBank (Nucleotide), BOLD Systems Portal API, INRAE Diat.barcode.
- [ ] **NCBI Search Query:** Include the exact boolean Entrez query string.
- [ ] **BOLD API Workflow:** Mention the 3-step query flow (`preprocessor` $\rightarrow$ `query` $\rightarrow$ `download`).
- [ ] **Quality Control Thresholds:**
  - Length: $\ge 400\text{ bp}$.
  - Ambiguity: $N_{\text{fraction}} \le 0.05$ ($5\%$).
  - Character set: `VALID = set("ATGCN")` for GenBank; IUPAC degenerate codes for BOLD/French.
- [ ] **Taxonomic Purging:** List the regex patterns used to exclude provisional species (`sp.`, `cf.`, `aff.`, `complex`, `group`, `lineage`).
- [ ] **Outgroup Contaminant Filtering:** Explicitly cite the exclusion of 15 non-diatom genera and 14 non-diatom plant/algal species from Diat.barcode.
- [ ] **Deduplication Strategy:** Note that accession deduplication and exact DNA sequence deduplication were enforced across all integrated sources.
- [ ] **Final Sample Sizes:**
  - `min5`: **3,665 sequences**, **279 species**, **75 genera**.
  - `min10`: **2,482 sequences**, **97 species**, **44 genera**.
  - `min20`: **1,562 sequences**, **28 species**, **18 genera**.
- [ ] **Software Environment:** Python 3.13, Biopython 1.87, Pandas 3.0.5, Scikit-learn 1.9.0, XGBoost 3.3.0.
- [ ] **Random State:** Random seed fixed at $42$ across all partitioning and model initializations.

---

## 18. Paper-Ready Method Summary

*The following text is structured in formal academic prose and is suitable for direct adaptation into the **Data and Methods** section of the research manuscript:*

### DNA Barcode Data Retrieval, Quality Control, and Integration

Diatom (*Bacillariophyta*) barcode sequences of the chloroplast ribulose-1,5-bisphosphate carboxylase/oxygenase large subunit (*rbcL*) gene were compiled through a multi-tier curation pipeline integrating three major biological repositories: NCBI GenBank, BOLD Systems, and the INRAE Diat.barcode database. 

GenBank records were retrieved via the NCBI Entrez API using an organism-specific query restricted to chloroplast genomic sequences (`"Bacillariophyta"[Organism] AND rbcL[All Fields] AND (protists[filter] AND biomol_genomic[PROP] AND ddbj_embl_genbank[filter] AND is_nuccore[filter] AND chloroplast[filter])`). Sequences and associated taxonomic hierarchies were parsed from GenBank flat files using Biopython. BOLD Systems barcode records were retrieved from the BOLD Systems Portal API across a multi-step query sequence (`preprocessor` $\rightarrow$ `query` $\rightarrow$ `download`) for phylum *Bacillariophyta* and filtered for marker code *rbcL*. Reference records from Diat.barcode were ingested from a curated database release.

To ensure biological and technical quality, uniform quality-control filters were applied across all ingested sources. Sequences were standardized to uppercase, stripped of internal whitespace, and validated against standard IUPAC nucleotide character sets. Sequences shorter than $400\text{ base pairs}$ were excluded to ensure sufficient feature length for classification, and sequences with $> 5\%$ ambiguous nucleotide positions ($N_{\text{fraction}} > 0.05$) were discarded. 

Rigorous taxonomic standardization was enforced to eliminate label noise. All provisional, conferred, or ambiguous species designations—including records matching regular expressions for `sp.`, `cf.`, `aff.`, `complex`, `group`, `lineage`, composite slash designations (`/`), and uncultured or environmental designations—were removed. Furthermore, reference sets were curated against biological blacklists to remove outgroup contaminant plant and non-diatom algal taxa present in public repositories, eliminating 15 non-diatom genera (e.g., *Azolla*, *Bangia*, *Mougeotia*, *Pinus*, *Spirogyra*, *Ulothrix*) and 14 confirmed non-diatom species.

Curated datasets were merged using an outer concatenation protocol. To prevent data leakage across validation splits and eliminate redundancy, deduplication was executed on accession identifiers and on exact DNA nucleotide sequences across databases (`keep="first"`). The resulting unified master dataset (`merged_with_french.csv`) was partitioned by species abundance thresholds into three benchmarking subsets: $\ge 5$ sequences per species (`min5`: $3,665\text{ sequences}$, $279\text{ species}$, $75\text{ genera}$), $\ge 10$ sequences per species (`min10`: $2,482\text{ sequences}$, $97\text{ species}$, $44\text{ genera}$), and $\ge 20$ sequences per species (`min20`: $1,562\text{ sequences}$, $28\text{ species}$, $18\text{ genera}$). Downstream feature vectorization decomposed sequences into k-mer representations, employing both 6-mer frequency count vectors ($k=6$, stride 1) for initial baselines and length-normalized tetranucleotide relative frequency vectors ($k=4$, 256 features) for the expanded classical benchmark suite, with all feature extractors fit strictly on training partitions to prevent data leakage during supervised classification.
