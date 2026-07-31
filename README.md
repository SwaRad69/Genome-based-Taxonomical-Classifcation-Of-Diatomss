# DNA Barcode-Based Diatom Species Classification

[![Research Repo](https://img.shields.io/badge/Repository-Research%20Project-blue)](https://github.com/)
[![DNA Barcoding](https://img.shields.io/badge/DNA-Barcoding-darkgreen)](https://www.ncbi.nlm.nih.gov/)
[![Machine Learning](https://img.shields.io/badge/ML-Classical%20%2B%20Deep%20Learning-orange)](https://scikit-learn.org/)

> Public research repository for DNA barcode-based diatom species classification using curated rbcL sequences, classical machine learning baselines, and future DNABERT fine-tuning.

## Project Overview

DNA barcoding is a molecular identification approach that uses a short, standardized DNA region to distinguish biological taxa. In this project, the focus is on the chloroplast **rbcL** marker, which is widely used in algal and diatom systematics because it is sufficiently conserved for broad amplification while still retaining useful taxonomic signal for species-level discrimination.

Diatoms are ecologically important microalgae that contribute substantially to aquatic primary production, biogeochemical cycling, and environmental monitoring. Accurate diatom classification supports biodiversity studies, water-quality assessment, and the development of scalable computational taxonomy tools.

The objective of this project is to build a reproducible pipeline for cleaning and integrating rbcL barcode data from multiple public sources, then evaluate species classification performance with classical machine learning baselines and prepare the project for transformer-based deep learning with DNABERT.

## Features

- Dataset collection from multiple publicly available DNA barcode sources
- Sequence and taxonomic cleaning to standardize records
- Dataset merging across databases with duplicate removal
- Filtering by sequence quality, length, and ambiguity content
- Generation of minimum 5, minimum 10, and minimum 20 sequence-per-species datasets
- Classical machine learning baselines for species classification
- Deep learning extension planned with DNABERT fine-tuning

## Repository Structure

The repository is currently organized as a flat, script-based workspace rather than a nested folder hierarchy. The structure below includes only the scripts, notebook, and documentation files that are present in the project.

```text
project/
├── check.py
├── data_splitter.py
├── french_cleaner.py
├── french_species_list.py
├── merge_data.py
├── model.ipynb
├── non_standard_yeet.py
├── species_cleaner.py
├── species_count.py
└── README.md
```

| File | Purpose |
| --- | --- |
| `check.py` | Reports record counts, unique accessions, unique sequences, and duplicate summaries for the merged dataset. |
| `data_splitter.py` | Creates the minimum 5, minimum 10, and minimum 20 sequence-per-species subsets used for downstream experiments. |
| `french_cleaner.py` | Cleans the French barcode dataset by keeping rbcL records, removing missing or uncertain taxonomy, filtering sequence quality, and standardizing columns. |
| `french_species_list.py` | Extracts the unique species list from the cleaned French dataset. |
| `merge_data.py` | Merges the cleaned datasets, removes duplicate accessions and duplicate sequences, and saves the combined reference set. |
| `model.ipynb` | Interactive notebook for exploratory modeling, baseline experiments, and result visualization. |
| `non_standard_yeet.py` | Removes confirmed non-diatom taxa and species names that do not meet standard taxonomic conventions. |
| `species_cleaner.py` | Removes taxa known to be non-diatoms from the cleaned barcode dataset. |
| `species_count.py` | Computes species-level sequence counts for the merged dataset. |

## Dataset Preparation

The preprocessing pipeline is designed to produce a curated rbcL barcode dataset suitable for supervised species classification.

1. Collection from multiple databases: records are gathered from public DNA barcode resources and harmonized into a common tabular format.
2. Sequence cleaning: sequences are standardized to uppercase, whitespace is removed, and invalid characters are filtered out.
3. Taxonomic cleaning: records with uncertain or non-standard species labels are removed to reduce label noise.
4. Length filtering: sequences shorter than the minimum accepted barcode length are excluded.
5. Ambiguous nucleotide filtering: sequences with excessive ambiguous bases are removed to improve training quality.
6. Removal of duplicate accessions: repeated entries with the same accession identifier are eliminated.
7. Removal of duplicate sequences: identical barcode sequences are deduplicated so the model does not overcount repeated observations.
8. Merging multiple databases: cleaned sources are combined into a unified dataset for downstream modeling.
9. Thresholded dataset generation: minimum 5, minimum 10, and minimum 20 sequence-per-species subsets are produced to support experiments under different class-frequency constraints.

> **Note:** These preprocessing steps are intended to improve label reliability, reduce redundancy, and create more realistic benchmarking conditions for barcode-based species classification.

## Machine Learning Models

The project includes classical machine learning baselines to establish strong, interpretable reference points before deep learning experiments.

| Model | Why it is included |
| --- | --- |
| Multinomial Naive Bayes | A lightweight baseline that works well for sparse k-mer or token-count representations and provides a fast first benchmark. |
| Linear SVM | A strong linear classifier that often performs well on high-dimensional sequence features. |
| Random Forest | A non-linear ensemble method that can capture interactions between sequence-derived features while remaining relatively robust. |
| XGBoost | A gradient-boosted tree model that offers competitive performance on structured features and serves as a strong tabular baseline. |

## Deep Learning

DNABERT will be fine-tuned for diatom species classification and compared directly against the classical machine learning baselines. This will make it possible to assess whether transformer-based sequence representations improve classification performance for rbcL barcode data under the same dataset splits and evaluation protocol.

## Evaluation Metrics

The following metrics are used to assess model performance:

| Metric | Why it matters |
| --- | --- |
| Accuracy | Measures the overall fraction of correctly classified sequences and provides a simple global summary. |
| Precision | Indicates how many predicted samples for a species are actually correct, which is important when false positives are costly. |
| Recall | Measures how many true samples for a species are recovered, which is important for rare or underrepresented taxa. |
| F1-score | Balances precision and recall and is especially useful for multi-class problems with class imbalance. |

These metrics are important because barcode classification datasets are often imbalanced across species, so a single score can hide weaknesses on minority classes.

## Workflow

```mermaid
flowchart TD
    A[Collect rbcL barcode records] --> B[Clean sequences and taxonomy]
    B --> C[Merge curated databases]
    C --> D[Remove duplicates and low-quality records]
    D --> E[Generate min 5 / min 10 / min 20 datasets]
    E --> F[Train classical ML baselines]
    E --> G[Fine-tune DNABERT]
    F --> H[Evaluate with accuracy, precision, recall, F1]
    G --> H
    H --> I[Compare results and prepare publication figures]
```

## Results

This section is reserved for experimental results and publication-ready figures.

### Placeholder Items

- Final model comparison table
- Confusion matrix figures
- Per-class performance summaries
- Ablation studies by dataset threshold
- DNABERT comparison results

> **Placeholder:** Insert the final benchmark table and plots here after model training is complete.

## Future Work

- DNABERT fine-tuning
- Hierarchical taxonomic classification
- Additional barcode markers
- Multi-marker fusion
- More diatom species
- Explainable AI
- Dataset expansion

## Installation

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the project dependencies.

Example setup:

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter openpyxl
```

For DNABERT experimentation, you will also need the deep learning stack used for transformer fine-tuning, such as `torch` and `transformers`.

## Usage

1. Prepare and clean the barcode datasets using the preprocessing scripts.
2. Merge the cleaned sources into a unified rbcL reference dataset.
3. Remove duplicate accessions and duplicate sequences.
4. Generate the minimum 5, minimum 10, and minimum 20 sequence-per-species subsets.
5. Train and compare the classical machine learning baselines.
6. Fine-tune DNABERT on the same classification task.
7. Evaluate models using accuracy, precision, recall, and F1-score.
8. Summarize the findings in tables and figures for publication.

## License

> **Placeholder:** Add the project license here before public release.

## Citation

If you use this repository in research, please cite the project once the final manuscript or preprint is available.

```bibtex
@misc{diatom_barcode_classification,
  title        = {DNA Barcode-Based Diatom Species Classification},
  author       = {Your Name Here},
  year         = {2026},
  howpublished = {GitHub repository},
  note         = {Placeholder citation to be updated with the final publication details}
}
```

## Acknowledgements

This project makes use of publicly available DNA barcode databases and open-source machine learning libraries. Their contributions make it possible to build reproducible, data-driven workflows for diatom species classification.
