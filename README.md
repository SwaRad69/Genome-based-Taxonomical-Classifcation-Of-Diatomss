# Genome-Based Taxonomical Classification of Diatoms Using *rbcL* DNA Barcodes

Diatoms are microscopic algae found in freshwater and marine ecosystems. Species differ in their responses to environmental conditions, so identifying them can help researchers assess water quality and track ecological change. The chloroplast gene *rbcL* serves as a DNA barcode because it varies among many diatom species and has an established reference library. Closely related species can still have very similar barcodes, and some species have far fewer reference sequences than others. [Diat.barcode reference paper](https://doi.org/10.1038/s41598-019-51500-6)

This project benchmarks species identification from a single marker. It compares classical classifiers based on short DNA word frequencies with a neural classifier using embeddings from a pretrained genomic language model. It also examines whether synthetic oversampling improves recognition across species with uneven representation.

## Research Objectives

- Build a curated, multi-source reference dataset of diatom *rbcL* barcodes.
- Compare Random Forest, XGBoost and Naive Bayes using tetranucleotide frequencies with a multilayer perceptron (MLP) using species-aware DNABERT-S embeddings.
- Measure the effects of the synthetic minority oversampling technique (SMOTE) and kernel density estimation (KDE) on held-out performance, and test differences where predictions can be paired.
- Profile GPU batch inference for the frozen encoder and document the measured runtime, memory and energy trade-offs.

## Dataset Construction

NCBI GenBank records were retrieved through Entrez, BOLD Systems records through its data portal, and Diat.barcode records from the supplied spreadsheet. Source-specific scripts selected *rbcL* records, checked sequence length and nucleotide symbols, standardized taxonomic fields, and filtered ambiguous species assignments and known non-diatom contaminants. The integration scripts combined GenBank and BOLD first, then added Diat.barcode and deduplicated by accession and exact sequence. Each threshold retains all records from species meeting the stated minimum. [Extraction methods](data_extraction/DATA_EXTRACTION_METHODS.md) · [Extraction scripts and source spreadsheet](data_extraction/)

| Dataset | Minimum sequences per species | Sequences | Species | Unique genus labels | Use |
| --- | ---: | ---: | ---: | ---: | --- |
| Min5 | 5 | 3,665 | 279 | 122 | Final benchmark |
| Min10 | 10 | 2,482 | 97 | 50 | Final benchmark |
| Min20 | 20 | 1,562 | 28 | 19 (reconstructed) | Preprocessing and earlier experiments |

Min5 and Min10 counts come from the source CSVs whose ordered species and sequence fingerprints match the benchmark manifest. Applying the threshold script’s rule to the verified Min10 rows reproduces the documented Min20 sequence and species totals. The extraction notes list 75, 44 and 18 genera, respectively, and a 1,612 bp maximum sequence length. The verified Min5 and Min10 inputs each reach 2,874 bp. The archived Min20 CSV would be needed to check its original genus count directly. [Dataset manifest][dataset-manifest] · [Barcode length audit][dna-report] · [Threshold script](data_extraction/genbank_bold_french/data_splitter.py) · [Historical experiment results](data_extraction/genbank_bold_french/experiment_results.csv)

## System Architecture and Methodology

**Classical pipelines.** A sliding window of four bases encodes each barcode as a 256-dimensional vector of relative tetranucleotide frequencies. These features feed Random Forest, XGBoost or Naive Bayes. The final Naive Bayes runs use MultinomialNB with a fitted MinMax scaler on Min5 and GaussianNB on Min10. [Random Forest methods][rf-methods] · [XGBoost methods][xgb-methods] · [Naive Bayes methods][nb-methods]

**DNABERT-S pipeline.** The pinned pretrained transformer runs frozen and extracts contextual embeddings in batches. It averages final hidden states over attended tokens, including special tokens and excluding padding. Barcodes exceeding the encoder window use nonoverlapping windows whose pooled vectors are averaged by attended-token count. The resulting 768-dimensional embedding goes to an MLP with one hidden layer, ReLU, dropout and a species classification head. Training updates only the MLP. [DNABERT-S methods][dna-methods]

**Training conditions.** Original preserves the observed training distribution. SMOTE interpolates between feature vectors of neighboring examples from the same species. KDE draws synthetic vectors from a class-specific density estimated with Gaussian kernels in principal-component space. Both oversamplers target 30 fitting examples for eligible species below that count. They generate numerical features from the observed barcodes. [Random Forest methods][rf-methods] · [DNABERT-S methods][dna-methods]

```mermaid
flowchart TD
    A["Curated Min5 and Min10 barcodes"] --> B["Species-stratified train and test split"]
    B --> C["Tetranucleotide frequencies"]
    B --> D["Frozen DNABERT-S and mean pooling"]
    C --> E["Random Forest, XGBoost or Naive Bayes"]
    D --> F["Multilayer perceptron"]
    E --> G["Held-out species predictions"]
    F --> G
```

Both branches apply Original, SMOTE or KDE during fitting and evaluate on the observed test distribution.

## Experimental Evaluation

The current benchmark uses a species-stratified 80/20 sequence-level split with seed 42. Min5 has 2,932 training and 733 test sequences. Min10 has 1,985 training and 497 test sequences. Oversampling is confined to each cross-validation fitting fold or the full training partition for the final fit. Validation and test rows keep their original class distributions. [Dataset manifest][dataset-manifest] · [Evaluation audit][audit]

Random Forest selected hyperparameters by five-fold successive halving on the training partition. Its Min5 search uses five folds with only four training examples in the smallest class, so its search scorer can average over fewer species in individual folds. DNABERT-S selected MLP hyperparameters and the epoch budget by mean validation macro F1 in four stratified folds for Min5 and five for Min10. Current XGBoost and Naive Bayes runs use four and five folds for fixed-parameter training CV. Their reused settings were selected earlier on the full datasets, exposing rows now in the holdout to model selection. The current held-out scores, training CV and historical full-dataset CV are recorded under their respective protocols. [Evaluation audit][audit] · [Consolidated CV results](Statistical_Analysis/consolidated_cv_results.csv)

Macro F1 is the primary endpoint. It averages per-species F1 scores equally, giving rare species the same weight as common ones. Accuracy summarizes performance across all sequences and is more influenced by abundant species. The consolidated results also report macro precision and recall, balanced accuracy, multiclass Matthews correlation coefficient and macro one-vs-rest ROC-AUC. [Statistical methods][stats-methods]

## Experimental Results

The tables show held-out macro F1 to four decimal places. Bold marks the highest score for each dataset. The consolidation uses the Random Forest final CSV, the executed XGBoost and Naive Bayes notebook tables and the archived DNABERT-S run. [Source audit][audit]

### Min5

| Model | Original | SMOTE | KDE |
| --- | ---: | ---: | ---: |
| Random Forest | 0.8452 | 0.8623 | **0.8699** |
| XGBoost | 0.8235 | 0.8459 | 0.8438 |
| Naive Bayes | 0.8000 | 0.8064 | 0.8239 |
| DNABERT-S + MLP | 0.1656 | 0.6753 | 0.6993 |

### Min10

| Model | Original | SMOTE | KDE |
| --- | ---: | ---: | ---: |
| Random Forest | 0.9210 | **0.9267** | 0.9265 |
| XGBoost | 0.9146 | 0.9206 | 0.9205 |
| Naive Bayes | 0.8763 | 0.8754 | 0.8789 |
| DNABERT-S + MLP | 0.2609 | 0.7282 | 0.7488 |

Random Forest led every reported dataset and sampling condition, with KDE on Min5 and SMOTE on Min10 yielding the highest scores. Those fits achieved 92.36% and 94.37% accuracy, respectively. On Min10, the Random Forest SMOTE–KDE gap was approximately 0.01 percentage points in macro F1. KDE gave the DNABERT-S pipeline its highest score on both datasets, trailing the best Random Forest configuration by 17.1 points on Min5 and 17.8 on Min10. [Consolidated held-out results][heldout] · [Results heatmap](Statistical_Analysis/figures/heldout_macro_f1_heatmap.svg)

Classical oversampling effects ranged from a 0.09-point decrease for Min10 Naive Bayes with SMOTE to a 2.47-point gain for Min5 Random Forest with KDE. Every configuration scored higher on Min10. It contains fewer species with more examples per species on average, and its label space and test partition differ from Min5. Naive Bayes also uses a different estimator at the two thresholds. [Results and discussion](Statistical_Analysis/RESULTS_AND_DISCUSSION.md)

## Statistical Hypothesis Testing

The primary test used 10,000 paired prediction permutations to test exchangeability using the macro F1 difference. Exact McNemar tests assessed paired differences in accuracy. Pointwise 95% confidence intervals came from 10,000 paired bootstrap draws stratified by species, with a sensitivity analysis that resampled clusters of near-identical test sequences. Holm–Bonferroni correction covered the six eligible contrasts separately for each test, with an adjusted significance threshold of 0.05. [Statistical methods][stats-methods]

| Hypothesis | Comparisons performed | Statistically significant comparisons | Main finding |
| --- | --- | ---: | --- |
| H1 · DNABERT-S vs. each classical model within dataset and sampling condition | 0 paired tests, 18 descriptive contrasts | — | Classical scores were higher in all reported contrasts. The null remained untested because paired classical predictions could not be verified. |
| H2 · SMOTE or KDE vs. Original within model and dataset | 4 paired DNABERT-S tests, 12 classical contrasts descriptive | 4 of 4 | Rejected the null for both oversamplers on both thresholds. |
| H3 · KDE vs. SMOTE within model and dataset | 2 paired DNABERT-S tests, 6 classical contrasts descriptive | 0 of 2 | Failed to reject the null on both thresholds. Equivalence remains unresolved. |

For DNABERT-S, H2 improvements ranged from **46.73 to 53.36 percentage points**, with Holm-adjusted permutation *p* = 0.00060 for all four contrasts. The largest gain was Min5 KDE versus Original, with a 95% bootstrap interval of **51.40–55.01 points**. The McNemar decisions agreed with the primary tests. For H3, KDE led SMOTE by 2.39 and 2.06 points on Min5 and Min10, with adjusted permutation *p* = 0.2654 and 0.2656, respectively. The Min5 pointwise interval excluded zero (0.96–3.68 points), while the primary permutation test failed to reject. The interval holds species counts fixed, including singleton test species, while the permutation test can swap predictions on those rows. All inferential findings are exploratory because related sequences may violate row-level assumptions. [Analysis notebook][stats-notebook] · [Hypothesis test results][hypotheses] · [Prediction alignment audit](Statistical_Analysis/prediction_alignment_audit.csv) · [Effect-size plot](Statistical_Analysis/figures/macro_f1_difference_forest_plot.svg)

## Computational Performance

On an RTX 4070 Laptop GPU, frozen DNABERT-S inference at batch size 4 processed a fixed sample of 128 Min5 training sequences in **0.883 s** on average, reaching **145.07 ± 5.03 sequences/s** across three valid repetitions. This was **2.20×** the speed of GPU batch size 1 by mean elapsed time. Batch size 4 averaged 639.29 MiB peak allocated VRAM and 1.093 J per sequence of GPU-device energy measured by NVML. Batch sizes 8 and 16 failed the embedding consistency check. Full extraction took 27.64 s for Min5 and 18.57 s for Min10, excluding tokenization. [GPU profiling results][gpu-results] · [Extraction timings][embedding-runtime]

The current XGBoost fits ran on CUDA and recorded 29.25–162.83 s of final fit time across the six configurations. The archived timings cover different operations and execution environments, and the XGBoost results provide no matched CPU baseline. [Consolidated fit timings][heldout] · [XGBoost methods][xgb-methods]

## Key Findings and Research Conclusion

Tetranucleotide frequencies with Random Forest produced the strongest reported species classification on both evaluated datasets. The frozen DNABERT-S pipeline showed its largest practical gain when trained with either oversampler, although its best scores remained below the classical scores on both thresholds. This comparison reflects the combined effects of representation, classifier, tuning and sampling. The paired evidence supports a substantial benefit for the tested DNABERT-S oversampling protocols. The smaller KDE–SMOTE differences and the classical sampling gains have more limited evidential support. [Results and discussion](Statistical_Analysis/RESULTS_AND_DISCUSSION.md)

## Limitations

- The study uses one marker and public taxonomic annotations in a closed-set task. Closely related species may share very similar *rbcL* sequences, and species absent from the reference label set remain outside the evaluation.
- Exact deduplication removed identical records, but the audit found near-identical sequences across training and test sets. Specimen and lineage grouping was unavailable. Min5 also has 136 species with a single test example, which cannot vary within the stratified bootstrap.
- The XGBoost and Naive Bayes settings carry historical test exposure. Per-sequence classical predictions were unavailable for verified pairing. The DNABERT-S analysis uses one split per threshold and one fitted model per condition, so its intervals describe test-sample uncertainty conditional on the fits. Oversampling also increased the number of MLP optimizer updates, and encoder-pretraining overlap remains unresolved. [Benchmark audit][audit]

## Repository Structure

```
.
├── data_extraction/             # Source ingestion, curation scripts and extraction methods
│   ├── genbank_only/
│   ├── GenBank_and_BOLD/
│   └── genbank_bold_french/
├── Classical_Benchmark/         # Model notebooks, methods and Random Forest exports
│   ├── Random_Forest/
│   ├── XGBoost/
│   └── Naive_Bayes/
├── Deep_Learning_Benchmark/
│   └── DNABERT_S/              # Notebook, report and saved run under outputs/
└── Statistical_Analysis/       # Analysis code, methods, consolidated CSVs and figures/
```

## Explore the Project

| Component | Description | Resource |
| --- | --- | --- |
| Data extraction | Source processing and curation | [Methods](data_extraction/DATA_EXTRACTION_METHODS.md) |
| Random Forest | Successive halving and held-out evaluation | [Notebook][rf-notebook] · [Final CSV](Classical_Benchmark/Random_Forest/rf_final_tuned_results.csv) |
| XGBoost | Historical tuning and current CUDA benchmark | [Notebook][xgb-notebook] |
| Naive Bayes | Multinomial and Gaussian classifiers | [Notebook][nb-notebook] |
| DNABERT-S | Frozen embeddings, MLP and GPU profiling | [Notebook][dna-notebook] · [Benchmark report][dna-report] · [Saved run][dna-run] |
| Statistical analysis | Prediction alignment, paired tests and intervals | [Notebook][stats-notebook] · [Methods][stats-methods] · [Hypothesis tests CSV][hypotheses] |
| Consolidated results | Held-out metrics and interpretation | [Results CSV][heldout] · [Discussion](Statistical_Analysis/RESULTS_AND_DISCUSSION.md) |

## Reproducibility

1. **Data.** Obtain the original ordered `merged_min5.csv` and `merged_min10.csv` before rerunning benchmarks. The merged CSVs are absent from this repository snapshot. The extraction scripts and Diat.barcode spreadsheet are included. To reconstruct the pipeline, follow the GenBank, BOLD and Diat.barcode stages in order using Biopython, pandas, requests, tqdm and openpyxl. Fresh downloads may differ from the recorded fingerprints. [Extraction methods](data_extraction/DATA_EXTRACTION_METHODS.md) · [Dataset manifest][dataset-manifest]
2. **Classical benchmarks.** Use a Python Jupyter environment with NumPy, pandas, SciPy, scikit-learn, imbalanced-learn and Matplotlib. Install XGBoost for its notebook. Run Random Forest from the start with both CSVs in the notebook’s working directory. In the Naive Bayes and XGBoost notebooks, start at the appended 80/20 benchmark sections, using `NB_BENCHMARK_DATA_DIR` and `XGB_BENCHMARK_DATA_DIR` to point to the reference files. A CUDA-capable environment reproduces the measured XGBoost training setup. [Random Forest methods][rf-methods] · [Naive Bayes methods][nb-methods] · [XGBoost methods][xgb-methods]
3. **DNABERT-S.** Follow the pinned PyTorch and Transformers setup, set `DATA_DIR` and run the notebook from the first cell. The full run uses the pinned checkpoint and records the reference fingerprints, split indices and hardware. CUDA is required for GPU profiling. The notebook also supports CPU execution. [DNABERT-S methods][dna-methods]
4. **Statistical analysis.** Run the notebook or the following commands from the repository root. The six paired tests can run on CPU using saved predictions. To reproduce the raw-sequence audit and cluster sensitivity intervals, pass the original CSV directory via `--data-dir` or make the source files available at the recorded paths. [Statistical methods][stats-methods]

```sh
python -m pip install -r Statistical_Analysis/requirements.txt
python Statistical_Analysis/run_analysis.py --output-dir analysis-reproduction
```

## Contributors and Acknowledgements

The project draws on the sequence submitters and curators of NCBI GenBank, BOLD Systems and Diat.barcode, and on the open DNABERT-S checkpoint. [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) · [BOLD Systems](https://www.boldsystems.org/about/mission/) · [Diat.barcode](https://doi.org/10.1038/s41598-019-51500-6) · [DNABERT-S project](https://github.com/MAGICS-LAB/DNABERT_S)

## References

- Breiman, L. (2001). *Machine Learning*. [Random Forests](https://doi.org/10.1023/A:1010933404324)
- Chen, T. and Guestrin, C. (2016). *ACM SIGKDD*. [XGBoost: A Scalable Tree Boosting System](https://doi.org/10.1145/2939672.2939785)
- Chawla, N. V. et al. (2002). *Journal of Artificial Intelligence Research*. [SMOTE: Synthetic Minority Over-sampling Technique](https://doi.org/10.1613/jair.953)
- Taccaliti, E. and Aguilar-Ruiz, J. S. (2025). *BioData Mining*. [Improving classification on imbalanced genomic data via KDE-based synthetic sampling](https://doi.org/10.1186/s13040-025-00474-5)
- Zhou, Z. et al. (2025). *Bioinformatics*. [DNABERT-S: Pioneering Species Differentiation with Species-Aware DNA Embeddings](https://doi.org/10.1093/bioinformatics/btaf188)
- Rimet, F. et al. (2019). *Scientific Reports*. [Diat.barcode, an open-access curated barcode library for diatoms](https://doi.org/10.1038/s41598-019-51500-6)

[rf-notebook]: Classical_Benchmark/Random_Forest/random_forest_benchmark.ipynb
[rf-methods]: Classical_Benchmark/Random_Forest/RANDOM_FOREST_BENCHMARK_METHODS.md
[xgb-notebook]: Classical_Benchmark/XGBoost/XGBoost_Benchmark_Results.ipynb
[xgb-methods]: Classical_Benchmark/XGBoost/XGBOOST_BENCHMARK_METHODS.md
[nb-notebook]: Classical_Benchmark/Naive_Bayes/nb_benchmark.ipynb
[nb-methods]: Classical_Benchmark/Naive_Bayes/NAIVE_BAYES_BENCHMARK_METHODS.md
[dna-notebook]: Deep_Learning_Benchmark/DNABERT_S/dnabert_s_benchmark.ipynb
[dna-methods]: Deep_Learning_Benchmark/DNABERT_S/DNABERT_S_BENCHMARK_METHODS.md
[dna-report]: Deep_Learning_Benchmark/DNABERT_S/DNABERT_S_BENCHMARK_REPORT.md
[dna-run]: Deep_Learning_Benchmark/DNABERT_S/outputs/benchmark/71550d4f1e6d5803/
[dataset-manifest]: Deep_Learning_Benchmark/DNABERT_S/outputs/benchmark/71550d4f1e6d5803/dnabert_s_dataset_manifest.csv
[gpu-results]: Deep_Learning_Benchmark/DNABERT_S/outputs/benchmark/71550d4f1e6d5803/gpu_profiling/20261201T175012628671Z/gpu_parallel_benchmark_results.csv
[embedding-runtime]: Deep_Learning_Benchmark/DNABERT_S/outputs/benchmark/71550d4f1e6d5803/dnabert_s_embedding_runtime.csv
[stats-notebook]: Statistical_Analysis/statistical_analysis.ipynb
[stats-methods]: Statistical_Analysis/STATISTICAL_ANALYSIS_METHODS.md
[hypotheses]: Statistical_Analysis/hypothesis_test_results.csv
[heldout]: Statistical_Analysis/consolidated_test_results.csv
[audit]: Statistical_Analysis/analysis_limitations.md
