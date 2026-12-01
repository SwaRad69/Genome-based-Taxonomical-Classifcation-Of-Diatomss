# Statistical analysis methods

## Benchmark sources and metrics

The primary endpoint was held-out macro F1, the unweighted mean of the per-species F1 scores. A species with zero true and predicted support receives an F1 of zero. The held-out table records accuracy, macro precision, macro recall, macro F1, balanced accuracy, multiclass Matthews correlation coefficient and macro one-vs-rest ROC-AUC. Matches to benchmark aggregates preserve the precision of the source. `NA` indicates an unavailable value. [Held-out results](consolidated_test_results.csv)

The analysis collected the final 80/20 results from the Random Forest full-precision CSV, the executed Naive Bayes and XGBoost notebook tables and DNABERT-S benchmark run `71550d4f1e6d5803`. It recalculated all seven DNABERT-S metrics from the test labels, class predictions and aligned probabilities. The other models' metrics were transcribed at the precision stored in their authoritative aggregate artifacts. [Source and recovery audit](analysis_limitations.md)

The CV table records current inner or fixed-parameter CV and labels historical full-dataset rows explicitly. The Random Forest tuning export stores the winning candidate's macro F1 scores and uses population SD. Naive Bayes reports population SD. The current XGBoost and DNABERT-S summaries use sample SD. The DNABERT-S winner's summary was checked against the corresponding fold scores. Inner selection scores are descriptive and susceptible to selection optimism. CV training folds overlap, so fold-level means and SDs were used descriptively throughout. [CV results](consolidated_cv_results.csv)

## Pairing and eligibility

The audit matched dataset fingerprints before joining predictions to the saved partition by `Sample_ID`. The identifier consists of the SHA-256 of the compact UTF-8 JSON representation of the (species, sequence) record and an occurrence suffix. The audit checked one-to-one coverage, original row index, accession, sequence SHA-256, true species and numeric label, split position, ordered probability columns and predicted species. It reconstructed both ordered dataset fingerprints and splits from the referenced read-only source CSVs. It verified train–test disjointness, class coverage, the inner-fold train/validation assignments, fit-only class counts before and after resampling and the saved experiment checksums. [Pairing audit](prediction_alignment_audit.csv)

The retrospective families were DNABERT-S versus each classical model at common dataset and sampling settings (H1), each oversampler versus Original within a model and dataset (H2), and KDE versus SMOTE within a model and dataset (H3). Differences are configuration A minus configuration B. All planned rows appear in the audit. Six DNABERT-S rows met the pairing criteria. Thirty-six rows lacked verifiable paired outcomes. Their reported macro F1 differences remain descriptive. The eligible rows are also exploratory because the benchmark used one sequence-level split at each threshold, with unresolved specimen dependence. [Comparison results](hypothesis_test_results.csv)

## Paired inference

**Permutation test.** The observed statistic was the difference in macro F1 with the dataset's fixed species set. Each of 10,000 draws independently swapped the paired class predictions with probability 0.5 for each sequence, leaving truth unchanged. For `b` draws with an absolute difference at least as large as observed, the two-sided Monte Carlo p-value was `(b + 1) / 10,001`. This tests the prediction-exchangeability null corresponding to the research hypothesis of equal macro F1. Equality of population macro F1 alone does not establish exchangeability. The test assumes model labels can be exchanged jointly under independent within-pair swaps conditional on the design. Related specimens and repeated lineages can violate this assumption and affect calibration. [Paired randomization conventions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) · [Phipson and Smyth, 2010](https://pubmed.ncbi.nlm.nih.gov/21044043/)

**Exact McNemar test.** The test treated correctness as binary and tabulated both correct, A only correct, B only correct and both incorrect. Conditional on the discordant total, A-only wins follow a binomial distribution with probability 0.5 under the null of equal marginal accuracy, assuming independent paired observations. The exact two-sided test used `scipy.stats.binomtest` and assigned p = 1 when there were no discordant pairs. [SciPy exact binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)

**Bootstrap intervals.** The primary intervals used 10,000 paired resamples stratified by true species. Each resample drew the observed number of rows per species with replacement and used the same row indices for both models. Percentiles 2.5 and 97.5 gave the pointwise 95% interval. These intervals reflect test-sample uncertainty conditional on the fitted models, species counts and selected split. They do not capture training-run variability or variation in species prevalence. A species with one test row cannot vary in this bootstrap. The grouped sensitivity analysis sampled the observed number of connected components within each species with replacement and retained all rows of each sampled component. A resample can therefore vary in its number of rows per species. The components used same-species, same-length test barcodes differing at at most two positions. These components are proxies for dependence, with no verified specimen linkage. [Sequence audit and limitations](analysis_limitations.md)

**Multiplicity.** Holm–Bonferroni adjusted the six primary permutation p-values together across H2, H3 and both thresholds. The six McNemar p-values received a separate Holm adjustment. The decision threshold was adjusted p ≤ 0.05. Bootstrap intervals are pointwise. A failure to reject leaves equivalence unresolved. [Holm, 1979](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf)

## CPU reproduction

Run the [analysis notebook](statistical_analysis.ipynb) from the repository root or the analysis directory, or use the command line from the repository root.

```text
python -m pip install -r Statistical_Analysis/requirements.txt
python -m unittest discover -s Statistical_Analysis -v
python Statistical_Analysis/run_analysis.py
```

If the original `merged_min5.csv` and `merged_min10.csv` files are elsewhere, pass their shared directory with `--data-dir` or set `data_dir` in the notebook. The default search checks repository copies and the file paths in the DNABERT-S dataset manifest. When the source CSVs are unavailable, saved split, label and prediction artifacts still support the six paired tests. The original-file checks, similarity screen and cluster sensitivity intervals are then unavailable. The reports describe the completed run with the raw reference files present. Use `--output-dir` to put regenerated CSVs and figures in a separate directory.

The seed was 42, reset for each test and each bootstrap. Predictions were ordered by stable sample ID before resampling. The implementation used batches of up to 256 draws and per-species true-positive, predicted and support counts, avoiding confusion matrices for individual draws. The verified CPU run used Python 3.14.5, NumPy 2.5.1, pandas 3.0.5, SciPy 1.18.0, scikit-learn 1.9.0 and Matplotlib 3.11.1. It reads the benchmark inputs in place and requires no encoder, GPU, model training or model inference.
