# Results and discussion

## Held-out model performance

Random Forest led the reported held-out macro F1 rankings in all six dataset-by-sampling conditions. XGBoost ranked second and Naive Bayes third in each condition. The highest Random Forest scores were **0.8699 with KDE on Min5** and **0.9267 with SMOTE on Min10**. Min10 Random Forest with KDE scored 0.9265, a difference of about 0.01 percentage points from SMOTE. The best XGBoost results were 0.8459 and 0.9206, both with SMOTE. Naive Bayes peaked with KDE at 0.8239 and 0.8789. These are descriptive rankings. [Held-out results](consolidated_test_results.csv) · [Grouped bars](figures/heldout_macro_f1_grouped_bars.svg) · [Heatmap](figures/heldout_macro_f1_heatmap.svg)

DNABERT-S with KDE scored 0.6993 on Min5 and 0.7488 on Min10. Those scores were 17.1 and 17.8 percentage points below the best Random Forest result at each threshold. For matched dataset and sampling settings, DNABERT-S trailed the reported classical scores by 12.5–68.0 percentage points. All 18 H1 contrasts lacked verifiable per-sequence classical predictions, so the observed gaps have no paired confidence intervals or p-values. The models also differ in classifier architecture, training and sampling implementation, which precludes assigning the gap solely to the representation. [H1 contrasts](hypothesis_test_results.csv) · [Model comparison figure](figures/macro_f1_difference_forest_plot.svg)

## Sampling effects

### Verified paired analysis for DNABERT-S

| Dataset | Contrast | Macro F1 change, pp | 95% paired bootstrap CI, pp | Permutation p, raw / Holm | Exact McNemar p, raw / Holm |
| --- | --- | ---: | ---: | ---: | ---: |
| Min5 | SMOTE vs. Original | +50.97 | [49.17, 52.57] | 0.000100 / 0.000600 | 3.21 × 10⁻⁴⁰ / 1.60 × 10⁻³⁹ |
| Min5 | KDE vs. Original | +53.36 | [51.40, 55.01] | 0.000100 / 0.000600 | 1.38 × 10⁻⁴⁵ / 8.31 × 10⁻⁴⁵ |
| Min5 | KDE vs. SMOTE | +2.39 | [0.96, 3.68] | 0.1327 / 0.2654 | 0.0725 / 0.1449 |
| Min10 | SMOTE vs. Original | +46.73 | [42.08, 50.13] | 0.000100 / 0.000600 | 3.45 × 10⁻²¹ / 1.04 × 10⁻²⁰ |
| Min10 | KDE vs. Original | +48.79 | [44.75, 52.08] | 0.000100 / 0.000600 | 1.54 × 10⁻²² / 6.17 × 10⁻²² |
| Min10 | KDE vs. SMOTE | +2.06 | [−0.42, 5.19] | 0.2656 / 0.2656 | 0.2295 / 0.2295 |

For H2, we **reject the null hypothesis** for both oversamplers at both thresholds under the paired exchangeability test. The macro F1 improvements were large, at 46.7–53.4 percentage points, and exact McNemar tests also rejected equal marginal accuracy after their own adjustment. No random permutation matched or exceeded the four observed H2 differences in absolute value. The reported raw p-value is the resolution limit of the 10,000-draw test. These estimates measure the whole training protocol. Both oversamplers increased the number of training examples, giving the MLP more optimizer updates at the same number of epochs. [Paired outcomes and p-values](hypothesis_test_results.csv) · [DNABERT-S training methods](../Deep_Learning_Benchmark/DNABERT_S/DNABERT_S_BENCHMARK_METHODS.md)

For H3, we **fail to reject the null hypothesis** on both thresholds. KDE's observed gains over SMOTE were about two percentage points and neither exact McNemar comparison reached the adjusted threshold. On Min5, the pointwise species-stratified bootstrap interval excludes zero while the paired permutation test fails to reject. The interval resamples within fixed species counts and therefore holds singleton test rows fixed. The permutation test swaps models' predictions within those rows as well and calibrates against prediction exchangeability. The primary decision follows the permutation test. Evidence of equivalence between KDE and SMOTE remains unresolved. [Paired outcomes and p-values](hypothesis_test_results.csv) · [Statistical methods](STATISTICAL_ANALYSIS_METHODS.md)

Resampling the near-identical test-sequence components together changed none of the interval conclusions about zero. The Min5 KDE–SMOTE sensitivity interval was 0.95 to 3.71 points, and the Min10 interval was −0.41 to 5.30 points. This sensitivity check addresses the detected within-test clusters under one similarity rule. The fitted models still encounter near-identical training and test barcodes, and specimen-level generalization remains unverified. [Sequence audit](analysis_limitations.md) · [Cluster bootstrap intervals](hypothesis_test_results.csv)

### Descriptive sampling effects for the classical models

Compared with Original, the observed classical effects ranged from −0.09 to +2.47 percentage points. On Min5, the largest gains came from KDE for Random Forest (+2.47) and Naive Bayes (+2.39) and from SMOTE for XGBoost (+2.24). On Min10 the best reported gain per classical model was 0.26–0.60 points. Min10 Naive Bayes lost 0.09 points under SMOTE. These contrasts suggest that practical gains varied across models and datasets. Missing paired classical predictions and differences in method-specific fitting and selection prevent an inferential claim about a model-by-sampling interaction. The classical H2 and H3 results remain descriptive. [Held-out results](consolidated_test_results.csv) · [Pairing audit](prediction_alignment_audit.csv)

## Min5 and Min10

Min5 contains 3,665 sequences across 279 species, with a mean of 13.1 sequences per species and 136 species represented by just one test record. Min10 contains 2,482 sequences across 97 species, with a mean of 25.6 sequences per species and at least two test records for each species. The highest species count is 228 in both datasets. As the threshold increases, the classifier distinguishes fewer species and the retained species have more records per class on average. Every model-by-sampling condition had a higher reported macro F1 on Min10. The thresholds define overlapping tasks with different samples, class distributions and label spaces, so the comparison is descriptive. Naive Bayes also changes from MultinomialNB to GaussianNB between thresholds. Current CV and historical full-dataset CV are reported alongside their respective protocols and were excluded from significance testing. [Pairing audit](prediction_alignment_audit.csv) · [Held-out results](consolidated_test_results.csv) · [CV summaries](consolidated_cv_results.csv)

## Computational measurements

In the selected DNABERT-S profiler run, GPU batch size 4 processed the 128-sequence sample at **145.07 ± 5.03 sequences/s** across three valid repetitions, a **2.20×** speedup over batch size 1 on the RTX 4070 Laptop GPU. It used 639.29 MiB of peak allocated VRAM and 1.093 J/sequence of measured GPU-device energy. Batch sizes 8 and 16 failed the preset embedding consistency criterion. Full encoder extraction took 27.64 s for Min5 and 18.57 s for Min10, excluding tokenization. [Profiler results](../Deep_Learning_Benchmark/DNABERT_S/outputs/benchmark/71550d4f1e6d5803/gpu_profiling/20261201T175012628671Z/gpu_parallel_benchmark_results.csv) · [Full extraction timings](../Deep_Learning_Benchmark/DNABERT_S/outputs/benchmark/71550d4f1e6d5803/dnabert_s_embedding_runtime.csv)

Observed final training times ranged from 2.85–85.56 s for Random Forest, 29.25–162.83 s for XGBoost, 0.012–0.601 s for Naive Bayes and 0.65–2.72 s for the DNABERT-S MLP. Random Forest's measured final fit includes its wrapper's resampling. Naive Bayes includes applicable resampling and scaling. XGBoost trained on CUDA and recorded resampling and CPU inference separately in its original exports. DNABERT-S recorded classifier fitting separately from resampling and frozen encoder extraction. Different runtime scopes and execution environments preclude an end-to-end speed ranking across the four benchmarks. [Reported fit timings](consolidated_test_results.csv) · [Model audit](analysis_limitations.md)

## Scope of the evidence

The benchmark supports a large, exploratory held-out benefit from adding either oversampler to the fitted DNABERT-S pipeline on these particular splits. For KDE versus SMOTE, the observed advantages were smaller and the primary tests failed to reject. Classical model rankings describe the archived scores. Historical selection exposure for Naive Bayes and XGBoost, unresolved specimen and lineage dependence, potential encoder-pretraining overlap, and one fit per condition limit broader conclusions. [Benchmark audit and limitations](analysis_limitations.md)
