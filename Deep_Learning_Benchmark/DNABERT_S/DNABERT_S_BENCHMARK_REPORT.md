# DNABERT-S Diatom Species Classification and GPU Inference Benchmark

## 1. Study overview

This benchmark evaluated frozen DNABERT-S embeddings for supervised diatom species classification on the repository’s Min5 and Min10 datasets. At each threshold, a multilayer perceptron (MLP) was trained with the original class distribution, the synthetic minority oversampling technique (SMOTE), and kernel density estimation (KDE). KDE produced the highest held-out Macro F1 at both thresholds, reaching **0.6993 on Min5** and **0.7488 on Min10**. In a separate 128-sequence inference benchmark, GPU batch size 4 was the fastest size that passed the embedding consistency check, with **145.07 sequences/s** and a **2.20× speedup** over GPU batch size 1. All six classifier experiments used the full reference datasets and finished on 1 December 2026 on an NVIDIA GeForce RTX 4070 Laptop GPU. [Executed notebook][notebook] · [Held-out results][test] · [GPU results][gpu]

## 2. Datasets and evaluation design

The reference CSVs combine curated records from NCBI GenBank, BOLD and Diat.barcode. Min5 retains species with at least five records and Min10 retains species with at least ten. The notebook verifies the row counts, species counts and SHA-256 fingerprints of the ordered `(Species, Sequence)` records before splitting. It encodes species labels separately for each threshold and preserves the original row index and stable sample ID. [Data extraction methods][data] · [Dataset manifest][manifest]

| Dataset | Source CSV | Rows | Species | Rows per species | Training | Held-out test | Smallest training class | Inner CV folds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Min5 | `merged_min5.csv` | 3,665 | 279 | 5–228 | 2,932 | 733 | 4 | 4 |
| Min10 | `merged_min10.csv` | 2,482 | 97 | 10–228 | 1,985 | 497 | 8 | 5 |

Each threshold uses a species-stratified 80/20 split with seed 42. The three sampling conditions share that split and its shuffled, stratified inner folds. The fold count is capped by the smallest training class so that every validation fold contains each species. Every sampling fit uses only the training rows of its fold, or the full training partition during final refitting. Model selection uses the inner validation folds. The final models score the original held-out sequences with their natural class counts. [Min5 split and fold assignments][split5] · [Min10 split and fold assignments][split10] · [Run configuration][config]

Sample IDs show that all 2,482 Min10 records also appear in Min5. The independently drawn test partitions share 96 IDs. Min5 and Min10 therefore represent overlapping classification tasks with different label sets. The Min5 test set also has 136 species represented by a single record, making its per-species recall especially sensitive to individual errors. Min10 has at least two test records per species. [Min5 split][split5] · [Min10 split][split10]

## 3. Representation and classifier

DNABERT-S is a DNA encoder derived from DNABERT-2 and trained to produce species-aware embeddings. This benchmark pins the official `zhihan1996/DNABERT-S` checkpoint to revision `00e47f96cdea35e4b6f5df89e5419cbe47d490c6` and uses the checkpoint’s PyTorch eager attention path. All 117,068,544 encoder parameters remain frozen. The downstream species classifier is the only trained component. [Zhou et al., Bioinformatics, 2025](https://doi.org/10.1093/bioinformatics/btaf188) · [Pinned checkpoint](https://huggingface.co/zhihan1996/DNABERT-S/tree/00e47f96cdea35e4b6f5df89e5419cbe47d490c6) · [Encoder metadata][encoder]

The tokenizer applies byte-pair encoding to uppercase barcodes and retains the checkpoint’s representation of IUPAC ambiguity symbols, including unknown tokens. Sequences are split into consecutive, nonoverlapping windows when they exceed 512 tokens including special tokens. For each window, the notebook pools the final hidden states by averaging all attended positions, including special tokens, while excluding padding. For a multiwindow barcode, it weights each window mean by its attended token count. Encoder execution uses float16 autocast and pooling uses float32 accumulation, yielding 768 features per sequence. [Official pooling example](https://github.com/MAGICS-LAB/DNABERT_S#4-quick-start) · [Encoder metadata][encoder]

| Dataset | Barcode length in bases, min / median / max | Content tokens, min / median / max | Rows with unknown tokens | Rows requiring multiple windows |
| --- | ---: | ---: | ---: | ---: |
| Min5 | 413 / 1,347 / 2,874 | 85 / 275 / 581 | 335 | 1 |
| Min10 | 418 / 1,352 / 2,874 | 85 / 278 / 581 | 276 | 1 |

Content token counts exclude the two special tokens added per window. The longest barcode uses 581 content tokens and is represented by two windows in each dataset. [Min5 sequence audit][length5] · [Min10 sequence audit][length10]

The MLP accepts the 768 unstandardized embedding features and applies a linear layer, ReLU, dropout and a linear species head. Training uses float32, unweighted multiclass cross-entropy and AdamW. The softmax probability columns follow the dataset-wide species order, and the maximum-probability class is the predicted species. The selected model has 536,855 trainable parameters for Min5 and 443,489 for Min10. [Notebook][notebook] · [Held-out results][test] · [Min5 label map][labels5] · [Min10 label map][labels10]

## 4. Sampling and hyperparameter selection

| Condition | Training procedure | Final training rows, Min5 / Min10 |
| --- | --- | ---: |
| Original | Fit on the observed class distribution. | 2,932 / 1,985 |
| SMOTE | Interpolate between same-class neighbors in the embedding space for classes with 2–29 fitting rows. Use the smaller of five neighbors and one fewer than the smallest eligible class. The final fits used 3 neighbors for Min5 and 5 for Min10. | 8,919 / 3,461 |
| KDE | Fit a PCA representation per eligible class with 3–29 fitting rows. Limit its dimension by the sample count minus one, embedding width, numerical rank and 50 components. Draw samples from a Gaussian KDE with Silverman bandwidth and map them back through inverse PCA. | 8,919 / 3,461 |

Both oversamplers target 30 fitting rows per eligible species. The final fits expanded 266 Min5 classes and 83 Min10 classes. The saved class audit records successful sampling for every eligible class in the folds and final fits. Generated observations are signed embedding vectors. The source barcode sequences are the observed sequences from the reference CSVs. [Sampling audit][sampling]

A seeded search drew six candidates from hidden widths of 128, 256 and 512, learning rates of 0.0001, 0.0003 and 0.001, dropout probabilities of 0.1, 0.2 and 0.3, weight decay of 0, 0.0001 and 0.01, and batch sizes of 128 and 256. The same candidates were trained from fresh weights in each condition and scored at epochs 10, 20 and 30. Mean validation Macro F1 selected the candidate and epoch budget. Ties favored fewer epochs and then earlier candidate order. All six selected **512 hidden units, learning rate 0.0003, dropout 0.2, weight decay 0.01, classifier batch size 256 and 30 epochs**. The winners were refit from fresh weights on their full training partitions. Thirty epochs was the upper search limit, so the result establishes the best evaluated budget under this search. [Run configuration][config] · [Selected hyperparameters][best] · [Candidate results][tuning]

| Dataset | Sampling | Inner CV folds | Validation Macro F1, mean ± sample SD |
| --- | --- | ---: | ---: |
| Min5 | Original | 4 | 0.0800 ± 0.0117 |
| Min5 | SMOTE | 4 | 0.5954 ± 0.0646 |
| Min5 | KDE | 4 | **0.6396 ± 0.0534** |
| Min10 | Original | 5 | 0.1627 ± 0.0082 |
| Min10 | SMOTE | 5 | 0.6975 ± 0.0236 |
| Min10 | KDE | 5 | **0.7397 ± 0.0506** |

These are validation scores of the selected configurations. The standard deviations describe variation across the inner folds. The exports contain 108 candidate-by-epoch summaries and 486 fold-level score records across all six experiments. [Selected CV results][cv] · [Fold-level scores][folds]

## 5. Held-out results

| Dataset | Sampling | Accuracy | Macro precision | Macro recall | Macro F1 | Balanced accuracy | MCC | Macro OvR ROC-AUC | Macro AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Min5 | Original | 0.4980 | 0.1601 | 0.2026 | 0.1656 | 0.2026 | 0.4906 | 0.9607 | 0.6022 |
| Min5 | SMOTE | 0.7776 | 0.6800 | 0.7241 | 0.6753 | 0.7241 | 0.7749 | 0.9833 | 0.8086 |
| Min5 | KDE | 0.7954 | 0.7060 | 0.7437 | **0.6993** | 0.7437 | 0.7929 | 0.9832 | 0.8312 |
| Min10 | Original | 0.5915 | 0.2719 | 0.2905 | 0.2609 | 0.2905 | 0.5806 | 0.9737 | 0.6825 |
| Min10 | SMOTE | 0.8149 | 0.7588 | 0.7448 | 0.7282 | 0.7448 | 0.8099 | 0.9895 | 0.8209 |
| Min10 | KDE | 0.8290 | 0.7793 | 0.7727 | **0.7488** | 0.7727 | 0.8246 | 0.9919 | 0.8503 |

Macro F1 averages the per-species F1 scores equally. Balanced accuracy equals macro recall here because it averages recall across the same species. MCC is the multiclass Matthews correlation coefficient. Macro one-vs-rest (OvR) ROC-AUC averages the class-versus-rest ranking scores, and macro AP averages per-species average precision. The Original models show why both types of measures matter. Their Macro OvR ROC-AUC exceeds 0.96 on both datasets, while their top-1 Macro F1 is 0.1656 on Min5 and 0.2609 on Min10. [Full-precision held-out scores][test] · [Metric comparison][metric-figure]

On the observed splits, KDE improved held-out Macro F1 over Original by **53.4 percentage points on Min5** and **48.8 points on Min10**. Its margin over SMOTE was **2.4** and **2.1 points**, respectively. SMOTE and KDE used equal final training counts within each threshold and the same selected classifier settings. The Original fits had fewer optimizer updates per epoch because they used fewer examples at the same batch size. The measured Original-to-oversampling differences therefore reflect the complete training protocols, including the changed class distribution and number of updates. All reported differences are point estimates from one split per threshold. [Held-out results][test] · [Training counts and sampling audit][sampling]

## 6. GPU inference and runtime

The profiler selected 128 Min5 training sequences with a seeded draw and reused them in the same order across GPU batch sizes 1, 2, 4, 8 and 16. The sample’s median barcode length was 1,347.5 bases, close to 1,345 bases in the Min5 training partition. All profiled barcodes fit in one token window. Each batch size ran three warm-up groups and three timed repetitions. The timed interval included host-to-device transfer, frozen encoder inference, pooling, device-to-host transfer and embedding assembly. Tokenization and input preparation took place before timing. [Profiling sample][gpu-sample] · [Length comparison][gpu-lengths] · [Individual measurements][gpu-reps]

| GPU batch size | Recorded / valid | Time per 128 sequences, s | Sequences/s | Speedup | Peak allocated VRAM, MiB | Mean power, W | Energy, J/sequence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 / 3 | 1.944 ± 0.066 | 65.89 ± 2.24 | 1.00× | 529.55 | 48.56 | 2.200 ± 0.143 |
| 2 | 3 / 3 | 1.192 ± 0.040 | 107.46 ± 3.67 | 1.63× | 566.60 | 61.18 | 1.467 ± 0.096 |
| 4 | 3 / 3 | 0.883 ± 0.031 | 145.07 ± 5.03 | 2.20× | 639.29 | 75.04 | 1.093 ± 0.073 |
| 8 | 3 / 0 | — | — | — | — | — | — |
| 16 | 3 / 0 | — | — | — | — | — | — |

Reported measurements use the valid repetitions, with sample standard deviations where shown. Speedup divides mean elapsed time at GPU batch size 1 by the mean at each eligible size. Batch sizes 8 and 16 failed the elementwise comparison with batch size 1 under float16 tolerances of `atol=0.003` and `rtol=0.005`. The per-repetition CSV retains those measurements with their failure status. [Aggregate GPU results][gpu] · [Individual measurements][gpu-reps] · [Selection record][gpu-selection]

Batch size 4 averaged higher device power than batch size 1 and used **50.3% less energy per sequence** because it completed the workload faster. The energy figures use NVML’s cumulative device-energy counter. They cover the benchmark GPU and may include other device activity. The throughput and energy estimates apply to this input-length distribution, hardware, driver and precision. Peak allocated VRAM measures PyTorch allocations. [Power telemetry][gpu-power] · [NVIDIA NVML reference](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)

For full extraction, batch size 4 processed Min5 in **27.64 s** and Min10 in **18.57 s**, excluding tokenization. Peak allocated VRAM was **685.11 MiB** and **685.59 MiB**, respectively. The six searches took **394.55 s** in total, including fold resampling and validation, and the six final MLP fits took **9.52 s** in total, with final resampling timed separately. These are component timings from the original fits and extraction. The later verification pass reused the saved embeddings and classifier outputs. [Embedding timings][embedding-time] · [Classifier timings][test]

## 7. Relationship to the classical benchmarks

| Benchmark | Input representation | Selection and evaluation on the repository’s 80/20 workflow |
| --- | --- | --- |
| DNABERT-S + MLP | 768 frozen sequence-embedding features | Select hyperparameters and epochs within the 80% training partition. Use four inner folds for Min5 and five for Min10. |
| Random Forest | 256 normalized tetranucleotide frequencies | Select forest hyperparameters in the training partition using five-fold successive halving. Score the separate 20% holdout. |
| Naive Bayes | 256 normalized tetranucleotide frequencies with model-specific scaling | Fit on the current 80% partition using parameters selected historically on the full datasets. Use four or five folds for fixed-parameter CV. |
| XGBoost | 256 normalized tetranucleotide frequencies | Fit on the current 80% partition using parameters selected historically on the full datasets. Use four or five folds for fixed-parameter CV. |

The workflows share the nominal species-stratified split, seed and capped sampling design. The historical full-dataset searches for Naive Bayes and XGBoost included rows that are now in the 20% holdout. That selection history matters for cross-model comparisons even when final prediction rows align. The representation also changes how sampling operates. Classical KDE procedures constrain synthetic frequency vectors, while DNABERT-S uses signed embedding coordinates. [Random Forest methods][rf] · [Naive Bayes methods][nb] · [XGBoost methods][xgb]

For a paired analysis, match the dataset threshold and ordered fingerprint first. Join by `Sample_ID` and verify the original row index and true species before comparing the paired predictions. The six DNABERT-S results measure closed-set classification on a single split of the curated data at each threshold. Sequence relatedness across partitions and overlap with the encoder’s pretraining corpus remain unresolved. [Dataset manifest][manifest] · [Example prediction file][pred-example]

## 8. Figures and reproducibility

| Figure | Report caption |
| --- | --- |
| [Macro F1 comparison][f1-figure] | Macro F1 for Original, SMOTE and KDE at both thresholds. The left panel shows the selected inner CV mean and sample standard deviation. The right panel shows final held-out point estimates. |
| [Training class distributions][class-figure] | Original and post-sampling fitting counts by species, ranked by original abundance. The dotted reference marks the 30-row cap target. |
| [Inner CV loss curves][loss-figure] | Mean training and validation cross-entropy for the selected candidate at each threshold and sampling condition. Bands show sample standard deviations across inner folds. |
| [Min5][cm5] and [Min10 confusion matrices][cm10] | Held-out confusion matrices normalized within each true species. The companion count exports preserve all classes. |
| [Min5][roc5] and [Min10 ROC and precision–recall][roc10] | Held-out macro OvR ROC and micro-averaged precision–recall curves. The table in Section 5 reports macro AP. |
| [GPU throughput][gpu-throughput] and [energy per sequence][gpu-energy] | Encoder inference throughput and GPU-device energy per sequence on a fixed 128-sequence sample. Error bars show sample standard deviations for configurations that passed the embedding consistency check. |

The verified run used Windows 11, an RTX 4070 Laptop GPU with 8,187.5 MiB VRAM, NVIDIA driver 591.86, CUDA 12.6, Python 3.14.5, PyTorch 2.10.0+cu126 and Transformers 4.57.6. A subsequent pass verified and reused all 25 embedding blocks and all six completed experiment bundles. The notebook configuration, package pins and cache rules are in the run metadata and implementation methods. Each experiment bundle contains classifier weights, training parameters, predictions, ordered probabilities and an artifact checksum manifest. [Hardware and packages][hardware] · [Run configuration][config] · [Example experiment bundle][example] · [Implementation methods][methods]

[notebook]: dnabert_s_benchmark.ipynb
[methods]: DNABERT_S_BENCHMARK_METHODS.md
[data]: ../../data_extraction/DATA_EXTRACTION_METHODS.md
[rf]: ../../Classical_Benchmark/Random_Forest/RANDOM_FOREST_BENCHMARK_METHODS.md
[nb]: ../../Classical_Benchmark/Naive_Bayes/NAIVE_BAYES_BENCHMARK_METHODS.md
[xgb]: ../../Classical_Benchmark/XGBoost/XGBOOST_BENCHMARK_METHODS.md
[manifest]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_dataset_manifest.csv
[config]: outputs/benchmark/71550d4f1e6d5803/training_configuration.json
[hardware]: outputs/benchmark/71550d4f1e6d5803/hardware.json
[encoder]: outputs/benchmark/71550d4f1e6d5803/encoder_metadata.json
[split5]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_threshold5_split_indices.csv
[split10]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_threshold10_split_indices.csv
[labels5]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_threshold5_class_labels.csv
[labels10]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_threshold10_class_labels.csv
[length5]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_min5_sequence_lengths.csv
[length10]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_min10_sequence_lengths.csv
[sampling]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_training_class_distributions.csv
[best]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_best_hyperparameters.csv
[tuning]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_cv_tuning_results.csv
[cv]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_cv_selected_results.csv
[folds]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_cv_fold_metrics.csv
[test]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_final_tuned_results.csv
[embedding-time]: outputs/benchmark/71550d4f1e6d5803/dnabert_s_embedding_runtime.csv
[example]: outputs/benchmark/71550d4f1e6d5803/experiments/Threshold5_KDE/
[pred-example]: outputs/benchmark/71550d4f1e6d5803/experiments/Threshold5_KDE/heldout_predictions.csv
[gpu-selection]: outputs/benchmark/71550d4f1e6d5803/gpu_profiling/selected_configuration.json
[gpu]: outputs/benchmark/71550d4f1e6d5803/gpu_profiling/20261201T175012628671Z/gpu_parallel_benchmark_results.csv
[gpu-reps]: outputs/benchmark/71550d4f1e6d5803/gpu_profiling/20261201T175012628671Z/gpu_parallel_benchmark_repetitions.csv
[gpu-power]: outputs/benchmark/71550d4f1e6d5803/gpu_profiling/20261201T175012628671Z/gpu_power_telemetry.csv
[gpu-sample]: outputs/benchmark/71550d4f1e6d5803/gpu_profiling/20261201T175012628671Z/profile_sample.csv
[gpu-lengths]: outputs/benchmark/71550d4f1e6d5803/gpu_profiling/20261201T175012628671Z/profile_length_summary.csv
[gpu-throughput]: outputs/benchmark/71550d4f1e6d5803/gpu_profiling/20261201T175012628671Z/throughput.pdf
[gpu-energy]: outputs/benchmark/71550d4f1e6d5803/gpu_profiling/20261201T175012628671Z/energy_per_sequence.pdf
[f1-figure]: outputs/benchmark/71550d4f1e6d5803/figures/macro_f1.pdf
[metric-figure]: outputs/benchmark/71550d4f1e6d5803/figures/heldout_metric_comparison.pdf
[class-figure]: outputs/benchmark/71550d4f1e6d5803/figures/training_class_distributions.pdf
[loss-figure]: outputs/benchmark/71550d4f1e6d5803/figures/inner_cv_loss_curves.pdf
[cm5]: outputs/benchmark/71550d4f1e6d5803/figures/min5_confusion.pdf
[cm10]: outputs/benchmark/71550d4f1e6d5803/figures/min10_confusion.pdf
[roc5]: outputs/benchmark/71550d4f1e6d5803/figures/min5_roc_and_pr.pdf
[roc10]: outputs/benchmark/71550d4f1e6d5803/figures/min10_roc_and_pr.pdf
