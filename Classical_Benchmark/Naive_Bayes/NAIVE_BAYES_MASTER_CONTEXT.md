# Naive Bayes Classical Benchmark — Master Context Document (Verified)

> **Document Type:** Compact Research-Context Reference  
> **Sources:** [Naive Bayes notebook](nb_benchmark.ipynb), [benchmark methods](NAIVE_BAYES_BENCHMARK_METHODS.md), and [current benchmark exports](nb_heldout_results/).

---

## 1. Experiment Identity
- **Notebook File:** `Classical_Benchmark/Naive_Bayes/nb_benchmark.ipynb`
- **Benchmark Role:** Generative probabilistic baseline within a classical ML benchmark suite (parallel to XGBoost and Random Forest).
- **Experimental Design:** Two species-frequency thresholds with three sampling treatments each. The notebook preserves the original full-dataset tuning and appends a fixed-parameter 80/20 benchmark.

---

## 2. Dataset
- **Files Ingested:** `merged_min5.csv` (Exp 1–3) and `merged_min10.csv` (Exp 4–6).
- **Observation Counts ($N$):** 3,665 sequences (Threshold 5); 2,482 sequences (Threshold 10).
- **Columns Utilized:** `Sequence` supplies the input and `Species` supplies the label. Exports retain `Accession` when present.
- **Filtering in Notebook:** None. Pre-filtering thresholds (minimum 5 vs. 10 occurrences per species) were applied upstream.
- **Provenance:** Upstream repository metadata links these files to merged NCBI GenBank, BOLD Systems, and French Diat.barcode records (primarily *rbcL* and *SSU*/18S markers). The current section checks the SHA-256 fingerprint of ordered species and sequence records against the Random Forest inputs. [Upstream dataset documentation](../../data_extraction/genbank_bold_french/README.md)

---

## 3. Prediction Task
- **Objective:** Supervised multiclass genomic sequence classification at the species level.
- **Target Variable:** Column `'Species'`, mapped to integer targets $y \in [0, C-1]$ via `sklearn.preprocessing.LabelEncoder`.
- **Class Cardinality ($C$):** 279 unique species (Threshold 5); 97 unique species (Threshold 10).

---

## 4. Features
- **Representation:** Canonical tetranucleotide ($k=4$) relative frequency encoding over alphabet $\{A, T, G, C\}$.
- **Dimensionality ($D$):** Exactly $4^4 = 256$ continuous features (`float64`).
- **Vocabulary Ordering:** Determined by `itertools.product('ATGC', repeat=4)` (`AAAA`, `AAAT`, `AAAG`, `AAAC`, ..., `CCCC`).
- **Extraction Protocol:** Step size 1 sliding window across sequence length $L$ ($L - 4 + 1$ total windows). Non-canonical IUPAC codes (`N`, `R`, `Y`, etc.) produce no tally.
- **Normalization Formula:** Row-wise relative frequency division:
  $$X_{i,j} = \frac{\text{count}(\text{kmer}_j)}{\text{len}(seq_i) - 4 + 1}, \quad \text{yielding } X_{i,j} \in [0.0, 1.0] \text{ and } \sum_{j=1}^{256} X_{i,j} \le 1.0$$
- **Feature Selection:** None. All 256 features are retained.

---

## 5. Preprocessing
1. **Case Normalization:** `seq.upper()` applied before sliding window extraction.
2. **Feature Extraction:** Stateless tetranucleotide counting and relative frequency normalization (`encode_sequences`).
3. **Label Encoding:** `LabelEncoder().fit_transform(df['Species'])` mapping species strings to integers $[0, C-1]$.
4. **Conditional Feature Scaling:**
   - **`GaussianNB`:** Operates directly on raw relative frequencies (no scaling).
   - **`MultinomialNB`:** Column-wise `sklearn.preprocessing.MinMaxScaler()`. Fitted on each training fold or the final training partition after sampling, then applied to the corresponding validation or test features.

---

## 6. Class Distribution
- **Class Counts ($C$):** 279 unique species in Threshold 5; 97 unique species in Threshold 10.
- **Mean Observations per Class:** $\approx 13.14$ (Threshold 5); $\approx 25.59$ (Threshold 10).
- **Distribution Characteristics (External Context):** Upstream analysis confirms the majority class has 228 sequences, with minimum class sizes of 5 (T5) and 10 (T10), yielding imbalance ratios of $45.6 : 1$ and $22.8 : 1$.

---

## 7. Class Imbalance Handling

- **Original** preserves the empirical training distribution.
- **Current SMOTE** targets 30 for classes with 2–29 samples. It sets `k_neighbors` to the smaller of five and the smallest eligible class count minus one.
- **Current KDE** targets 30 for eligible classes. It fits class-specific PCA and multivariate Gaussian KDE with Silverman bandwidth, then inverse-transforms samples, clips negatives, and normalizes synthetic rows. Classes with fewer than three samples, constant features, or a failed fit are skipped.
- **Placement** is after the split, on the training fold during CV and the full 80% training partition for the final fit. Both current samplers preserve counts for classes already at or above 30.
- **Historical oversampling** targeted the majority count in each training fold using 1-neighbor SMOTE and independent univariate KDE with Scott bandwidth.

---

## 8. Train/Test Methodology

Each dataset uses one species-stratified split (`test_size=0.20`, `random_state=42`) in original CSV order. The row indices match Random Forest and are shared by Original, SMOTE, and KDE.

| Dataset | Training rows | Test rows | Species |
|---|---:|---:|---:|
| Min5 | 2,932 | 733 | 279 |
| Min10 | 1,985 | 497 | 97 |

The final fit uses the entire 80% training portion and scores the original 20% test portion. Exports record original row position, split order, a stable content-derived sample ID, optional accession, and CV validation-fold membership for training rows. [Min5 split](nb_heldout_results/nb_threshold5_split_indices.csv) · [Min10 split](nb_heldout_results/nb_threshold10_split_indices.csv)

---

## 9. Cross-Validation

The 80% training partition uses shuffled stratified CV at seed 42. Min5 uses four folds because its smallest training class has four samples. Min10 uses five folds. A fresh model and any scaler are fitted on each training fold, and the validation fold retains its original sample distribution. The historical search used five-fold CV over the entire dataset.

---

## 10. Hyperparameter Tuning

The historical search evaluated 15 configurations per experiment (seven `GaussianNB` and eight `MultinomialNB`). The winner maximized mean CV Macro F1. The current benchmark reuses the six winners from the saved tuning CSVs at revision `b38dc21` without another search. [Reused configurations](nb_heldout_results/nb_reused_hyperparameters.csv)

---

## 11. Naive Bayes Algorithm
- **Implementations:** `sklearn.naive_bayes.GaussianNB` and `sklearn.naive_bayes.MultinomialNB`.
- **Core Assumption:** Conditional feature independence given class:
  $$P(X_1, \dots, X_{256} \mid Y = c) = \prod_{j=1}^{256} P(X_j \mid Y = c)$$
- **`GaussianNB` Formulation:** Continuous univariate Gaussian densities $X_j \mid Y=c \sim \mathcal{N}(\mu_{cj}, \sigma_{cj}^2)$ with variance smoothing:
  $$\sigma_{cj}^2 \leftarrow \sigma_{cj}^2 + \text{var\_smoothing} \cdot \max_{j}(\sigma^2)$$
- **`MultinomialNB` Formulation:** Multinomial event likelihood with additive Laplace/Lidstone smoothing $\alpha$:
  $$\hat{\theta}_{cj} = \frac{N_{cj} + \alpha}{N_c + 256 \alpha}$$

---

## 12. Model Parameters
- **`GaussianNB` Grid:** `var_smoothing` $\in [10^{-9}, 10^{-8}, 10^{-7}, 10^{-6}, 10^{-5}, 10^{-4}, 10^{-3}]$ (scikit-learn default: $10^{-9}$). Fixed: `priors=None`.
- **`MultinomialNB` Grid:** `alpha` $\in [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]$ (scikit-learn default: $1.0$). Fixed: `fit_prior=True`.
- **Reused configurations and their historical full-dataset CV scores:**
  - **Exp 1 (T5 Original):** `MultinomialNB`, `alpha = 0.01` (Macro F1: `0.8046`, Acc: `0.8693`, BalAcc: `0.8194`, MCC: `0.8677`, ROC AUC: `0.9954`)
  - **Exp 2 (T5 SMOTE):** `MultinomialNB`, `alpha = 0.1` (Macro F1: `0.8135`, Acc: `0.8568`, BalAcc: `0.8458`, MCC: `0.8552`, ROC AUC: `0.9942`)
  - **Exp 3 (T5 KDE):** `MultinomialNB`, `alpha = 0.1` (Macro F1: `0.8271`, Acc: `0.8619`, BalAcc: `0.8586`, MCC: `0.8605`, ROC AUC: `0.9949`)
  - **Exp 4 (T10 Original):** `GaussianNB`, `var_smoothing = 0.001` (Macro F1: `0.8801`, Acc: `0.9037`, BalAcc: `0.8836`, MCC: `0.9015`, ROC AUC: `0.9847`)
  - **Exp 5 (T10 SMOTE):** `GaussianNB`, `var_smoothing = 0.001` (Macro F1: `0.8727`, Acc: `0.9009`, BalAcc: `0.8700`, MCC: `0.8985`, ROC AUC: `0.9805`)
  - **Exp 6 (T10 KDE):** `GaussianNB`, `var_smoothing = 0.001` (Macro F1: `0.8849`, Acc: `0.9037`, BalAcc: `0.8929`, MCC: `0.9015`, ROC AUC: `0.9889`)

---

## 13. Evaluation Metrics
The historical tuning, fixed-parameter CV, and final 20% test evaluation report the same seven metrics.
1. **Accuracy:** `accuracy_score(y_true, y_pred)`
2. **Precision (Macro):** `precision_score(..., average='macro', zero_division=0)`
3. **Recall (Macro):** `recall_score(..., average='macro', zero_division=0)`
4. **F1-Score (Macro):** `f1_score(..., average='macro', zero_division=0)`
5. **Balanced Accuracy:** `balanced_accuracy_score(y_true, y_pred)`
6. **Matthews Correlation Coefficient (MCC):** `matthews_corrcoef(y_true, y_pred)`
7. **ROC AUC:** `roc_auc_score(..., multi_class='ovr', average='macro', labels=classes)` using probabilities aligned to the dataset’s species index.

---

## 14. Statistical Reporting

The current CV exports include 27 validation-fold records and per-experiment means and population standard deviations for all seven metrics. The final test scores are based on predictions from the complete 80% fit. Historical candidate CSVs contain mean scores across the five tuning folds. [Training CV summary](nb_heldout_results/nb_cv_results.csv) · [Fold metrics](nb_heldout_results/nb_cv_fold_metrics.csv) · [Held-out scores](nb_heldout_results/nb_final_heldout_results.csv)

---

## 15. Figures and Tables

The notebook displays 17 figures inline and exports 300 DPI PNGs. The held-out test outputs support performance comparisons, six confusion matrices, and multiclass ROC and precision–recall curves. Training class distributions, fitting times, and the separately labelled CV Macro F1 figure describe the training portion. CSVs also record class label mappings, predictions, probabilities, split indices, and reused hyperparameters. [Output directory](nb_heldout_results/) · [Figures](nb_heldout_results/plots/)

The original tuning saved candidate-level CSVs. Its summary cell has a saved `NameError`. The appended section has its own setup and outputs.

---

## 16. Reproducibility Parameters

Restart the kernel and run the appended **Naive Bayes 80/20 held-out benchmark** section in order. Use the original merged CSVs beside either benchmark notebook or set `NB_BENCHMARK_DATA_DIR` to their directory. The setup can also find the local dataset mirror when present. The split, shuffled CV, and resamplers use seed 42. The exported run used Python 3.13.14 and limited numerical thread pools to one during training. Later runs write separate exports. [Dataset manifest and package versions](nb_heldout_results/nb_dataset_manifest.csv)

---

## 17. Methodological Considerations

1. **Historical selection** used the entire dataset, including the rows now in the test partition. The 20% test split is held out from the current model fitting and preprocessing, and its scores remain affected by the historical selection design.
2. **Sampling changed** from majority-count balancing with 1-neighbor SMOTE or independent feature-wise KDE to capped Random Forest resampling. The historical configurations carry over to the new sampler settings.
3. **Feature scaling** for `MultinomialNB` changes the weights of the original relative frequencies. `GaussianNB` receives the unscaled features.
4. **Selection range** for `GaussianNB` ended at `var_smoothing=0.001`, its best tested value in the six historical experiments.

---

## 18. Current and historical results

KDE had the highest held-out Macro F1 at each threshold, at 0.8239 for Min5 and 0.8789 for Min10. Original had the highest training CV mean Macro F1 at Min10 (0.8705). [Held-out scores](nb_heldout_results/nb_final_heldout_results.csv) · [Training CV scores](nb_heldout_results/nb_cv_results.csv)

Historical full-dataset tuning recorded the following results.
- `MultinomialNB` outperformed `GaussianNB` in all Threshold 5 conditions (highest F1: `0.8271` with KDE).
- `GaussianNB` achieved the highest Macro F1 in all Threshold 10 conditions (highest F1: `0.8849` with KDE).
- Oversampling improved Macro F1 under Threshold 5 (Original `0.8046` $\rightarrow$ SMOTE `0.8135` $\rightarrow$ KDE `0.8271`).
- Oversampling produced negligible/negative effects under Threshold 10 (Original `0.8801` $\rightarrow$ SMOTE `0.8727` $\rightarrow$ KDE `0.8849`).
- Historical Min5 Original Macro F1 fell from `0.8046` at $\alpha=0.01$ to `0.5340` at $\alpha=1.0$.

---

## 19. Interpretation of historical model-family results
- **Architecture Inversion Across Imbalance Regimes:** Under high class cardinality and extreme sample sparsity ($C=279$, $\sim 4$ train samples/class in T5), Gaussian continuous variance estimation collapses; regularized Multinomial log-linear classification is superior. When sample abundance reaches $\ge 10$ sequences per class ($C=97$ in T10), Gaussian parameter estimation stabilizes, and large variance smoothing (`var_smoothing = 0.001`) acts as effective regularization that boosts unweighted minority-class recall.
- **Pseudo-Count Sensitivity:** Because sequence length normalization compresses relative frequencies to small values ($\ll 1.0$), setting $\alpha \ge 1.0$ overwhelms empirical evidence with uniform pseudocounts. Small smoothing ($\alpha \le 0.1$) is necessary to preserve the biological signal.

---

## 20. Reporting Comparisons

Use the 20% test CSV for Naive Bayes held-out scores and the training CV CSV for fold means and standard deviations. Attribute comparisons between both Naive Bayes model families to historical tuning. The held-out runs reuse one model family per condition. Random Forest shares the held-out row indices and metric definitions, with differences in feature normalization and historical model-selection exposure. [Paper context and manuscript-ready methods](NAIVE_BAYES_PAPER_CONTEXT.md)
