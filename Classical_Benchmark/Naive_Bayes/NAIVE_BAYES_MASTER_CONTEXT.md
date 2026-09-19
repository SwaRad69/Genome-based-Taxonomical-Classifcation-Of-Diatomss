# Naive Bayes Classical Benchmark — Master Context Document (Verified)

> **Document Type:** Compact Research-Context Reference  
> **Source Artifact:** `Classical_Benchmark/Naive_Bayes/nb_benchmark.ipynb`  
> **Integrity Standard:** 100% verified against notebook code and outputs. External provenance and scientific interpretations are strictly segregated and explicitly labeled.

---

## 1. Experiment Identity
- **Notebook File:** `Classical_Benchmark/Naive_Bayes/nb_benchmark.ipynb`
- **Benchmark Role:** Generative probabilistic baseline within a classical ML benchmark suite (parallel to XGBoost and Random Forest).
- **Experimental Design:** Fully crossed $2 \times 3$ factorial design (2 taxonomic frequency thresholds $\times$ 3 class-balancing treatments = 6 experiments).

---

## 2. Dataset
- **Files Ingested:** `merged_min5.csv` (Exp 1–3) and `merged_min10.csv` (Exp 4–6).
- **Observation Counts ($N$):** 3,665 sequences (Threshold 5); 2,482 sequences (Threshold 10).
- **Columns Utilized:** `'Sequence'` (raw nucleotide characters) and `'Species'` (taxonomic labels).
- **Filtering in Notebook:** None. Pre-filtering thresholds (minimum 5 vs. 10 occurrences per species) were applied upstream.
- **Provenance Note (External Context):** The notebook contains no provenance documentation. Upstream repository metadata indicates these files unite NCBI GenBank, BOLD Systems, and French Diat.barcode diatom records (primarily *rbcL* and *SSU*/18S markers).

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
   - **`MultinomialNB`:** Column-wise `sklearn.preprocessing.MinMaxScaler()`. Fitted strictly on training folds (`X_tr`) and applied to validation folds (`X_val`).

---

## 6. Class Distribution
- **Class Counts ($C$):** 279 unique species in Threshold 5; 97 unique species in Threshold 10.
- **Mean Observations per Class:** $\approx 13.14$ (Threshold 5); $\approx 25.59$ (Threshold 10).
- **Distribution Characteristics (External Context):** Upstream analysis confirms the majority class has 228 sequences, with minimum class sizes of 5 (T5) and 10 (T10), yielding imbalance ratios of $45.6 : 1$ and $22.8 : 1$.

---

## 7. Class Imbalance Handling
- **Evaluated Treatments:**
  1. `original`: Native training fold class distribution.
  2. `smote`: `imblearn.over_sampling.SMOTE(k_neighbors=1, random_state=42)`. Neighborhood parameter is derived via `max(1, min(1, min_samples - 1))`, which evaluates to $k=1$ across all folds.
  3. `kde`: Custom feature-wise 1D Gaussian KDE (`scipy.stats.gaussian_kde`, bandwidth rule `scott`, random seed `RandomState(42)`). Features are sampled independently per column; synthetic values are clipped to $[0.0, 1.0]$. Classes with $<2$ training samples are tiled via `np.tile`. No PCA; no row-wise sum-to-one re-normalization.
- **Pipeline Placement:** Resampling occurs strictly inside each cross-validation training partition (`X_tr, y_tr`). Validation folds (`X_val, y_val`) are never resampled.
- **Target Abundance:** Minority classes are expanded to match the majority class count of that specific training partition ($N_{tr\_max} \approx 182–183$).
- **Execution Structure:** Resampling is re-executed inside the inner fold loop for every candidate configuration (15 candidates $\times$ 5 folds = 75 resampling operations per experiment).

---

## 8. Train/Test Methodology
- **Holdout Partition:** None. No independent held-out test split is reserved.
- **Evaluation Partition:** Performance is measured exclusively on cross-validation validation folds.

---

## 9. Cross-Validation
- **Strategy:** 5-fold Stratified Cross-Validation (`sklearn.model_selection.StratifiedKFold`).
- **Parameters:** `n_splits = 5`, `shuffle = True`, `random_state = 42`.
- **Repetitions:** Single run (no repeated CV).

---

## 10. Hyperparameter Tuning
- **Search Strategy:** Exhaustive grid search over 15 candidate configurations per experiment (7 for `GaussianNB`, 8 for `MultinomialNB`).
- **Loop Architecture:** Outer candidate loop, inner 5-fold CV loop.
- **Scoring Objective:** Unweighted Macro F1-score (`f1_macro`).
- **Selection Decision:** Candidate maximizing the 5-fold arithmetic mean Macro F1.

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
- **Winning Configurations Selected:**
  - **Exp 1 (T5 Original):** `MultinomialNB`, `alpha = 0.01` (Macro F1: `0.8046`, Acc: `0.8693`, BalAcc: `0.8194`, MCC: `0.8677`, ROC AUC: `0.9954`)
  - **Exp 2 (T5 SMOTE):** `MultinomialNB`, `alpha = 0.1` (Macro F1: `0.8135`, Acc: `0.8568`, BalAcc: `0.8458`, MCC: `0.8552`, ROC AUC: `0.9942`)
  - **Exp 3 (T5 KDE):** `MultinomialNB`, `alpha = 0.1` (Macro F1: `0.8271`, Acc: `0.8619`, BalAcc: `0.8586`, MCC: `0.8605`, ROC AUC: `0.9949`)
  - **Exp 4 (T10 Original):** `GaussianNB`, `var_smoothing = 0.001` (Macro F1: `0.8801`, Acc: `0.9037`, BalAcc: `0.8836`, MCC: `0.9015`, ROC AUC: `0.9847`)
  - **Exp 5 (T10 SMOTE):** `GaussianNB`, `var_smoothing = 0.001` (Macro F1: `0.8727`, Acc: `0.9009`, BalAcc: `0.8700`, MCC: `0.8985`, ROC AUC: `0.9805`)
  - **Exp 6 (T10 KDE):** `GaussianNB`, `var_smoothing = 0.001` (Macro F1: `0.8849`, Acc: `0.9037`, BalAcc: `0.8929`, MCC: `0.9015`, ROC AUC: `0.9889`)

---

## 13. Evaluation Metrics
Seven metrics calculated per validation fold via `compute_metrics`:
1. **Accuracy:** `accuracy_score(y_true, y_pred)`
2. **Precision (Macro):** `precision_score(..., average='macro', zero_division=0)`
3. **Recall (Macro):** `recall_score(..., average='macro', zero_division=0)`
4. **F1-Score (Macro):** `f1_score(..., average='macro', zero_division=0)`
5. **Balanced Accuracy:** `balanced_accuracy_score(y_true, y_pred)`
6. **Matthews Correlation Coefficient (MCC):** `matthews_corrcoef(y_true, y_pred)`
7. **ROC AUC:** `roc_auc_score(..., multi_class='ovr', average='macro', labels=classes)` using an aligned $(N_{val}, C)$ probability matrix.

---

## 14. Statistical Reporting
- **Aggregate Metric:** Arithmetic mean across the 5 validation folds (`np.nanmean`).
- **Omissions:** Fold-level standard deviations, standard errors, confidence intervals, and fold-by-fold results are not logged or exported.

---

## 15. Figures and Tables
- **Graphical Figures:** None generated (no confusion matrix plots, ROC curves, or PR curves).
- **Exported Candidate CSVs:** 6 per-experiment candidate tuning logs (`tuning_results_exp1_t5_original.csv` to `tuning_results_exp6_t10_kde.csv`), each containing 13 columns.
- **Execution Anomaly:** `summary_best_per_experiment.csv` (Cell 8) crashed with `NameError: name 'results_exp2' is not defined` because Cell 3 was executed after Cell 8.

---

## 16. Reproducibility Parameters
- **Runtime Environment:** Python 3.13.5 (`ipykernel`).
- **Key Libraries:** `scikit-learn`, `imbalanced-learn`, `scipy`, `numpy`, `pandas`.
- **Global Random State:** `RANDOM_STATE = 42` enforced across `StratifiedKFold`, `SMOTE`, and `kde_oversample`.
- **Global Warning Filter:** `warnings.filterwarnings('ignore')`.
- **Execution Dependency:** Cells 2 through 7 must execute prior to Cell 8.

---

## 17. Methodological Considerations (Audited)
1. **Selection Bias (Absence of Independent Test Set):** Hyperparameters were tuned on the validation folds of the same 5-fold CV used to report final benchmark performance.
2. **MinMaxScaler on MultinomialNB:** Rescaling relative frequencies column-wise alters feature proportions across sequences, deviating from formal multinomial likelihood assumptions.
3. **SMOTE $k=1$ Constraint:** Constraining SMOTE to 1-nearest-neighbor interpolation generates synthetic samples strictly along 1D chords between sample pairs in 256-dimensional space.
4. **Independent 1D Feature KDE:** Treating overlapping tetranucleotides as independent 1D distributions discards physical sequence covariance.
5. **Hyperparameter Boundary Saturation:** `GaussianNB` achieved its highest performance at the maximum evaluated parameter (`var_smoothing = 0.001`) in all 6 experiments; larger values were not tested.
6. **ROC AUC Numerical Instability:** Classes with only 1 sample per validation fold cause calculation failures in single folds; errors are caught via `try...except` and omitted via `np.nanmean`.

---

## 18. Confirmed Empirical Facts
- `MultinomialNB` outperformed `GaussianNB` in all Threshold 5 conditions (highest F1: `0.8271` with KDE).
- `GaussianNB` achieved the highest Macro F1 in all Threshold 10 conditions (highest F1: `0.8849` with KDE).
- Oversampling improved Macro F1 under Threshold 5 (Original `0.8046` $\rightarrow$ SMOTE `0.8135` $\rightarrow$ KDE `0.8271`).
- Oversampling produced negligible/negative effects under Threshold 10 (Original `0.8801` $\rightarrow$ SMOTE `0.8727` $\rightarrow$ KDE `0.8849`).
- Standard Laplace smoothing ($\alpha = 1.0$) causes catastrophic degradation on unsampled data (Exp 1 F1 drops from `0.8046` at $\alpha=0.01$ to `0.5340` at $\alpha=1.0$); optimal $\alpha \le 0.1$ is required.

---

## 19. Paper-Relevant Interpretation (Labeled Scientific Reasoning)
- **Architecture Inversion Across Imbalance Regimes:** Under high class cardinality and extreme sample sparsity ($C=279$, $\sim 4$ train samples/class in T5), Gaussian continuous variance estimation collapses; regularized Multinomial log-linear classification is superior. When sample abundance reaches $\ge 10$ sequences per class ($C=97$ in T10), Gaussian parameter estimation stabilizes, and large variance smoothing (`var_smoothing = 0.001`) acts as effective regularization that boosts unweighted minority-class recall.
- **Pseudo-Count Sensitivity:** Because sequence length normalization compresses relative frequencies to small values ($\ll 1.0$), setting $\alpha \ge 1.0$ overwhelms empirical evidence with uniform pseudocounts. Small smoothing ($\alpha \le 0.1$) is necessary to preserve the biological signal.

---

## 20. Prohibited Claims (MUST NOT Be Claimed in the Paper)
1. **DO NOT claim an independent holdout test set was used.** (Performance was evaluated strictly on cross-validation folds).
2. **DO NOT claim nested cross-validation was implemented.** (Tuning and evaluation shared the same 5 folds).
3. **DO NOT claim SMOTE used standard 5-nearest-neighbor interpolation.** (The implementation hardcoded $k=1$).
4. **DO NOT claim KDE modeled feature covariance or used PCA.** (Naive Bayes KDE evaluated 256 independent 1D distributions without PCA).
5. **DO NOT claim confusion matrices, ROC curves, PR curves, or standard deviations were generated.** (Only scalar 5-fold means were recorded).
6. **DO NOT claim `GaussianNB` reached an interior optimum for `var_smoothing`.** (It saturated at the upper boundary $10^{-3}$).
7. **DO NOT claim `MultinomialNB` operated on integer token counts.** (It operated on min-max scaled continuous relative frequencies).
