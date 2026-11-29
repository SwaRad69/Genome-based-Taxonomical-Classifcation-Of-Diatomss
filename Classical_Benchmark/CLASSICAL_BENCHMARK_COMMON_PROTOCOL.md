# Classical Machine-Learning Benchmark Protocol & Cross-Model Verification

> **Document Classification:** Overarching Classical Benchmark Methodological Specification  
> **Scope:** Common protocol extracted from cross-audit of classical benchmarks (`Naive_Bayes` and `XGBoost`), model-specific components, and pre-paper verification checklist.  
> **Integrity Standard:** Verified against benchmark notebook implementations, execution logs, and data extraction pipelines.

---

# Common Benchmark Protocol

The following ten components describe the original full-dataset cross-validation workflow covered by the Naive Bayes and XGBoost cross-audit. The current Naive Bayes evaluation reuses its historical winners and follows the Random Forest 80/20 row split and capped sampling. Its CV is restricted to the training partition. Historical selection used the full datasets, including the current test rows. [Current Naive Bayes methods and results](Naive_Bayes/NAIVE_BAYES_BENCHMARK_METHODS.md#current-8020-held-out-benchmark)

```
                          ┌─────────────────────────────────────────────────────────┐
                          │                   COMMON DATASET                        │
                          │   merged_min5.csv (T5)   │   merged_min10.csv (T10)     │
                          │   N = 3,665, C = 279     │   N = 2,482, C = 97          │
                          └────────────────────────────┬────────────────────────────┘
                                                       │
                                                       ▼
                          ┌─────────────────────────────────────────────────────────┐
                          │             COMMON FEATURE REPRESENTATION               │
                          │   256-D Canonical Tetranucleotide Relative Frequencies  │
                          │   - seq.upper() case normalization                      │
                          │   - Step-1 sliding window: total = len(seq) - 4 + 1     │
                          │   - Degenerate IUPAC characters produce no match        │
                          │   - Row L1 normalization: count / total <= 1.0          │
                          │   - Target LabelEncoder mapping Species to [0, C-1]     │
                          └────────────────────────────┬────────────────────────────┘
                                                       │
                                                       ▼
                          ┌─────────────────────────────────────────────────────────┐
                          │               CROSS-VALIDATION FRAMEWORK                │
                          │   Stratified 5-Fold CV (shuffle=True, random_state=42)  │
                          │   Zero external holdout test set (100% evaluated in CV) │
                          └────────────────────────────┬────────────────────────────┘
                                                       │
                                                       ▼
                          ┌─────────────────────────────────────────────────────────┐
                          │           IN-FOLD CLASS-IMBALANCE TREATMENTS            │
                          │   Applied STRICTLY to Training Folds (X_tr, y_tr)       │
                          │   1. Original (Unmodified natural distribution)         │
                          │   2. SMOTE (Synthetic Minority Over-sampling)           │
                          │   3. KDE (Kernel Density Estimation Over-sampling)      │
                          │   Minority classes equalized to majority count (~182)   │
                          │   Validation folds (X_val, y_val) remain untouched      │
                          └────────────────────────────┬────────────────────────────┘
                                                       │
                                                       ▼
                          ┌─────────────────────────────────────────────────────────┐
                          │            COMMON OPTIMIZATION & EVALUATION             │
                          │   - Optimization Target: Macro F1-score (f1_macro)      │
                          │   - Metrics: Acc, Prec_Macro, Rec_Macro, F1_Macro,      │
                          │              BalAcc, MCC, OvR ROC-AUC (aligned probas)  │
                          │   - Statistical Reporting: 5-Fold Validation Mean       │
                          └─────────────────────────────────────────────────────────┘
```

---

### 1. Dataset
* **Source Files:** Two standardized tabular datasets loaded from CSV:
  * `merged_min5.csv`: Threshold 5 dataset.
  * `merged_min10.csv`: Threshold 10 dataset.
* **Sample Sizes ($N$):**
  * Threshold 5: Exactly $N = 3,665$ genomic sequences.
  * Threshold 10: Exactly $N = 2,482$ genomic sequences.
* **Taxonomic Cardinality ($C$):**
  * Threshold 5: Exactly $C = 279$ unique diatom species.
  * Threshold 10: Exactly $C = 97$ unique diatom species.
* **Class Imbalance Profiles:**
  * Threshold 5: Class sizes range from $N_{min} = 5$ to $N_{max} = 228$ sequences (imbalance ratio $45.6 : 1$; mean $\approx 13.14$ sequences/class).
  * Threshold 10: Class sizes range from $N_{min} = 10$ to $N_{max} = 228$ sequences (imbalance ratio $22.8 : 1$; mean $\approx 25.59$ sequences/class).
* **Filtering Logic:** Species occurrence cutoffs ($\ge 5$ and $\ge 10$ occurrences) were enforced upstream during dataset preparation; no in-notebook row filtering is performed.
* **Provenance:** Consolidated multi-database extraction uniting NCBI GenBank, BOLD Systems, and the French Diat.barcode repository of diatom barcode marker sequences (primarily *rbcL* and *SSU*/18S regions).
* **Missing Data:** Input sequence and label columns are assumed complete; no missing-value imputation or row dropping is executed.

---

### 2. Target Definition
* **Prediction Task:** Supervised multiclass sequence classification at the species level.
* **Target Variable:** The categorical column `'Species'`.
* **Encoding Strategy:** Transformed into zero-indexed integer targets $y \in [0, C-1]$ using `sklearn.preprocessing.LabelEncoder`:
  * Threshold 5: Classes mapped to integers $0$ through $278$.
  * Threshold 10: Classes mapped to integers $0$ through $96$.

---

### 3. Feature Representation
* **Feature Identity:** Canonical tetranucleotide ($k=4$) relative frequency encoding over the standard four-letter DNA alphabet:
  $$\mathcal{A} = \{\text{'A'}, \text{'T'}, \text{'G'}, \text{'C'}\}$$
* **Dimensionality ($D$):** Exactly $4^4 = 256$ continuous features (`float64`).
* **Permutation Ordering:** Lexicographically ordered via Cartesian product:
  $$\text{itertools.product('ATGC', repeat=4)} \rightarrow (\text{'AAAA'}, \text{'AAAT'}, \text{'AAAG'}, \dots, \text{'CCCC'})$$
* **Extraction Protocol:**
  * Step size 1 sliding window across sequence length $L$, yielding $L - 4 + 1$ total possible windows.
  * Ambiguous or degenerate IUPAC nucleotide characters (e.g., `N`, `R`, `Y`, `W`, `S`, `M`, `K`) are tolerated during sequence traversal; any sliding window containing a degenerate character produces no match in the canonical vocabulary and is ignored.
* **Normalization Formula:** Row-wise relative frequency division:
  $$X_{i,j} = \frac{\text{count}(\text{kmer}_j)}{\text{len}(seq_i) - 4 + 1}$$
  yielding $X_{i,j} \in [0.0, 1.0]$ and $\sum_{j=1}^{256} X_{i,j} \le 1.0$ (strictly $< 1.0$ if non-canonical bases are present).
* **Feature Selection:** None. All 256 canonical tetranucleotides are retained across all models.

---

### 4. Common Preprocessing
* **Case Standardization:** Input DNA sequence strings are converted to uppercase (`seq.upper()`) prior to sliding window traversal.
* **Statelessness & Leakage Prevention:** Feature extraction and L1 frequency normalization are strictly row-wise and stateless, operating independently on each individual sequence without reference to global or fold statistics.
* **Order of Operations:**
  1. Sequence uppercase normalization.
  2. Sliding window 4-mer tallying.
  3. Row-wise L1 relative frequency division.
  4. Species string label encoding.

---

### 5. Class Imbalance Strategy
* **Experimental Factorial Design:** Fully crossed $2 \times 3$ factorial matrix comprising 6 independent benchmark conditions:
  * 2 Frequency Thresholds (Threshold 5 vs. Threshold 10)
  * 3 Class-Balancing Treatments:
    1. `Original`: Natural empirical training distribution preserved as-is.
    2. `SMOTE`: Synthetic Minority Over-sampling Technique (`imblearn.over_sampling.SMOTE`).
    3. `KDE`: Kernel Density Estimation generative oversampling.
* **Leakage-Free Sampling Placement:** All resampling (SMOTE and KDE) is executed **strictly within each cross-validation training fold partition** ($X_{\text{tr}}, y_{\text{tr}}$). Validation folds ($X_{\text{val}}, y_{\text{val}}$) are never resampled, preserving authentic class distributions for evaluation.
* **Target Abundance:** Minority classes ($N_c < N_{max}$) are expanded to match the majority class count of that specific training partition ($N_{\text{majority}} \approx 182–183$ sequences).

---

### 6. Cross-Validation Framework
* **Validation Scheme:** 5-Fold Stratified Cross-Validation (`sklearn.model_selection.StratifiedKFold`).
* **Splitting Parameters:** `n_splits = 5`, `shuffle = True`, `random_state = 42`.
* **Stratification Target:** Preserves empirical class proportions across all 5 folds to ensure minority species (e.g., classes with only 5 samples) have representative splits (typically 4 training and 1 validation sample per fold).
* **Holdout Partition:** No external held-out test split is reserved; 100% of available sequences are evaluated via cross-validation folds.
* **Repetition:** Single-run 5-fold cross-validation (no repeated CV).

---

### 7. Hyperparameter Optimization Framework
* **Optimization Target:** Unweighted Macro F1-score (`f1_macro`).
* **Validation Structure:** Hyperparameter candidate performance is evaluated across the 5 cross-validation folds.
* **Decision Rule:** The parameter configuration that maximizes the cross-validated Macro F1-score is selected as the winning model for that experimental condition.

---

### 8. Evaluation Framework
* **Metric Suite:** Seven classification metrics computed per validation fold via `compute_metrics`:
  1. **Accuracy:** Overall sample classification accuracy (`accuracy_score`).
  2. **Macro Precision:** Unweighted arithmetic mean of per-class precision (`precision_score(..., average='macro', zero_division=0)`).
  3. **Macro Recall:** Unweighted arithmetic mean of per-class sensitivity (`recall_score(..., average='macro', zero_division=0)`).
  4. **Macro F1-Score:** Unweighted mean of the per-species F1 scores (`f1_score(..., average='macro', zero_division=0)`).
  5. **Balanced Accuracy:** Arithmetic mean of recall across all classes (`balanced_accuracy_score`).
  6. **Matthews Correlation Coefficient (MCC):** Multiclass Pearson correlation across true and predicted indicator matrices (`matthews_corrcoef`).
  7. **ROC-AUC:** Macro-averaged One-vs-Rest ROC-AUC (`roc_auc_score(..., multi_class='ovr', average='macro')`).
* **Averaging Philosophy:** Strict unweighted macro-averaging across all $C$ species, ensuring equal evaluation penalty for rare-class misclassification.
* **Probability Alignment:** Validation fold predicted probabilities are mapped into a full $(N_{\text{val}}, C)$ matrix matching the global class index space before evaluating multiclass ROC-AUC.

---

### 9. Statistical Reporting
* **Primary Reporting Form:** Unweighted arithmetic mean across the 5 validation folds (`np.nanmean`).
* **Factorial Reporting Structure:** Metrics tabulated across the 6 benchmark conditions (Exp 1 through Exp 6), tracking Threshold (5 vs. 10) and Sampling Treatment (Original vs. SMOTE vs. KDE).

---

### 10. Reproducibility Requirements
* **Runtime Environment:** Python 3.13.x on 64-bit architecture.
* **Deterministic Seeds:** Fixed global random seed `random_state = 42` enforced across cross-validation partitioning, SMOTE, PCA, and model initialization.
* **Core Libraries:** `scikit-learn`, `imbalanced-learn`, `scipy`, `numpy`, `pandas`.
* **Input Integrity:** Standardized file paths `merged_min5.csv` and `merged_min10.csv` in the local working directory.

---

# Model-Specific Components

The following sections isolate the architectural and implementation details unique to each model family.

---

## Naive Bayes

The details below describe the original tuning workflow. The appended 80/20 benchmark uses adaptive SMOTE or PCA-based multivariate KDE with a target of 30 and exports separate test and training CV results, fold metrics, predictions, and figures. [Current Naive Bayes documentation](Naive_Bayes/NAIVE_BAYES_BENCHMARK_METHODS.md#current-8020-held-out-benchmark)

### 1. Model Implementations & Assumptions
* **Evaluated Algorithms:** `sklearn.naive_bayes.GaussianNB` and `sklearn.naive_bayes.MultinomialNB`.
* **Statistical Assumption:** Conditional feature independence given class:
  $$P(X_1, \dots, X_{256} \mid Y = c) = \prod_{j=1}^{256} P(X_j \mid Y = c)$$
* **`GaussianNB` Formulation:** Univariate normal densities with variance smoothing:
  $$\sigma_{cj}^2 \leftarrow \sigma_{cj}^2 + \text{var\_smoothing} \cdot \max_j(\sigma^2)$$
  Fixed parameter: `priors=None` (estimated from training fold empirical frequencies).
* **`MultinomialNB` Formulation:** Multinomial likelihood with additive Laplace/Lidstone smoothing:
  $$\hat{\theta}_{cj} = \frac{N_{cj} + \alpha}{N_c + 256\alpha}$$
  Fixed parameters: `fit_prior=True`, `class_prior=None`.

### 2. Model-Specific Preprocessing & Scaling
* **Conditional Min-Max Scaling:** Applied **only** to `MultinomialNB` via `sklearn.preprocessing.MinMaxScaler()`. The scaler is fitted strictly on the training fold (`X_tr`) and transforms both `X_tr` and `X_val`.
* **`GaussianNB` Scaling:** Omitted; operates directly on raw relative frequencies.

### 3. Hyperparameter Search Procedure
* **Search Strategy:** Deterministic exhaustive grid search over 15 discrete configurations (7 for `GaussianNB`, 8 for `MultinomialNB`).
* **`GaussianNB` Parameter Grid (7 values):**
  $$\text{var\_smoothing} \in [10^{-9}, 10^{-8}, 10^{-7}, 10^{-6}, 10^{-5}, 10^{-4}, 10^{-3}]$$
* **`MultinomialNB` Parameter Grid (8 values):**
  $$\alpha \in [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]$$
* **Training Resources:** Each candidate is trained on 100% of the training fold partition via closed-form sample moment estimation.

### 4. Specific Sampling Mechanics
* **SMOTE Neighborhood:** Parameterized via `max(1, min(1, min_samples - 1))`, which evaluates to a hardcoded $k_{\text{neighbors}} = 1$ across all folds, interpolating strictly along 1D chords between sample pairs.
* **KDE Over-sampling:** Custom feature-wise 1D Gaussian KDE (`scipy.stats.gaussian_kde`, bandwidth rule `scott`, seed `RandomState(42)`). Features are sampled independently per column without PCA and clipped to $[0.0, 1.0]$. No row-wise sum-to-one re-normalization is performed. Classes with $<2$ samples are replicated via `np.tile`.

### 5. Output Granularity
* **Exports:** 6 candidate evaluation logs (`tuning_results_exp*.csv`) containing all 15 candidate scores.
* **Omissions:** No fold-level standard deviations, confusion matrices, ROC/PR curves, or feature importance analyses are generated.

---

## XGBoost

### 1. Model Implementation & Tree Architecture
* **Algorithm:** `xgboost.XGBClassifier` (library version `3.4.0`).
* **Objective Function:** `objective='multi:softprob'` (multiclass logistic cross-entropy outputting class probability vectors).
* **Evaluation Metric:** `eval_metric='mlogloss'`.
* **Tree Method:** `tree_method='hist'` with discrete histogram binning (`max_bin=64`).
* **Hardware Acceleration:** GPU acceleration (`device='cuda'`) utilized during hyperparameter tuning; multicore CPU (`n_jobs=-1`) during final CV evaluation.

### 2. Model-Specific Preprocessing & Scaling
* **Feature Scaling:** None. Raw relative frequency features are ingested directly; tree split decisions are invariant to monotonic scaling.

### 3. Hyperparameter Search Procedure
* **Search Strategy:** Successive Halving (`sklearn.model_selection.HalvingRandomSearchCV`).
* **Candidate Budget:** 50 initial randomized candidates drawn from continuous/discrete distributions, iteratively halved (`factor=2`, `min_resources=100`) across 5–6 elimination rounds.
* **Search Space (9 dimensions):**
  * `n_estimators`: `randint(200, 600)`
  * `learning_rate`: `loguniform(0.03, 0.3)`
  * `max_depth`: `randint(3, 9)`
  * `min_child_weight`: `randint(1, 11)`
  * `gamma`: `uniform(0.0, 5.0)`
  * `subsample`: `uniform(0.5, 0.5)` $\rightarrow [0.5, 1.0]$
  * `colsample_bytree`: `uniform(0.5, 0.5)` $\rightarrow [0.5, 1.0]$
  * `reg_alpha`: `loguniform(0.001, 10.0)`
  * `reg_lambda`: `loguniform(0.001, 10.0)`
* **Early Stopping Regularization:** A 10% stratified sub-validation split is carved strictly from each training fold to monitor early stopping (`early_stopping_rounds=20` on `mlogloss`), reducing effective training data to 90% of the fold.

### 4. Specific Sampling Mechanics
* **SMOTE Neighborhood:** Parameterized via $\min(5, \min(N_c) - 1)$, adaptively setting $k_{\text{neighbors}} \in [1, 5]$. Classes with $N_c < 2$ are bypassed rather than interpolated.
* **KDE Over-sampling:** Formulated in PCA subspace to model covariance:
  1. PCA dimensionality reduction: $n_{\text{components}} = \min(N_c - 1, 50)$ retaining 95% variance.
  2. Multivariate Gaussian KDE fitted in PCA space (`bw_method='silverman'`).
  3. Synthetic samples resampled in PCA space (`seed=42`) and reconstructed via inverse PCA transform.
  4. Negative values clipped to zero ($\max(\hat{X}, 0)$).
  5. Row-wise L1 re-normalization: $\sum_{j=1}^{256} \hat{X}_{ij} = 1.0$.
  Classes with $<3$ samples are bypassed.

### 5. Output Granularity & Interpretability
* **Authoritative CV Tables:** `xgb_summary_all_experiments_cv_corrected.csv` (Phase 2 fold-level means) and `*_cv_metrics.json` (Phase 3 fold-level means $\pm$ standard deviations).
* **Pooled Out-of-Fold (OOF):** Held-out predictions concatenated across all 5 folds to evaluate global dataset metrics ($N=3665$ and $N=2482$).
* **Diagnostic Visuals:** Full Out-of-Fold multiclass confusion matrices, OvR ROC curves, Precision-Recall curves, and post-hoc confidence threshold sweeps (0.05–0.99).
* **Interpretability:** Native gain-based feature importances and TreeExplainer SHAP summary plots on 200 representative sequences.

---

# Items to Verify Across All Classical Models

Before drafting the final research paper, every additional classical machine-learning benchmark notebook (e.g., Random Forest, Support Vector Machines, Logistic Regression, $k$-Nearest Neighbors) must be audited against the following 15 methodological criteria:

### 1. Dataset & Row Alignment
- [ ] Do sister notebooks load `merged_min5.csv` and `merged_min10.csv` directly without secondary filtering?
- [ ] Are observation counts identical ($N = 3,665$ for Threshold 5; $N = 2,482$ for Threshold 10)?
- [ ] Are class counts identical ($C = 279$ and $C = 97$)?

### 2. Feature Representation & Normalization
- [ ] Is feature extraction strictly based on canonical tetranucleotides ($k=4$, $D=256$, $\{A,T,G,C\}$)?
- [ ] Does sliding window counting divide by $L - 4 + 1$?
- [ ] Are non-canonical IUPAC degenerate bases omitted from canonical counts?

### 3. Feature Scaling & Transformations
- [ ] What feature scaling is applied? (e.g., `StandardScaler`, `MinMaxScaler`, or unscaled).
- [ ] Is scaling fitted **strictly inside the training folds**, or was it fitted globally across the entire dataset (which would constitute data leakage)?
- [ ] Are distance-sensitive models (SVM, KNN, Logistic Regression) properly scaled?

### 4. SMOTE Parameterization & Neighborhood Topology
- [ ] Is $k_{\text{neighbors}}$ hardcoded to $1$ (as in historical Naive Bayes tuning), adaptive up to $5$ (like XGBoost), or default $k=5$?
- [ ] How are singleton classes ($N_c < 2$) handled? Are they bypassed or do they cause crashes?

### 5. KDE Over-sampling Architecture
- [ ] Which KDE implementation is used?
  - 1D independent feature-wise KDE without PCA (historical Naive Bayes tuning).
  - PCA-projected multivariate KDE with simplex row re-normalization (XGBoost style).
  - Another library or custom function.
- [ ] Are synthetic feature values constrained to sum to 1.0?

### 6. Target Resampling Abundance
- [ ] Are minority classes equalized to the majority class count ($N_{\text{majority}} \approx 182$), or are they sampled to an intermediate ratio?

### 7. Cross-Validation Splitting Integrity
- [ ] Is cross-validation instantiated as `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`?
- [ ] Does it operate on the exact same row indices across all notebooks?
- [ ] Is there an external held-out test split in any notebook?

### 8. Internal Training Partitioning & Early Stopping
- [ ] Does the model train on 100% of the training fold, or is an internal sub-split carved out (e.g., for early stopping or validation monitoring)?

### 9. Hyperparameter Search Strategy & Budget
- [ ] What optimization algorithm is used? (Exhaustive grid search, randomized search, successive halving, Bayesian optimization, or fixed defaults).
- [ ] How many candidate configurations are evaluated per experiment?
- [ ] Did any tuned parameter saturate at the search grid boundary (as `var_smoothing` did in Naive Bayes)?

### 10. Scoring Objective Consistency
- [ ] Is model selection strictly driven by unweighted Macro F1 (`scoring='f1_macro'`)?

### 11. Evaluation Metric Implementations
- [ ] Are metrics computed using the exact same `compute_metrics` function and parameter flags (`average='macro'`, `zero_division=0`, `multi_class='ovr'`)?
- [ ] Is the probability matrix aligned to global class dimensions before computing ROC-AUC?

### 12. Results Aggregation Level
- [ ] Does the notebook report:
  - 5-fold validation means ($\mu_{\text{fold}}$)?
  - 5-fold validation means with standard deviations ($\mu_{\text{fold}} \pm \sigma_{\text{fold}}$)?
  - Global pooled Out-of-Fold (OOF) metrics?
  - In-sample training evaluations (which must be discarded)?

### 13. Interpretability & Diagnostic Artifacts
- [ ] Are confusion matrices, ROC curves, PR curves, or feature importances generated?
- [ ] If feature importances are computed, what method is used (Gini impurity, permutation importance, SHAP)?

### 14. Random Seed Hygiene
- [ ] Is `random_state = 42` enforced consistently across CV splits, oversampling, and model estimators?

### 15. Notebook Execution Integrity & Summary Export Audit
- [ ] Did all cells execute successfully in chronological order without runtime errors or `NameError` exceptions?
- [ ] Do exported summary tables (`summary_best_per_experiment.csv`) contain valid cross-validation results rather than in-sample training evaluations?
