# XGBoost Classical Benchmark — Methods and Results

> **Document Classification:** Comprehensive Research-Context & Methodological Specification  
> **Source Artifact:** `classical_benchmark/XGBoost/XGBoost_Benchmark_Results.ipynb`  
> **Integrity Verification:** Directly verified against raw notebook code, markdown descriptions, execution streams, and cell outputs (Cells 1–60). No code or execution states in the notebook were modified.

---

## 1. Purpose of the Experiment

Based strictly on Markdown Cell 1 and Section 1 of the notebook, the purpose of this benchmark is to evaluate **XGBoost (Extreme Gradient Boosting)** for diatom species taxonomical classification from genomic sequences under severe class imbalance. 

Specifically, the experiment aims to:
1. Benchmark XGBoost against a 4-mer normalized frequency feature representation ($4^4 = 256$ features) across two class-frequency thresholds (minimum 5 vs. minimum 10 sequence occurrences per species).
2. Empirically compare three class-balancing / sampling strategies:
   - **Original** (unmodified, natural distribution),
   - **SMOTE** (Synthetic Minority Over-sampling Technique),
   - **KDE** (Kernel Density Estimation in PCA-reduced subspace).
3. Systematically optimize 9 core XGBoost hyperparameters per experimental condition via Successive Halving (`HalvingRandomSearchCV`).
4. Evaluate classification performance under a rigorous **Stratified 5-Fold Cross-Validation** protocol with internal-only oversampling and out-of-fold (OOF) aggregation to avoid optimistic generalization bias.
5. Provide baseline comparison tables directly aligned with sister benchmarks in the project (Naive Bayes and Random Forest).

---

## 2. Experimental Overview

The experiment implements a fully crossed $2 \times 3$ factorial design yielding 6 independent, non-interacting benchmark branches:
- **Threshold 5:** `Threshold5_Original`, `Threshold5_SMOTE`, `Threshold5_KDE`
- **Threshold 10:** `Threshold10_Original`, `Threshold10_SMOTE`, `Threshold10_KDE`

Each branch executes independently through four sequential phases:
1. **Feature Construction & Encoding:** Sequences are encoded into 256-dimensional tetranucleotide frequency vectors. Species strings are mapped to zero-indexed integer targets.
2. **Hyperparameter Tuning:** 50 randomized candidates per experiment are screened across 5-fold inner stratified cross-validation using Successive Halving (`factor=2`, `min_resources=100`, scoring by Macro F1). A custom scikit-learn wrapper (`SampledXGBoost`) confines oversampling strictly within the `fit()` call of training folds.
3. **Cross-Validation Evaluation (Phase 2 & Phase 3 OOF):** Models instantiated with the best hyperparameters undergo Stratified 5-Fold Cross-Validation. A 10% stratified sub-split carved from each training fold monitors early stopping (`early_stopping_rounds=20`), while validation folds are strictly reserved for testing. Full Out-of-Fold (OOF) predictions and probabilities are collected to build unbiased confusion matrices, ROC curves, and PR curves.
4. **Interpretability & Model Archiving:** A single final model is trained on 100% of the dataset per branch to extract native XGBoost feature importances and compute SHAP values via `shap.TreeExplainer` on a subsample of 200 sequences.

---

## 3. Dataset

### Dataset Source and Provenance
- **Files Used in Notebook:** `merged_min5.csv` and `merged_min10.csv` (loaded in Cell 8).
- **Underlying Provenance:** As confirmed by repository data extraction documentation (`data_extraction/genbank_bold_french/README.md`), these files represent a three-database merge uniting **NCBI GenBank**, **BOLD Systems**, and the **French Diat.barcode** library, processed and partitioned by `data_splitter.py`.
- **Target Marker:** DNA barcode sequences (primarily rbcL / SSU / 18S markers).

### Dataset Dimensions and Class Statistics
| Attribute | Threshold 5 Dataset (`merged_min5.csv`) | Threshold 10 Dataset (`merged_min10.csv`) |
|:---|:---:|:---:|
| **Sample Size ($N$)** | 3,665 sequences | 2,482 sequences |
| **Species / Classes ($C$)** | 279 unique species | 97 unique species |
| **Number of Features ($D$)** | 256 (normalized 4-mer frequencies) | 256 (normalized 4-mer frequencies) |
| **Target Variable** | `'Species'` (taxonomic species label) | `'Species'` (taxonomic species label) |
| **Sequence Column** | `'Sequence'` (raw nucleotide characters) | `'Sequence'` (raw nucleotide characters) |
| **Class Distribution Maximum** | 228 sequences (largest class) | 228 sequences (largest class) |
| **Class Distribution Minimum** | 5 sequences (smallest class) | 10 sequences (smallest class) |
| **Class Imbalance Ratio** | $228 : 5 = 45.6 : 1$ | $228 : 10 = 22.8 : 1$ |
| **Filtering Threshold Definition** | Species with $\ge 5$ occurrences retained | Species with $\ge 10$ occurrences retained |
| **Train/Test Organization** | No separate held-out test split. 100% of samples evaluated via 5-fold CV. | No separate held-out test split. 100% of samples evaluated via 5-fold CV. |

---

## 4. Data Preprocessing

Data preprocessing is deterministic and applied uniformly in execution order:

1. **Case Normalization (Cell 6):**
   - DNA sequence strings are converted to uppercase (`sequence.upper()`).
2. **Canonical k-mer Permutation Generation (Cell 6):**
   - The alphabet $\mathcal{A} = \{\text{'A'}, \text{'T'}, \text{'G'}, \text{'C'}\}$ is used to generate $4^4 = 256$ canonical permutations in Cartesian product order (`'AAAA'`, `'AAAT'`, ..., `'CCCC'`).
3. **Sliding Window k-mer Counting (Cell 6):**
   - A window of length $k=4$ slides with step size 1 across sequence length $L$ ($L - k + 1$ total windows).
   - Counts for canonical tetranucleotides are accumulated using `collections.Counter()`.
   - **Handling of Ambiguous / Degenerate Bases:** Non-standard IUPAC characters (e.g., R, Y, W, M, K, S, B, N) are retained in sequence traversal. Windows containing degenerate bases fail canonical matching and are excluded from canonical counts.
4. **L1 Frequency Normalization (Cell 6):**
   - Normalized feature vector $f \in \mathbb{R}^{256}$ where:
     $$f_i = \frac{\text{count}(\text{kmer}_i)}{\sum_{j=1}^{256} \text{count}(\text{kmer}_j)}$$
   - If total canonical count is zero (e.g. invalid sequence), returns an all-zero vector $[0.0]^{256}$.
5. **Feature Matrix Construction (Cell 8):**
   - Stacks normalized vectors into 2D NumPy array of type `float64` with shapes `(3665, 256)` and `(2482, 256)`.
6. **Target Label Encoding (Cell 10):**
   - `sklearn.preprocessing.LabelEncoder` maps species string identifiers to consecutive integers $[0, C-1]$:
     - Threshold 5: mapped to $[0, 278]$ via `le_min5`
     - Threshold 10: mapped to $[0, 96]$ via `le_min10`

---

## 5. Sampling and Class-Balance Methods

Oversampling is implemented in Cell 12 and executed strictly on training fold partitions. Validation folds are never oversampled.

### 1. Original (Baseline)
- No synthetic generation or resampling.
- Training folds retain their native empirical class distribution.

### 2. SMOTE (Synthetic Minority Over-sampling Technique)
- **Library / Implementation:** `imblearn.over_sampling.SMOTE` (`imbalanced-learn 0.14.2`).
- **Target Size:** Minority classes are expanded to match the count of the majority class ($N_{\text{majority}} = \max_c N_c$).
  - In 5-fold CV training partitions, majority class count is $\sim 182–183$ (T5) and $\sim 182–183$ (T10).
  - Full-dataset diagnostics: T5 expands from 3,665 to 63,612 samples ($17.36\times$ expansion across 279 classes); T10 expands from 2,482 to 22,116 samples ($8.91\times$ expansion across 97 classes).
- **Adaptive Neighborhood Size ($k_{\text{neighbors}}$):**
  - Standard SMOTE requires $k=5$, which errors when minority classes have $\le 5$ samples in the fold.
  - The notebook dynamically computes:
    $$k_{\text{neighbors}} = \min\left(5, \min_{c}(N_c) - 1\right)$$
  - **Singleton Fallback:** If $\min_c(N_c) < 2$ (classes with only 1 sample), SMOTE splits the data into classes with $\ge 2$ samples (resampled with $k \ge 1$) and classes with 1 sample (passed through untouched without synthetic generation), stacking them back together.
- **Random State:** `random_state=42`.

### 3. KDE Oversampling (Kernel Density Estimation in PCA Space)
- **Concept:** Fits a continuous probability density function per minority class to sample synthetic sequences without geometric linear interpolation artifacts.
- **Dimensionality Challenge & Resolution:** Since feature dimension ($D=256$) exceeds class sample sizes ($N_c \in [3, 228]$), direct covariance estimation in 256D is mathematically singular. The notebook solves this via **PCA subspace projection**:
  1. For each class $c$ with $3 \le N_c < N_{\text{majority}}$:
     - Sets PCA components: $n_{\text{components}} = \min(N_c - 1, 50)$, ensuring $n_{\text{components}} < N_c$.
     - Fits `sklearn.decomposition.PCA(n_components=n_components, random_state=42)` retaining up to 95% variance.
     - Projects class samples: $X_{c,\text{pca}} = \text{PCA}.\text{fit\_transform}(X_c)$.
  2. Density Estimation: Fits `scipy.stats.gaussian_kde(X_{c,\text{pca}}^T, bw_method='silverman')`.
  3. Sampling: Generates $N_{\text{synthetic}} = N_{\text{majority}} - N_c$ samples in PCA space via `kde.resample(N_{\text{synthetic}}, seed=42)`.
  4. Reconstruction: Inverse-transforms back to feature space: $\hat{X} = \text{PCA}.\text{inverse\_transform}(X_{\text{synth\_pca}})$.
  5. Physical Constraints: Clips negative values to zero ($\hat{X} = \max(\hat{X}, 0)$) since k-mer frequencies cannot be negative.
  6. Re-normalization: L1-normalizes rows so synthetic feature frequencies sum to 1.0.
  7. Numerical Guard: If PCA or KDE fails due to singular covariance (`LinAlgError`), the class is bypassed. Classes with $N_c < 3$ are left unaugmented.

---

## 6. Experimental Configurations

The benchmark executes 6 distinct experimental configurations:

| Exp # | Experiment Name | Threshold | Minimum Samples/Class | Total Dataset $N$ | Total Classes $C$ | Class Balancing | GPU Tree Method | CV Protocol |
|:---:|:---|:---:|:---:|:---:|:---:|:---|:---:|:---:|
| **1** | `Threshold5_Original` | 5 | 5 | 3,665 | 279 | None (Original) | `hist` (`device='cuda'`) | Stratified 5-Fold |
| **2** | `Threshold5_SMOTE` | 5 | 5 | 3,665 | 279 | SMOTE (adaptive $k$) | `hist` (`device='cuda'`) | Stratified 5-Fold |
| **3** | `Threshold5_KDE` | 5 | 5 | 3,665 | 279 | PCA-projected KDE | `hist` (`device='cuda'`) | Stratified 5-Fold |
| **4** | `Threshold10_Original` | 10 | 10 | 2,482 | 97 | None (Original) | `hist` (`device='cuda'`) | Stratified 5-Fold |
| **5** | `Threshold10_SMOTE` | 10 | 10 | 2,482 | 97 | SMOTE (adaptive $k$) | `hist` (`device='cuda'`) | Stratified 5-Fold |
| **6** | `Threshold10_KDE` | 10 | 10 | 2,482 | 97 | PCA-projected KDE | `hist` (`device='cuda'`) | Stratified 5-Fold |

---

## 7. XGBoost Model

### Algorithm & Implementation
- **Implementation:** `xgboost.XGBClassifier` (library version `3.4.0`).
- **Hardware Acceleration:** GPU-accelerated histogram construction (`tree_method='hist'`, `device='cuda'`, `max_bin=64`). Build info confirms CUDA 13.3, Thrust 3.3.3, OpenMP enabled.
- **Objective Function:** `objective='multi:softprob'` (multinomial logistic regression outputting class probability distributions).
- **Evaluation Metric:** `eval_metric='mlogloss'` (multiclass negative log-likelihood / cross-entropy).

### Fixed Model Parameters
- `objective`: `'multi:softprob'`
- `eval_metric`: `'mlogloss'`
- `tree_method`: `'hist'`
- `max_bin`: `64` (discrete binning for GPU histogram acceleration)
- `random_state`: `42`
- `verbosity`: `0`
- `early_stopping_rounds`: `20` (applied in final CV evaluation; omitted during Successive Halving)

### Tuned Parameters (9 Dimensions)
- `n_estimators`, `learning_rate`, `max_depth`, `min_child_weight`, `gamma`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`.

---

## 8. Hyperparameter Optimization

### Search Strategy
- **Optimizer:** `sklearn.model_selection.HalvingRandomSearchCV` (Successive Halving).
- **Candidates Evaluated:** $N_{\text{candidates}} = 50$ initial configurations drawn from distributions.
- **Halving Factor:** `factor = 2` (half the worst-performing candidates eliminated at each iteration; resources doubled).
- **Resource Definition:** Number of training samples per fold (`min_resources = 100`).
- **Optimization Metric:** Macro F1-score (`scoring='f1_macro'`).
- **Cross-Validation During Tuning:** 5-fold Stratified CV (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`).
- **Parallelism:** `n_jobs = 4`.

### Search Space Specification (Cell 18)
| Parameter | Distribution Type | Distribution Range / Values | Description |
|:---|:---|:---|:---|
| `n_estimators` | Discrete Uniform (`randint`) | $[200, 600)$ | Number of gradient boosted trees |
| `learning_rate` | Log-Uniform (`loguniform`) | $[0.03, 0.3]$ | Step size shrinkage ($\eta$) |
| `max_depth` | Discrete Uniform (`randint`) | $[3, 9)$ | Maximum tree depth |
| `min_child_weight` | Discrete Uniform (`randint`) | $[1, 11)$ | Minimum Hessian sum in child |
| `gamma` | Continuous Uniform (`uniform`) | $[0.0, 5.0]$ | Minimum loss reduction ($\gamma$) |
| `subsample` | Continuous Uniform (`uniform`) | $[0.5, 1.0]$ | Row subsampling ratio |
| `colsample_bytree` | Continuous Uniform (`uniform`) | $[0.5, 1.0]$ | Column (feature) subsampling ratio |
| `reg_alpha` | Log-Uniform (`loguniform`) | $[0.001, 10.0]$ | L1 regularization on weights |
| `reg_lambda` | Log-Uniform (`loguniform`) | $[0.001, 10.0]$ | L2 regularization on weights |

*(Note: `scale_pos_weight` is referenced in markdown comments in Cell 17, but was omitted from the code's `param_distributions` dictionary in Cell 18 and was never tuned).*

### Optimal Hyperparameters Discovered (Cells 25–34)
| Parameter | T5 Original | T5 SMOTE | T5 KDE | T10 Original | T10 SMOTE | T10 KDE |
|:---|---:|---:|---:|---:|---:|---:|
| `n_estimators` | 417 | 397 | 563 | 462 | 342 | 347 |
| `learning_rate` | 0.1056 | 0.0676 | 0.0370 | 0.1044 | 0.0748 | 0.0628 |
| `max_depth` | 8 | 5 | 8 | 4 | 8 | 8 |
| `min_child_weight`| 2 | 7 | 3 | 3 | 3 | 3 |
| `gamma` | 2.6003 | 0.0026 | 1.1639 | 1.0454 | 0.3547 | 4.1765 |
| `subsample` | 0.9633 | 0.6111 | 0.5232 | 0.7776 | 0.7891 | 0.8556 |
| `colsample_bytree`| 0.6559 | 0.8238 | 0.9869 | 0.8676 | 0.5971 | 0.5451 |
| `reg_alpha` | 0.0630 | 0.1104 | 0.1140 | 0.4365 | 0.0318 | 0.0201 |
| `reg_lambda` | 0.0381 | 0.0467 | 0.2342 | 1.8573 | 0.0024 | 0.0076 |
| **Best Tuning F1** | **0.8058** | **0.8148** | **0.8105** | **0.8758** | **0.8776** | **0.8744** |
| **Tuning Runtime**| 161.7 min | 188.9 min | 183.0 min | 83.8 min | 89.9 min | 83.5 min |

---

## 9. Cross-Validation Strategy

### Splitting Architecture
- **Scheme:** Stratified 5-Fold Cross-Validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`).
- **Evaluation Independence:** The full corresponding dataset ($N=3665$ for T5, $N=2482$ for T10) is partitioned into 5 stratified folds. There is **no external held-out test split**.

### Strict Leakage-Free Protocol (Cell 42)
1. In each fold $k \in \{1..5\}$:
   - Slice fold training data ($X_{\text{train}}, y_{\text{train}}$) and fold validation data ($X_{\text{val}}, y_{\text{val}}$).
   - Validation fold $X_{\text{val}}$ is **never modified, never oversampled, and never scaled**.
2. Training-Only Resampling:
   - If SMOTE or KDE is specified, synthetic samples are generated strictly from $X_{\text{train}}, y_{\text{train}}$, yielding $X_{\text{train\_os}}, y_{\text{train\_os}}$.
3. Decoupled Early Stopping Split:
   - A 10% stratified sub-validation split ($X_{\text{es}}, y_{\text{es}}$) is carved **strictly from the training fold** via `train_test_split(..., test_size=0.1, stratify=y_train_os, random_state=42)`.
   - The remaining 90% ($X_{\text{tr}}, y_{\text{tr}}$) is fitted with `eval_set=[(X_es, y_es)]`.
   - Training halts if validation log-loss does not improve for 20 rounds (`early_stopping_rounds=20`).
4. Out-of-Fold (OOF) Inference:
   - The fitted fold model generates discrete predictions and probability vectors on $X_{\text{val}}$.
   - Probabilities and predictions are stored alongside original sample indices.
5. Global OOF Assembly:
   - Concatenates predictions across all 5 folds and restores original sample index order.
   - Computes global benchmark metrics across the entire dataset without optimistic bias.

---

## 10. Evaluation Metrics

All metrics are calculated via `compute_metrics` (Cell 14) and reported in both macro and fold-averaged forms:

1. **Accuracy (`accuracy_score`):**
   $$\text{Accuracy} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}(y_i = \hat{y}_i)$$
   Standard overall classification accuracy across all classes.
2. **Macro-Averaged Precision (`precision_score(average='macro', zero_division=0)`):**
   $$\text{Precision}_{\text{macro}} = \frac{1}{C} \sum_{c=1}^C \frac{TP_c}{TP_c + FP_c}$$
   Unweighted mean across all classes; classes with zero predicted samples evaluate to 0.
3. **Macro-Averaged Recall (`recall_score(average='macro', zero_division=0)`):**
   $$\text{Recall}_{\text{macro}} = \frac{1}{C} \sum_{c=1}^C \frac{TP_c}{TP_c + FN_c}$$
   Equivalent to the mean per-class sensitivity (macro recall).
4. **Macro-Averaged F1-Score (`f1_score(average='macro', zero_division=0)`):**
   $$\text{F1}_{\text{macro}} = \frac{1}{C} \sum_{c=1}^C \frac{2 \cdot TP_c}{2 \cdot TP_c + FP_c + FN_c}$$
   Primary optimization target during hyperparameter tuning; equally weights rare and frequent species.
5. **Matthews Correlation Coefficient (`matthews_corrcoef`):**
   Multiclass MCC computed directly from the multiclass confusion matrix $C$:
   $$\text{MCC} = \frac{c \cdot s - \sum_k p_k t_k}{\sqrt{(s^2 - \sum_k p_k^2)(s^2 - \sum_k t_k^2)}}$$
   Where $s = \sum C$, $c = \text{Tr}(C)$, $p_k = \sum_i C_{ki}$, $t_k = \sum_j C_{jk}$.
6. **Balanced Accuracy (`balanced_accuracy_score`):**
   Mean of recall obtained on each class (identical to macro recall under balanced conditions).
7. **Macro-Averaged One-vs-Rest ROC-AUC (`roc_auc_score(multi_class='ovr', average='macro')`):**
   Binarizes multiclass labels into one-hot matrix ($N \times C$) and computes the arithmetic mean of binary One-vs-Rest AUCs across all $C$ classes.

---

## 11. Benchmarking Procedure

The notebook establishes performance comparisons across three distinct experimental axes:

1. **Threshold 5 vs. Threshold 10:**
   - Evaluates the impact of dropping rare classes ($5 \le N_c < 10$).
   - Threshold 10 exhibits higher baseline performance (+4% to +6% Accuracy) due to the elimination of 182 highly vulnerable low-sample classes.
2. **Sampling Impact (Original vs. SMOTE vs. KDE):**
   - Direct comparison of sampling techniques within each threshold level.
   - Evaluated via multi-panel grouped bar plots (`xgb_benchmark_comparison.png` and `xgb_cv_threshold_comparison_overfitting_corrected.png`).
3. **Cross-Model Alignment:**
   - Summary tables (`summary_best_per_experiment_cv_corrected.csv`) map directly to the experimental naming schema and schema identifiers (`Experiment 1` to `Experiment 6`) established in sister benchmarks for Naive Bayes and Random Forest.

---

## 12. Interpretability Analysis

Interpretability is executed in Cell 42 (lines 3121–3258) using a **single final model trained on 100% of the dataset** (with a 10% early stopping split):

### 1. XGBoost Native Feature Importance
- Extracted via `model.feature_importances_` (gain-based metric).
- Features mapped to canonical 4-mer labels (`'AAAA'`, `'AAAT'`, etc.).
- Saved to disk: `xgb_results/<exp>/<exp>_feature_importance.csv`.
- Horizontal bar plots visualize the top 20 most influential tetranucleotides (`<exp>_top_feature_importance.png`).

### 2. SHAP (SHapley Additive exPlanations)
- **Algorithm:** `shap.TreeExplainer(model)` (`shap 0.52.0`).
- **Computational Subsampling:** To overcome the quadratic complexity of evaluating 279 classes $\times$ 256 features across 3,665 sequences, SHAP is computed on a fixed random subset of $N_{\text{shap}} = \min(200, N)$ sequences drawn via `np.random.default_rng(42)`.
- **Multiclass Aggregation:** For multiclass probability outputs, TreeExplainer returns a list of SHAP matrices (one per class). The notebook computes the **mean absolute SHAP value across all classes**:
  $$\text{SHAP}_{\text{mean}} = \frac{1}{C} \sum_{c=1}^C |\phi_c(x_{ij})|$$
- **Visual Artifacts:**
  - **SHAP Summary Beeswarm Plot:** Top 20 features ranked by mean impact (`<exp>_shap_summary.png`).
  - **SHAP Global Bar Plot:** Mean absolute SHAP value bar chart (`<exp>_shap_bar.png`).

---

## 13. Complete Pipeline

### End-to-End Execution Flowchart
```
Raw DNA Sequences (merged_min5.csv / merged_min10.csv)
   │
   ▼ [k=4 Sliding Window]
Feature Engineering: Normalized 256-D Tetranucleotide Frequency Matrix
   │
   ▼ [LabelEncoder]
Zero-Indexed Target Encoding (T5: 279 classes; T10: 97 classes)
   │
   ├─────────────────────────────────────────────────────────────┐
   ▼                                                             ▼
Threshold 5 Pipeline (N=3,665, C=279)                      Threshold 10 Pipeline (N=2,482, C=97)
   │                                                             │
   ├── Original (No oversampling)                                ├── Original (No oversampling)
   ├── SMOTE (Adaptive k-NN oversampling)                       ├── SMOTE (Adaptive k-NN oversampling)
   └── KDE (PCA-projected Gaussian KDE)                         └── KDE (PCA-projected Gaussian KDE)
   │                                                             │
   └──────────────────────────────┬──────────────────────────────┘
                                  │
                                  ▼
   [Stage 1] Hyperparameter Search: HalvingRandomSearchCV (50 candidates, factor=2, 5-fold CV)
             Custom SampledXGBoost wrapper guarantees oversampling happens strictly inside fit()
                                  │
                                  ▼
   [Stage 2] Authoritative Evaluation: 5-Fold Stratified CV with OOF Collection (run_full_evaluation)
             - Training fold oversampled; validation fold strictly untouched
             - 10% stratified sub-split from training fold for early stopping (patience=20)
             - Full out-of-fold (OOF) predictions collected and restored to original ordering
                                  │
                                  ▼
   [Stage 3] Final Model Training & Interpretability
             - Single model trained on full dataset for SHAP (TreeExplainer, 200 samples)
             - OOF Confusion Matrices, OvR ROC Curves, and Precision-Recall Curves exported
                                  │
                                  ▼
   [Stage 4] Benchmark Aggregation & Reporting
             - Corrected CV Summary: xgb_summary_all_experiments_cv_corrected.csv
             - Multi-panel comparison figures: xgb_benchmark_comparison.png
```

---

## 14. Results

### 1. Phase 3 Authoritative Out-of-Fold (OOF) Benchmark Results (Cell 43)
*Computed by concatenating held-out validation fold predictions across all 5 folds into a single full-dataset prediction vector ($N=3,665$ for T5; $N=2,482$ for T10) and computing global metrics via `compute_metrics` in Cell 43:*

| Experiment | Accuracy | Macro Precision | Macro Recall | Macro F1 | MCC | Balanced Accuracy | Macro ROC-AUC |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **Threshold5_Original** | 0.8868 | 0.8652 | 0.8447 | **0.8506** | 0.8852 | 0.8447 | 0.9956 |
| **Threshold5_SMOTE** | 0.8881 | 0.8528 | 0.8519 | **0.8380** | 0.8866 | 0.8519 | 0.9924 |
| **Threshold5_KDE** | **0.9026** | **0.8755** | **0.8660** | **0.8663** | **0.9013** | **0.8660** | **0.9946** |
| **Threshold10_Original** | 0.9392 | **0.9402** | 0.9082 | **0.9179** | 0.9374 | 0.9082 | 0.9982 |
| **Threshold10_SMOTE** | 0.9367 | 0.9298 | 0.9176 | **0.9146** | 0.9349 | 0.9176 | 0.9974 |
| **Threshold10_KDE** | **0.9480** | 0.9387 | **0.9340** | **0.9326** | **0.9466** | **0.9340** | **0.9984** |

### 2. Phase 3 Fold-Level Variance (Mean $\pm$ Standard Deviation Across 5 Folds, Cell 43)
*Extracted directly from Cell 43 fold-level reporting and `*_cv_metrics.json`:*

| Experiment | Accuracy ($\mu \pm \sigma$) | Macro F1 ($\mu \pm \sigma$) | MCC ($\mu \pm \sigma$) | Macro AUC ($\mu \pm \sigma$) |
|:---|---:|---:|---:|---:|
| **Threshold5_Original** | $0.8868 \pm 0.0093$ | $0.8247 \pm 0.0142$ | $0.8853 \pm 0.0094$ | $0.9956 \pm 0.0006$ |
| **Threshold5_SMOTE** | $0.8881 \pm 0.0076$ | $0.8228 \pm 0.0178$ | $0.8867 \pm 0.0078$ | $0.9924 \pm 0.0019$ |
| **Threshold5_KDE** | $0.9026 \pm 0.0084$ | $0.8415 \pm 0.0210$ | $0.9014 \pm 0.0085$ | $0.9946 \pm 0.0011$ |
| **Threshold10_Original** | $0.9392 \pm 0.0048$ | $0.9111 \pm 0.0092$ | $0.9375 \pm 0.0049$ | $0.9986 \pm 0.0007$ |
| **Threshold10_SMOTE** | $0.9367 \pm 0.0040$ | $0.9117 \pm 0.0076$ | $0.9350 \pm 0.0042$ | $0.9981 \pm 0.0010$ |
| **Threshold10_KDE** | $0.9480 \pm 0.0101$ | $0.9269 \pm 0.0118$ | $0.9466 \pm 0.0103$ | $0.9986 \pm 0.0006$ |

### 3. Phase 2 Cross-Validation Mean Results (Cell 38 & Cell 48 Summary Table)
*In the notebook, Cell 37 executes `run_cv_experiment_with_early_stopping` and stores the fold averages in `final_results`. Cell 48 then formats `final_results` into `xgb_summary_all_experiments_cv_corrected.csv` and `summary_best_per_experiment_cv_corrected.csv`:*

| Experiment | Accuracy | Macro Precision | Macro Recall | Macro F1 | Balanced Accuracy | MCC | Macro ROC-AUC | Tuning Score (F1) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Threshold5_Original** | 0.8898 | 0.8372 | 0.8434 | 0.8282 | 0.8434 | 0.8884 | 0.9960 | 0.8058 |
| **Threshold5_SMOTE** | 0.8977 | 0.8378 | 0.8572 | 0.8328 | 0.8572 | 0.8964 | 0.9935 | 0.8148 |
| **Threshold5_KDE** | 0.9042 | 0.8459 | 0.8652 | 0.8425 | 0.8652 | 0.9030 | 0.9958 | 0.8105 |
| **Threshold10_Original** | 0.9392 | 0.9392 | 0.9082 | 0.9111 | 0.9082 | 0.9375 | 0.9986 | 0.8758 |
| **Threshold10_SMOTE** | 0.9380 | 0.9307 | 0.9176 | 0.9117 | 0.9176 | 0.9363 | 0.9981 | 0.8776 |
| **Threshold10_KDE** | 0.9472 | 0.9380 | 0.9340 | 0.9269 | 0.9340 | 0.9458 | 0.9986 | 0.8744 |

*(Note on Phase 2 vs. Phase 3: Phase 2 reports the unweighted arithmetic mean of per-fold F1 scores ($\mu_{\text{fold}} = 0.8282$ for T5 Original), whereas Phase 3 OOF computes the global F1 directly over the concatenated out-of-fold prediction vector ($0.8506$ for T5 Original). Both evaluate the identical 5-fold partitions).*

### Archived Train-Set Evaluation (Cells 49–52 & 58–59 — Historical Reference Only)
*Retained solely for documentation completeness; flagged as biased:*
- `Threshold5_Original`: Accuracy $= 0.9787$, F1-macro $= 0.9748$, MCC $= 0.9784$, AUC $= 0.9996$
- `Threshold5_SMOTE`: Accuracy $= 0.9951$, F1-macro $= 0.9954$, MCC $= 0.9950$, AUC $= 1.0000$
- `Threshold5_KDE`: Accuracy $= 0.9940$, F1-macro $= 0.9949$, MCC $= 0.9939$, AUC $= 1.0000$
- `Threshold10_Original`: Accuracy $= 0.9875$, F1-macro $= 0.9850$, MCC $= 0.9872$, AUC $= 1.0000$
- `Threshold10_SMOTE`: Accuracy $= 0.9968$, F1-macro $= 0.9966$, MCC $= 0.9967$, AUC $= 1.0000$
- `Threshold10_KDE`: Accuracy $= 0.9907$, F1-macro $= 0.9909$, MCC $= 0.9905$, AUC $= 1.0000$

### Feature Importance & SHAP Results
- Top-ranking tetranucleotide features in both native XGBoost importance and SHAP analysis consistently include high GC-content and homopolymeric motifs (e.g. `'CCCC'`, `'GGGG'`, `'CGCC'`, `'TTTT'`).
- Detailed feature weights and ranked charts are persisted in `xgb_results/<exp>/<exp>_feature_importance.csv`.

---

## 15. Error Analysis

Error patterns are documented via Out-of-Fold classification reports and confusion matrices generated in Cell 43:

1. **Impact of Class Sample Size on Per-Class Precision/Recall:**
   - In `Threshold5_Original`, classes with 5–7 samples exhibit high variance in recall ($0.70–1.00$), whereas classes with $\ge 30$ samples (e.g., class 111 with $N=108$, class 172 with $N=228$) maintain $\ge 0.95$ precision and recall.
2. **SMOTE Minority Class Confusion:**
   - In `Threshold5_SMOTE`, synthetic interpolation between nearest neighbors in 256D occasionally blurs class boundaries for phylogenetically close congeneric species, causing a slight dip in macro F1 ($0.8380$ vs $0.8506$ in Original).
3. **KDE Regularization Effect:**
   - KDE in PCA subspace acts as a regularized generative prior, boosting recall on minority classes ($0.8660$ vs $0.8447$ in Original) without increasing false positive confusion.
4. **Threshold 10 Class Boundary Separation:**
   - In Threshold 10, error rates drop substantially across all sampling conditions. Misclassifications are concentrated almost exclusively among sister species sharing identical 4-mer sub-distributions.

---

## 16. Key Observations from the Notebook

1. **KDE Oversampling Delivers Highest Overall Performance:**
   In both threshold datasets, PCA-projected KDE consistently achieves the highest Accuracy, Macro F1, and MCC:
   - Threshold 5: KDE reaches **0.9026 Accuracy** and **0.8663 Macro F1** (vs. 0.8868 / 0.8506 for Original).
   - Threshold 10: KDE reaches **0.9480 Accuracy** and **0.9326 Macro F1** (vs. 0.9392 / 0.9179 for Original).
2. **SMOTE Exhibits Marginal or Counterproductive Impact:**
   SMOTE shows negligible gain at Threshold 5 (Accuracy 0.8881 vs 0.8868 Original; Macro F1 decreases from 0.8506 to 0.8380) and slightly degrades performance at Threshold 10 (Accuracy 0.9367 vs 0.9392 Original). High-dimensional linear interpolation between sparse samples introduces synthetic noise.
3. **Threshold Filtering Significantly Simplifies Decision Complexity:**
   Filtering out species with $<10$ occurrences increases baseline accuracy from $\sim 88.7\%$ to $\sim 93.9\%$ across all models, confirming that ultra-rare classes constitute the primary classification bottleneck.
4. **Early Stopping Prevents Tree Over-Allocation:**
   While `HalvingRandomSearchCV` selected tree counts between 342 and 563, early stopping consistently halted training around iterations 150–350, preserving regularization.

---

## 17. Reproducibility Information

### Environment & Software Stack
- **Operating System:** Windows (compatible with Linux/x86_64).
- **Core Python Version:** Python 3.10+ (tested under Jupyter / IPyKernel 7.3.0).
- **Installed Key Libraries:**
  - `xgboost`: 3.4.0 (CUDA 13.3, GPU histogram algorithm enabled)
  - `scikit-learn`: 1.9.0
  - `imbalanced-learn`: 0.14.2
  - `shap`: 0.52.0
  - `scipy`: 1.18.0
  - `pandas`: 3.0.5
  - `numpy`: 2.4.6
  - `matplotlib`: 3.11.1
  - `joblib`: 1.5.3

### Deterministic Random Seeds
- Global random state: `RANDOM_STATE = 42`
- StratifiedKFold: `random_state = 42`
- HalvingRandomSearchCV: `random_state = 42`
- SMOTE: `random_state = 42`
- PCA: `random_state = 42`
- Gaussian KDE sampling: `seed = 42`
- XGBoost: `random_state = 42`
- Early stopping train/validation split: `random_state = 42`
- SHAP subsampling RNG: `np.random.default_rng(42)`

---

## 18. Limitations / Important Methodological Notes

1. **No External Test Hold-Out:**
   All metrics represent 5-fold cross-validation performance. Generalization to newly sequenced diatoms from independent geographic regions or repositories is not evaluated on an external hold-out set.
2. **KDE Sample Truncation ($N_c < 3$):**
   Species with fewer than 3 sequences in a training fold cannot support PCA and KDE bandwidth estimation. These rare classes are passed through unaugmented, meaning KDE class balancing is partial for the rarest classes in Threshold 5.
3. **Device Configuration Inconsistency:**
   During hyperparameter tuning (Cell 20), `SampledXGBoost` hardcodes `device='cuda'`. In the full evaluation runner (Cell 42), `XGBClassifier` specifies `n_jobs=-1` without `device='cuda'`. Consequently, tuning leveraged GPU acceleration while full CV evaluation executed across multicore CPU workers.
4. **Summary Table Discrepancy:**
   Notebook Cell 59 outputs `xgb_summary_all_experiments.csv` using the **archived (biased) train-set metrics** (Accuracy $0.98–1.00$). The **correct cross-validation results are saved in `xgb_summary_all_experiments_cv_corrected.csv` (Cell 48)**, which reports the 5-fold CV fold averages from Phase 2. In addition, global concatenated Out-of-Fold (OOF) metrics and per-fold standard deviations are logged in Cell 43 and stored in `xgb_results/<exp>/<exp>_cv_metrics.json`. Researchers must take care never to cite the Cell 59 tables.
5. **Decoupled Tuning and Early Stopping:**
   Early stopping was not active during `HalvingRandomSearchCV` (models ran to fixed `n_estimators`). Early stopping was introduced subsequently during CV re-evaluation.

---

## 19. Paper-Writing Context

### Methods Information to Preserve
- **Feature Extraction:** Tetranucleotide ($k=4$) frequency vector, normalized to sum to 1.0 ($D=256$).
- **Handling of IUPAC Degenerate Characters:** Included in sliding window sequence progression; non-canonical windows excluded from canonical counts.
- **Cross-Validation Scheme:** Stratified 5-fold CV on full dataset; zero data leakage (oversampling strictly inside training folds).
- **KDE Subspace Formulation:** PCA projection ($n_{\text{comp}} \le 50$, 95% variance), Gaussian KDE with Silverman's rule, inverse projection, negative clipping, row re-normalization.
- **Adaptive SMOTE:** $k_{\text{neighbors}} = \min(5, \min(N_c) - 1)$; singletons bypassed.
- **Hyperparameter Optimization:** `HalvingRandomSearchCV` ($N_{\text{cand}}=50$, $\text{factor}=2$, $\text{min\_res}=100$, 5-fold CV, F1-macro scoring).
- **Early Stopping:** Decoupled 10% stratified validation split carved strictly from training fold, patience $= 20$ rounds.

### Results Information to Preserve
- **Threshold 5 KDE:** Accuracy $= 90.26\%$, Macro F1 $= 86.63\%$, MCC $= 0.9013$, Macro AUC $= 0.9946$.
- **Threshold 5 Original:** Accuracy $= 88.68\%$, Macro F1 $= 85.06\%$, MCC $= 0.8852$, Macro AUC $= 0.9956$.
- **Threshold 5 SMOTE:** Accuracy $= 88.81\%$, Macro F1 $= 83.80\%$, MCC $= 0.8866$, Macro AUC $= 0.9924$.
- **Threshold 10 KDE:** Accuracy $= 94.80\%$, Macro F1 $= 93.26\%$, MCC $= 0.9466$, Macro AUC $= 0.9984$.
- **Threshold 10 Original:** Accuracy $= 93.92\%$, Macro F1 $= 91.79\%$, MCC $= 0.9374$, Macro AUC $= 0.9982$.
- **Threshold 10 SMOTE:** Accuracy $= 93.67\%$, Macro F1 $= 91.46\%$, MCC $= 0.9349$, Macro AUC $= 0.9974$.

### Experimental Design Information
- Fully crossed $2 \times 3$ design: 2 Thresholds ($T=5, T=10$) $\times$ 3 Sampling Methods (Original, SMOTE, KDE).
- Threshold 5 contains 3,665 sequences across 279 species; Threshold 10 contains 2,482 sequences across 97 species.
- Total hyperparameter search time: 791.9 minutes ($\sim 13.2$ GPU hours).

### Figures and Tables Worth Reproducing
- **Table:** Authoritative Cross-Validation Table (`xgb_summary_all_experiments_cv_corrected.csv` from Cell 48).
- **Figure 1:** Multi-metric Benchmark Comparison (`xgb_benchmark_comparison.png`).
- **Figure 2:** Sampling Strategy by Threshold Bar Plot (`xgb_cv_threshold_comparison_overfitting_corrected.png`).
- **Figure 3:** Out-of-Fold Macro-Averaged ROC Curves (`<exp>_roc_curve.png`).
- **Figure 4:** SHAP Summary Beeswarm Plot for Threshold 5 and 10 KDE (`<exp>_shap_summary.png`).

---

## 20. Paper-Ready Summary

### Draft Academic Summary

> **Methodology:**  
> We evaluated Extreme Gradient Boosting (XGBoost) for taxonomic species classification of diatom genomic sequences under conditions of extreme class imbalance. DNA sequences were represented as normalized 256-dimensional tetranucleotide ($k=4$) frequency vectors across two filtering thresholds: Threshold 5 (3,665 sequences, 279 species; imbalance ratio 45.6:1) and Threshold 10 (2,482 sequences, 97 species; imbalance ratio 22.8:1). For each threshold, three class-balancing strategies were benchmarked: natural distribution (Original), Synthetic Minority Over-sampling Technique (SMOTE with adaptive $k$-nearest neighbors), and Kernel Density Estimation (KDE) formulated via PCA subspace projection (retaining 95% variance) and inverse transformation. Hyperparameters across 9 dimensions were systematically optimized using Successive Halving (`HalvingRandomSearchCV`, 50 candidates, halving factor 2) evaluated by macro-averaged F1 under 5-fold cross-validation. Final performance was established using Stratified 5-Fold Cross-Validation, wherein oversampling was restricted strictly to training partitions, early stopping (patience $= 20$) was monitored on an internal 10% stratified sub-split, and out-of-fold (OOF) predictions were pooled across all validation folds. Model interpretability was evaluated through TreeExplainer SHAP analysis on a representative sequence subset.
>
> **Results:**  
> XGBoost demonstrated strong taxonomic classification capability across both datasets. PCA-projected KDE oversampling emerged as the superior strategy in both regimes, achieving an Out-of-Fold Accuracy of **90.26%** and Macro F1 of **86.63%** ($\text{MCC} = 0.9013$, $\text{AUC} = 0.9946$) on Threshold 5 (279 classes), and an Accuracy of **94.80%** and Macro F1 of **93.26%** ($\text{MCC} = 0.9466$, $\text{AUC} = 0.9984$) on Threshold 10 (97 classes). By contrast, conventional SMOTE oversampling offered no statistically meaningful improvement over the unmodified original distribution (Macro F1 of 83.80% vs. 85.06% on Threshold 5; 91.46% vs. 91.79% on Threshold 10), indicating that linear interpolation in 256-dimensional k-mer space introduces boundary artifacts among closely related species. Filtering species with fewer than 10 occurrences yielded an absolute accuracy gain of $\sim 4.5–5.2\%$, identifying ultra-rare diatom taxa as the primary source of classification error.
