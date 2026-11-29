# Naive Bayes Classical Benchmark — Methods and Results Documentation

> **Document Classification:** Comprehensive Research-Context & Methodological Specification  
> **Source Artifact:** `Classical_Benchmark/Naive_Bayes/nb_benchmark.ipynb`  
> **Sources:** The [notebook](nb_benchmark.ipynb), its saved tuning outputs, the historical tuning CSVs at revision `b38dc21`, and the [current benchmark exports](nb_heldout_results/).

---

# Current 80/20 held-out benchmark

## Inputs and splits

The notebook evaluates Original, SMOTE, and KDE on each of two curated dataset CSVs. It reads the same `merged_min5.csv` and `merged_min10.csv` as Random Forest. A SHA-256 fingerprint of the ordered `(Species, Sequence)` records checks dataset identity and row order before fitting. Each dataset is split once on its original row positions using `train_test_split(test_size=0.20, stratify=y, random_state=42)`. All three sampling conditions reuse those indices and cross-validation folds.

| Dataset | Sequences | Species | Training rows | Test rows | Smallest training class | CV folds |
|---|---:|---:|---:|---:|---:|---:|
| `merged_min5.csv` | 3,665 | 279 | 2,932 | 733 | 4 | 4 |
| `merged_min10.csv` | 2,482 | 97 | 1,985 | 497 | 8 | 5 |

Naive Bayes retains its historical 256-dimensional encoding. It uppercases sequences, counts canonical 4-mers over `ATGC` with a step of one, and divides by **all** sliding windows (`L − 3` for sequences of at least four bases). Windows containing ambiguous symbols contribute to the denominator. This normalization convention yields an encoding difference from Random Forest, which divides by the number of canonical windows. Species are mapped to integer labels by a separate `LabelEncoder` for each dataset. Each prediction export aligns probability columns to the corresponding dataset-wide label mapping.

## Sampling, fitting, and historical selection

- **Original** uses the existing class counts in the training partition.
- **SMOTE** raises eligible classes to 30 samples using `k_neighbors = min(5, smallest_eligible_class_count - 1)` and seed 42. Eligible classes contain 2–29 samples.
- **KDE** fits class-specific PCA with up to `min(class_count - 1, 50, n_features)` components and a multivariate Gaussian KDE with Silverman bandwidth. It draws enough samples to reach 30 with seed 42, applies inverse PCA, clips negative values, and normalizes synthetic rows by their sum. Zero-sum rows stay zero. Classes with fewer than three samples, constant features, or a failed PCA/KDE fit are skipped. Both samplers leave classes of 30 or more unchanged.

Each CV fold gets a fresh model. Resampling and model fitting use its training fold. `MultinomialNB` uses a fresh `MinMaxScaler` fitted on the resampled training features, then applies that scaler to validation features. `GaussianNB` uses unscaled features. The final fit follows the same steps on the complete 80% training split and scores the untouched 20% test split. The reported final training runtime includes resampling, applicable scaling, and fitting. Feature extraction and test scoring are outside that timer.

The fixed configurations are the highest historical Macro F1 rows in the original tuning CSVs at revision `b38dc21`. Min5 reuses `MultinomialNB` with `alpha=0.01` for Original and `alpha=0.1` for SMOTE and KDE. Min10 reuses `GaussianNB(var_smoothing=0.001)` for all three. The current section performs no hyperparameter search. [Reused configurations and historical CV scores](nb_heldout_results/nb_reused_hyperparameters.csv)

Historical five-fold selection used the full datasets, including the rows now in the test splits. The 20% sets are held out from the current model fitting, scaling, and resampling, and their scores remain subject to historical selection. Historical SMOTE and KDE balanced training-fold classes to their majority count. The current fits use capped Random Forest oversampling, so the historical configurations were selected under a different sampling protocol.

## Held-out test results

| Threshold | Sampling | Accuracy | Macro precision | Macro recall | Macro F1 | MCC | Balanced accuracy | Macro OvR ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | Original | 0.8704 | 0.8056 | 0.8145 | 0.8000 | 0.8687 | 0.8145 | 0.9935 |
| 5 | SMOTE | 0.8704 | 0.8102 | 0.8298 | 0.8064 | 0.8688 | 0.8298 | 0.9934 |
| 5 | KDE | 0.8827 | 0.8260 | 0.8477 | **0.8239** | 0.8812 | 0.8477 | 0.9938 |
| 10 | Original | 0.8934 | 0.9087 | 0.8816 | 0.8763 | 0.8907 | 0.8816 | 0.9895 |
| 10 | SMOTE | 0.8934 | 0.9073 | 0.8793 | 0.8754 | 0.8908 | 0.8793 | 0.9879 |
| 10 | KDE | 0.8974 | 0.9078 | 0.8901 | **0.8789** | 0.8949 | 0.8901 | 0.9956 |

The table is rounded to four decimal places. The CSV contains full-precision test scores, sample counts before and after sampling, and final training times. [Held-out result CSV](nb_heldout_results/nb_final_heldout_results.csv)

## Training-partition cross-validation

Shuffled stratified CV uses seed 42 and computes the same seven metrics per validation fold. The summary reports the arithmetic mean and population standard deviation (`ddof=0`) per metric. The 27 fold records are exported separately from the final test results. [CV summary](nb_heldout_results/nb_cv_results.csv) · [Fold-level metrics](nb_heldout_results/nb_cv_fold_metrics.csv)

## Run and inspect the benchmark

1. Start a fresh Python Jupyter kernel with NumPy, pandas, SciPy, scikit-learn, imbalanced-learn, and Matplotlib installed. The dataset manifest records package versions used by the exported run.
2. Use the original Random Forest input copies. Place both CSVs next to either benchmark notebook or set `NB_BENCHMARK_DATA_DIR` to their directory before running the setup cell. The notebook can also find the local project dataset mirror when present.
3. Run the appended **Naive Bayes 80/20 held-out benchmark** section in order. The first run writes to `nb_heldout_results/`. Later runs use `runs/<run_id>/` for CSVs and `plots/<run_id>/` for figures under that directory.

| Artifact | Contents |
|---|---|
| [Dataset manifest](nb_heldout_results/nb_dataset_manifest.csv) | Dataset fingerprints, split settings, CV fold counts, sampling cap, training thread limit, and package versions |
| [Min5 split](nb_heldout_results/nb_threshold5_split_indices.csv) and [Min10 split](nb_heldout_results/nb_threshold10_split_indices.csv) | Zero-based CSV row positions, partition order, sample IDs, accessions when available, species labels, and validation fold assignments for training rows |
| [Min5 class labels](nb_heldout_results/nb_threshold5_class_labels.csv) and [Min10 class labels](nb_heldout_results/nb_threshold10_class_labels.csv) | Species label to probability column mappings |
| `nb_Threshold{5,10}_{Original,SMOTE,KDE}_heldout_predictions.csv` | Six exports of test identifiers, true and predicted labels, and per-species probabilities |
| [Training class distributions](nb_heldout_results/nb_training_class_distributions.csv) | Per-experiment species counts before and after sampling the final training split |
| [Figures](nb_heldout_results/plots/) | Seventeen 300 DPI PNGs. Held-out metric comparisons, confusion matrices, and OvR ROC and precision–recall curves use the 20% test results. Runtime and class distribution plots describe training. The CV Macro F1 figure uses training-partition validation folds. |

`Sample_ID` uses the SHA-256 hash of the species and sequence record plus its occurrence number. The split exports also retain source accession when available for cross-model joins.

---

# Historical full-dataset tuning audit

Sections 1–13 document the original tuning cells and outputs. The historical sampling, results, and execution order below apply to that archived workflow.

## 1. Experiment Overview

### Purpose of the Experiment
The primary purpose of this experiment is to establish a foundational classical machine learning baseline for **diatom species taxonomical classification from raw genomic DNA sequences**. The experiment evaluates probabilistic Naive Bayes classifiers under severe class imbalance and assesses the efficacy of synthetic oversampling techniques on high-dimensional genomic sequence representations.

### Role of Naive Bayes in the Classical ML Benchmark
Within the broader classical benchmarking suite of the project (which includes ensemble tree-based models such as XGBoost and Random Forest), Naive Bayes serves as the **parsimonious, generative probabilistic baseline**:
- It tests whether strong, conditionally independent feature assumptions ($P(X \mid Y) = \prod P(X_j \mid Y)$) provide competitive classification accuracy and generalization on high-dimensional $k$-mer frequency data without the computational overhead of gradient-boosted trees.
- It provides a low-variance, highly interpretable comparison point to evaluate whether complex non-linear feature interactions captured by models like XGBoost are strictly necessary for taxonomic identification.
- It evaluates two distinct statistical generative models: Gaussian Naive Bayes (`GaussianNB`, assuming continuous normal feature densities) and Multinomial Naive Bayes (`MultinomialNB`, assuming discrete or pseudo-count multinomially distributed feature frequencies).

### Prediction Task
- **Task:** Supervised multiclass taxonomic classification at the **species level**.
- **Input:** Single raw DNA sequence strings.
- **Output:** Predicted diatom species label among 279 candidate species (Threshold 5) or 97 candidate species (Threshold 10).

### Dataset Being Analyzed
The experiment evaluates two datasets:
1. `merged_min5.csv`: Sequences from species having at least 5 sequence occurrences.
2. `merged_min10.csv`: Sequences from species having at least 10 sequence occurrences.

### Overall Experimental Objective
The experiment is structured as a $2 \times 3$ factorial design comprising 6 distinct benchmark configurations:
- 2 dataset filtering thresholds (Threshold 5 vs. Threshold 10)
- 3 class-imbalance sampling treatments:
  1. **Original:** Native, unmitigated imbalanced distribution.
  2. **SMOTE:** Synthetic Minority Over-sampling Technique.
  3. **KDE:** Feature-wise 1D Kernel Density Estimation oversampling.

The goal is to determine the optimal Naive Bayes architecture and hyperparameter configuration for each scenario, evaluate whether synthetic oversampling improves macro-averaged classification performance, and establish standardized baseline metrics (Macro F1, Macro Precision, Macro Recall, Accuracy, Balanced Accuracy, MCC, ROC AUC).

---

## 2. Dataset

### Dataset Source and Provenance
- **Files Loaded in Notebook:** `merged_min5.csv` and `merged_min10.csv` via `pd.read_csv()`.
- **Repository Provenance:** External to this specific notebook, project documentation (`data_extraction/genbank_bold_french/README.md`) indicates these datasets originate from a consolidated multi-database extraction merging **NCBI GenBank**, **BOLD Systems**, and the **French Diat.barcode** repository of diatom barcode marker sequences (primarily *rbcL*, *SSU* / 18S). The notebook itself assumes these pre-filtered CSV files are present in the working directory.

### Number of Observations and Target Classes
| Attribute | Threshold 5 (`merged_min5.csv`) | Threshold 10 (`merged_min10.csv`) |
|---|:---:|:---:|
| **Total Rows / Observations ($N$)** | 3,665 | 2,482 |
| **Target Classes / Species ($C$)** | 279 unique species | 97 unique species |
| **Minimum Class Size** | 5 sequences | 10 sequences |
| **Maximum Class Size** | 228 sequences | 228 sequences |
| **Imbalance Ratio ($N_{max} / N_{min}$)** | $228 / 5 = 45.6 : 1$ | $228 / 10 = 22.8 : 1$ |
| **Average Sequences per Class** | $\approx 13.14$ | $\approx 25.59$ |

### Features and Dimensionality
- **Number of Features ($D$):** 256 continuous numerical features.
- **Feature Identity:** Relative frequencies of all $4^4 = 256$ possible DNA tetranucleotides (4-mers) constructed over the canonical alphabet $\mathcal{A} = \{\text{'A'}, \text{'T'}, \text{'G'}, \text{'C'}\}$.
- **Feature Type:** Floating-point continuous values (`float64`), bounded in $[0.0, 1.0]$.
- **Target Variable:** Column `'Species'` (taxonomic species nomenclature as strings).
- **Sequence Column:** Column `'Sequence'` (raw nucleotide strings).

### Filtering and Selection Criteria
- **In-Notebook Filtering:** None. The notebook ingests all rows from the CSVs as-is. No sequences are filtered out by length, quality score, or taxonomic rank within the notebook code.
- **Historical Feature Selection:** All 256 4-mers are retained. The historical feature encoding and samplers use no PCA.
- **Historical Missing-Value Handling:** The tuning cells assume complete sequences and species labels.

---

## 3. Data Preprocessing

The preprocessing pipeline occurs in strict chronological order as defined in Cell 1 and executed in `run_experiment`:

```
Raw CSV Row (Sequence String, Species String)
                    │
                    ▼ Step 1
           Case Standardization (seq.upper())
                    │
                    ▼ Step 2
   Total Sliding Windows Calculation (len(seq) - k + 1)
                    │
                    ▼ Step 3
       Canonical 4-mer Sliding Window Tally
                    │
                    ▼ Step 4
      L1 Relative Frequency Normalization (tally / total)
                    │
                    ▼ Step 5
    Target Label Encoding (LabelEncoder: 0 to C-1)
                    │
   [ Cross-Validation Partitioning: Stratified 5-Fold ]
                    │
                    ▼ Step 6 (Conditional)
 Min-Max Feature Scaling (Only if MultinomialNB, fitted on X_tr)
```

### Detailed Operational Breakdown

#### Step 1: Case Standardization
- **Operation:** `seq = seq.upper()` applied element-wise inside `encode_sequences`.
- **Purpose:** Ensures uniform matching of nucleotide characters regardless of upstream FASTA casing (e.g., soft-masked lowercase letters).
- **Application:** Applied to the full sequence Series before feature construction.
- **CV Timing:** Applied before cross-validation (deterministic, sequence-independent string operation).

#### Step 2 & 3: Sliding-Window Tetranucleotide Counting
- **Operation:**
  ```python
  total = len(seq) - k + 1
  if total <= 0:
      continue
  for j in range(total):
      km = seq[j:j + k]
      if km in vocab_index:
          X[i, vocab_index[km]] += 1
  ```
- **Purpose:** Extracts localized sub-sequence composition. A window of size $k=4$ slides across the sequence with step size 1.
- **Handling of Degenerate Bases:** If a 4-mer contains ambiguous or degenerate IUPAC nucleotide codes (e.g., `N`, `R`, `Y`, `W`, `S`, `M`, `K`), it fails the membership check `km in vocab_index` and is ignored (tally is not incremented).
- **Application:** Applied to every observation in `df['Sequence']`.
- **CV Timing:** Applied before cross-validation (deterministic local transformation).

#### Step 4: Relative Frequency Normalization
- **Operation:** `X[i] /= total`
- **Purpose:** Converts raw tetranucleotide occurrence counts into relative frequencies, normalizing for sequence length variations across biological reads:
  $$\sum_{j=1}^{256} X_{i,j} \le 1.0$$
  (The sum is strictly $< 1.0$ if the sequence contains ambiguous IUPAC bases).
- **Application:** Applied row-by-row to the full feature matrix $X$.
- **CV Timing:** Applied before cross-validation (sample-independent row operation; no cross-sample statistics involved).

#### Step 5: Target Label Encoding
- **Operation:**
  ```python
  le = LabelEncoder()
  y = le.fit_transform(df[TARGET_COL])
  classes = np.arange(len(le.classes_))
  ```
- **Purpose:** Maps categorical taxonomic species names into zero-indexed integer targets $y \in \{0, 1, \dots, C-1\}$.
- **Application:** Applied to the full target Series (`df['Species']`).
- **CV Timing:** Applied before cross-validation. (Because `LabelEncoder` is a deterministic 1-to-1 string-to-integer mapping of class names without numerical properties, it transfers no feature distribution information across folds).

#### Step 6: Conditional Min-Max Scaling (Model-Dependent)
- **Operation:**
  ```python
  if model_name == 'MultinomialNB':
      scaler = MinMaxScaler()
      X_tr_fit = scaler.fit_transform(X_tr)
      X_val_fit = scaler.transform(X_val)
  else:
      X_tr_fit = X_tr
      X_val_fit = X_val
  ```
- **Purpose:** `MultinomialNB` in scikit-learn requires non-negative feature values and traditionally models discrete count data. While relative frequencies are already non-negative ($[0, 1]$), `MinMaxScaler` scales each feature column individually between 0.0 and 1.0 based on that feature's minimum and maximum values in the training fold. For `GaussianNB`, scaling is omitted; it operates on raw relative frequencies.
- **Application:** Applied conditionally per candidate inside the inner fold loop.
- **CV Timing:** **Strictly within cross-validation.** The scaler is fitted solely on the training fold (`X_tr`) and applied to transform the validation fold (`X_val`), preventing cross-fold scaling leakage.

---

## 4. Experimental Design

### Cross-Validation Strategy
- **Validation Protocol:** 5-Fold Stratified Cross-Validation (`StratifiedKFold`).
- **Configuration:**
  - `n_splits = 5`
  - `shuffle = True`
  - `random_state = 42`
- **Stratification:** Preserves the relative class proportions across all 5 folds to ensure that rare species (e.g., classes with only 5 samples in Threshold 5) have representation across folds (typically 4 training samples and 1 validation sample per fold).
- **Repetitions:** Single run (no repeated cross-validation).

### Train / Test Organization
- **Historical Evaluation:** Full-dataset stratified CV supplied both the candidate-selection and reporting scores.
- All evaluation metrics are derived directly from the validation folds of the 5-fold cross-validation split.

### Hyperparameter Search and Optimization
- **Optimization Strategy:** Exhaustive Grid Search over a discrete parameter grid for each model family.
- **Candidates Evaluated per Experiment:** Exactly 15 candidate configurations:
  - 7 candidates for `GaussianNB`
  - 8 candidates for `MultinomialNB`
- **Execution Architecture:**
  - The outer loop iterates over candidate configurations.
  - The inner loop iterates over the 5 cross-validation folds.
  - For each candidate, the model is trained and evaluated across all 5 folds.
  - Validation metrics are collected per fold and averaged using `np.nanmean`.
- **Scoring Objective:** **Macro F1-Score (`f1_macro`)**.
- **Model Selection Procedure:**
  - The best configuration within each model family is selected via:
    `best = sub.loc[sub['f1_macro'].idxmax()]`
  - The overall best model for the experiment is selected via:
    `overall_best = results_df.loc[results_df['f1_macro'].idxmax()]`

---

## 5. Class Imbalance and Sampling

The benchmark systematically evaluates three sampling conditions across both datasets ($2 \times 3 = 6$ experiments):

```
                        ┌─────────────────────────────────────────┐
                        │   Training Fold (X_tr, y_tr) Partition  │
                        └────────────────────┬────────────────────┘
                                             │
            ┌────────────────────────────────┼────────────────────────────────┐
            ▼                                ▼                                ▼
   Condition 1: Original            Condition 2: SMOTE               Condition 3: KDE
   No resampling applied.           imblearn SMOTE(k=1).             1D Gaussian KDE per feature.
   Natural class distribution       All minority classes expanded    All minority classes expanded
   preserved as-is.                 to the fold majority count.     to the fold majority count.
```

### 1. Original (No Oversampling)
- **Experiments:** Experiment 1 (Threshold 5) and Experiment 4 (Threshold 10).
- **Implementation:** `X_tr` and `y_tr` are passed directly to the model training step without modification.
- **Class Characteristics:** Retains the empirical distribution of the training fold.

### 2. SMOTE (Synthetic Minority Over-sampling Technique)
- **Experiments:** Experiment 2 (Threshold 5) and Experiment 5 (Threshold 10).
- **Implementation:** `imblearn.over_sampling.SMOTE` with fixed seed `random_state=42`.
- **Timing Relative to CV:** Executed **strictly within each cross-validation training fold** (`X_tr, y_tr`). Validation folds (`X_val, y_val`) are never oversampled.
- **Classes Affected:** SMOTE raises each minority class to the majority class count in the training fold.
- **Neighborhood Size Logic:**
  ```python
  min_samples = np.bincount(y_tr).min()
  k_neighbors = max(1, min(1, min_samples - 1))
  smote = SMOTE(k_neighbors=k_neighbors, random_state=RANDOM_STATE)
  X_tr, y_tr = smote.fit_resample(X_tr, y_tr)
  ```
- **Code Characteristic:** The mathematical term `max(1, min(1, min_samples - 1))` evaluates to **exactly 1** whenever `min_samples >= 2`. In 5-fold CV under Threshold 5, `min_samples` in training folds is $\ge 4$. Consequently, `k_neighbors` is **hardcoded to $k=1$** across all folds, performing 1-nearest-neighbor linear interpolation.

### 3. KDE (Kernel Density Estimation) Oversampling
- **Experiments:** Experiment 3 (Threshold 5) and Experiment 6 (Threshold 10).
- **Implementation:** Custom utility function `kde_oversample(X_train, y_train, random_state=42)`.
- **Timing Relative to CV:** Executed **strictly within each cross-validation training fold**.
- **Classes Affected:** All minority classes are expanded to match `max_count = counts.max()`.
- **Mathematical & Algorithmic Procedure:**
  - For each minority class $c$ with count $cnt < max\_count$:
    - Required synthetic samples: $n\_needed = max\_count - cnt$.
    - If the class has fewer than 2 samples ($X_{cls}.shape[0] < 2$), it replicates the single sample via `np.tile(X_cls, (n_needed, 1))`.
    - If the class has $\ge 2$ samples, it generates synthetic samples by treating all 256 features as **independent 1-dimensional marginal distributions**:
      - For each feature column $j \in \{0, \dots, 255\}$:
        - If feature variance is negligible ($\text{std} < 10^{-8}$), fills synthetic rows with the constant value.
        - Otherwise, fits a 1D Gaussian KDE: `gaussian_kde(feat_vals, bw_method='scott')`.
        - Draws $n\_needed$ samples: `kde.resample(n_needed, seed=rng)[0]`.
        - Exception fallback: If KDE fails, samples from a normal distribution: $\mathcal{N}(\mu, \sigma^2)$.
        - Values are clipped to $[0.0, 1.0]$: `np.clip(sampled, 0.0, 1.0)`.
      - Horizontally stacks the 256 synthetic feature columns (`np.column_stack`).
    - Appends synthetic samples to the training fold.
- **Key Implementation Difference:** Unlike the XGBoost benchmark (which performed PCA dimensionality reduction before multivariate KDE and re-normalized rows to sum to 1), this Naive Bayes KDE implementation treats features as completely independent 1D distributions without PCA and without row-wise sum-to-one re-normalization.

---

## 6. Naive Bayes Model

### Algorithms and Classes
1. **Gaussian Naive Bayes:** `sklearn.naive_bayes.GaussianNB`
2. **Multinomial Naive Bayes:** `sklearn.naive_bayes.MultinomialNB`

### Mathematical Formulations and Assumptions

#### Core Naive Bayes Principle
Both models apply Bayes' theorem to compute the posterior class probability:
$$P(Y = c \mid X) = \frac{P(Y = c) \prod_{j=1}^{256} P(X_j \mid Y = c)}{P(X)}$$
Both models assume that all 256 tetranucleotide features are **conditionally independent** given the species class label:
$$P(X_1, X_2, \dots, X_{256} \mid Y = c) = \prod_{j=1}^{256} P(X_j \mid Y = c)$$

#### GaussianNB Formulation
Assumes that feature values $X_j$ within class $c$ follow a univariate normal distribution:
$$P(X_j \mid Y = c) = \frac{1}{\sqrt{2\pi \sigma_{cj}^2}} \exp\left( -\frac{(X_j - \mu_{cj})^2}{2\sigma_{cj}^2} \right)$$
- **Tuned Hyperparameter:** `var_smoothing` (additive portion of the largest feature variance added to all variances to prevent zero-variance division):
  $$\sigma_{cj}^2 \leftarrow \sigma_{cj}^2 + \epsilon \cdot \max_{j}(\sigma^2)$$
- **Search Grid:** 7 values: `[1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]` (scikit-learn default: `1e-9`).
- **Fixed Parameters:** `priors=None` (empirical class priors estimated from training fold counts).

#### MultinomialNB Formulation
Assumes feature vectors are multinomially distributed:
$$P(X \mid Y = c) \propto \prod_{j=1}^{256} \theta_{cj}^{X_j}$$
where feature probabilities $\theta_{cj}$ are estimated with additive (Laplace/Lidstone) smoothing:
$$\hat{\theta}_{cj} = \frac{N_{cj} + \alpha}{N_c + \alpha D}$$
where $N_{cj} = \sum_{i \in c} X_{ij}$ is the sum of feature $j$ across class $c$, $N_c = \sum_{j=1}^D N_{cj}$, and $D=256$.
- **Tuned Hyperparameter:** `alpha` (additive smoothing parameter).
- **Search Grid:** 8 values: `[0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]` (scikit-learn default: `1.0`).
- **Fixed Parameters:** `fit_prior=True`, `class_prior=None`.

### Model Tuning and Selection Summary
Across all 6 experiments, exactly 15 candidate parameterizations (7 GaussianNB + 8 MultinomialNB) were trained and evaluated across all 5 folds. The final configuration selected in each experiment was determined strictly by the highest 5-fold average `f1_macro`.

---

## 7. Complete Pipeline

### End-to-End Pipeline Schematic

```
Raw CSV Dataset (merged_min5.csv / merged_min10.csv)
  │
  ▼
[encode_sequences]
  │  1. Sequence case normalization (seq.upper())
  │  2. Sliding window 4-mer counting over {A, T, G, C} (step = 1)
  │  3. L1 normalization: X[i] /= total (relative frequencies)
  ▼
Feature Matrix X (N, 256) and Encoded Targets y (N,) via LabelEncoder
  │
  ▼
StratifiedKFold Cross-Validation (5 Folds, shuffle=True, random_state=42)
  │
  ├─────────────────────────────────────────────────────────────┐
  │ For each candidate in Grid (7 GaussianNB + 8 MultinomialNB):│
  │   │                                                         │
  │   ▼ Outer Candidate Loop                                    │
  │   For each Fold (Fold 1 to Fold 5):                         │
  │     │                                                       │
  │     ├─ Partition into (X_tr, y_tr) and (X_val, y_val)       │
  │     │                                                       │
  │     ├─ [In-Fold Oversampling]                               │
  │     │    • Original: Pass through unchanged                 │
  │     │    • SMOTE: imblearn SMOTE(k=1, seed=42) on X_tr      │
  │     │    • KDE: 1D Gaussian KDE feature-wise on X_tr        │
  │     │                                                       │
  │     ├─ [Conditional Feature Scaling]                        │
  │     │    • If MultinomialNB: MinMaxScaler fitted on X_tr,   │
  │     │      applied to X_val                                 │
  │     │    • If GaussianNB: Unscaled raw frequencies          │
  │     │                                                       │
  │     ├─ [Model Training]                                     │
  │     │    • clf.fit(X_tr_fit, y_tr)                          │
  │     │                                                       │
  │     ├─ [Inference on Validation Fold]                       │
  │     │    • y_pred = clf.predict(X_val_fit)                  │
  │     │    • y_proba = clf.predict_proba(X_val_fit)           │
  │     │    • Align y_proba to global class space: full_proba  │
  │     │                                                       │
  │     └─ [Fold Metrics Computation]                           │
  │          • Acc, Prec (Macro), Rec (Macro), F1 (Macro),      │
  │            BalAcc, MCC, ROC AUC                             │
  │                                                             │
  │   ▼ Candidate Aggregation                                   │
  │   Average fold metrics via np.nanmean across 5 folds        │
  │   Record candidate evaluation row                           │
  │                                                             │
  └─────────────────────────────────────────────────────────────┘
  │
  ▼
Export Experiment Candidate Evaluation CSV (tuning_results_exp*.csv)
  │
  ▼
Log Best Candidate per Model & Overall Best by F1 (Macro)
  │
  ▼
Assemble Cross-Experiment Summary Table (Cell 8)
```

### Detailed Textual Pipeline Description

1. **Data Ingestion:** The designated dataset (`merged_min5.csv` or `merged_min10.csv`) is read from disk.
2. **Feature Extraction:** Raw DNA sequences are vectorized into a $256$-dimensional feature matrix $X \in \mathbb{R}^{N \times 256}$ by sliding a 4-base window across each sequence and dividing canonical 4-mer counts by the total sliding-window count, including ambiguous windows. Non-canonical bases are excluded from canonical counts.
3. **Target Vectorization:** Taxonomic species names are converted to integer targets $y \in [0, C-1]$ using `LabelEncoder`.
4. **Cross-Validation Setup:** A 5-fold `StratifiedKFold` object is initialized with seed 42.
5. **Candidate Parameter Generation:** A list of 15 candidate model-parameter tuples is compiled.
6. **Inner Cross-Validation Loop:** For each candidate:
   - For each fold split:
     - The training partition $(X_{tr}, y_{tr})$ is resampled according to the experiment's sampling treatment (`original`, `smote`, or `kde`). Validation data $(X_{val}, y_{val})$ remains untouched.
     - If the model is `MultinomialNB`, a `MinMaxScaler` is fitted on $X_{tr}$ and transforms both $X_{tr}$ and $X_{val}$. If `GaussianNB`, features remain unscaled.
     - The model is fitted on the processed training fold.
     - Discrete predictions `y_pred` and predicted probabilities `y_proba` are generated for $X_{val}$.
     - Probabilities are mapped into an aligned matrix `full_proba` of shape $(N_{val}, C)$ matching global class indices.
     - Seven classification metrics are computed on the validation fold.
   - Metrics are averaged across the 5 folds using `np.nanmean`.
   - The candidate's mean metrics are appended to the experiment results table.
7. **Export:** The full candidate evaluation table is saved to a CSV file (`tuning_results_exp*.csv`).
8. **Summary:** The highest-performing configuration for each model family and the overall best configuration are printed.

---

## 8. Evaluation Methodology

### Metrics Evaluated in the Notebook
The notebook calculates exactly seven performance metrics per validation fold via `compute_metrics`:

| Metric Name | Mathematical Definition | Averaging Strategy | Implementation Function |
|---|---|---|---|
| **Accuracy** | $\frac{\sum_{i=1}^N \mathbb{I}(y_i = \hat{y}_i)}{N}$ | Overall (Micro) | `sklearn.metrics.accuracy_score` |
| **Precision (Macro)** | $\frac{1}{C} \sum_{c=1}^C \frac{TP_c}{TP_c + FP_c}$ | Unweighted Macro | `precision_score(..., average='macro', zero_division=0)` |
| **Recall (Macro)** | $\frac{1}{C} \sum_{c=1}^C \frac{TP_c}{TP_c + FN_c}$ | Unweighted Macro | `recall_score(..., average='macro', zero_division=0)` |
| **F1-Score (Macro)** | $\frac{1}{C} \sum_{c=1}^C \frac{2 \cdot P_c \cdot R_c}{P_c + R_c}$ | Unweighted Macro | `f1_score(..., average='macro', zero_division=0)` |
| **Balanced Accuracy** | $\frac{1}{C} \sum_{c=1}^C \text{Recall}_c$ | Unweighted Macro | `sklearn.metrics.balanced_accuracy_score` |
| **Matthews Correlation Coefficient (MCC)** | Multiclass generalization of Pearson correlation between true and predicted binary indicator matrices | Multiclass matrix correlation | `sklearn.metrics.matthews_corrcoef` |
| **ROC AUC** | $\frac{1}{C} \sum_{c=1}^C \text{AUC}(\text{Class } c \text{ vs. Rest})$ | Macro One-vs-Rest (OvR) | `roc_auc_score(..., multi_class='ovr', average='macro', labels=classes)` |

### Relevance of Metrics to the Taxonomic Classification Task
- **Macro F1, Precision, and Recall:** In datasets with severe class imbalance ($45.6:1$ ratio), standard Accuracy is dominated by abundant species. Unweighted Macro averages give equal weight to every species, penalizing models that sacrifice rare species to maximize majority accuracy.
- **MCC:** Recognized as one of the most robust single-value summary metrics for multiclass imbalanced genomic benchmarks, providing an accurate correlation measure even when class sizes differ by orders of magnitude.
- **ROC AUC (OvR):** Measures the ranking capability of predicted class probabilities across all candidate species.

### Evaluation Artifacts Analysis
- **Fold-Level Evaluation:** Computed internally per fold, but individual fold scores are **not saved or exported**.
- **Aggregate Evaluation:** Arithmetic mean across the 5 folds (`np.nanmean`) is logged and exported.
- **Historical Statistical Reporting:** The tuning cells export fold means. The current benchmark reports fold scores and standard deviations in the separate CV exports above.
- **Figures:** Confusion matrices, ROC curves, and precision–recall curves appear in the appended 80/20 benchmark.
- **Probability Calibration Analysis:** **Not performed.**
- **Post-Hoc Threshold Optimization:** **Not performed.**

---

## 9. Results Generated by the Notebook

The following tables document the exact, complete numerical results recorded in the execution streams of `nb_benchmark.ipynb`.

### Table 9.1: Overall Best Configuration per Experiment

| Exp ID | Dataset | Threshold | Sampling Strategy | Winning Model | Optimal Hyperparameter | F1 (Macro) | Accuracy | Balanced Accuracy | MCC | ROC AUC |
|:---:|---|:---:|---|---|---|:---:|:---:|:---:|:---:|:---:|
| **1** | `merged_min5.csv` | 5 | Original | **MultinomialNB** | `alpha = 0.01` | **0.8046** | 0.8693 | 0.8194 | 0.8677 | 0.9954 |
| **2** | `merged_min5.csv` | 5 | SMOTE | **MultinomialNB** | `alpha = 0.1` | **0.8135** | 0.8568 | 0.8458 | 0.8552 | 0.9942 |
| **3** | `merged_min5.csv` | 5 | KDE | **MultinomialNB** | `alpha = 0.1` | **0.8271** | 0.8619 | 0.8586 | 0.8605 | 0.9949 |
| **4** | `merged_min10.csv` | 10 | Original | **GaussianNB** | `var_smoothing = 0.001` | **0.8801** | 0.9037 | 0.8836 | 0.9015 | 0.9847 |
| **5** | `merged_min10.csv` | 10 | SMOTE | **GaussianNB** | `var_smoothing = 0.001` | **0.8727** | 0.9009 | 0.8700 | 0.8985 | 0.9805 |
| **6** | `merged_min10.csv` | 10 | KDE | **GaussianNB** | `var_smoothing = 0.001` | **0.8849** | 0.9037 | 0.8929 | 0.9015 | 0.9889 |

---

### Table 9.2: Best Configuration per Model Family per Experiment

| Exp ID | Condition | GaussianNB Best Config | GNB F1 | GNB Acc | GNB BalAcc | GNB MCC | GNB AUC | MultinomialNB Best Config | MNB F1 | MNB Acc | MNB BalAcc | MNB MCC | MNB AUC |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|
| **1** | T5 Original | `var_smoothing=0.001` | 0.7944 | 0.8538 | 0.8091 | 0.8523 | 0.9645 | `alpha=0.01` | **0.8046** | **0.8693** | **0.8194** | **0.8677** | **0.9954** |
| **2** | T5 SMOTE | `var_smoothing=0.001` | 0.7625 | 0.8341 | 0.7690 | 0.8329 | 0.9522 | `alpha=0.1` | **0.8135** | **0.8568** | **0.8458** | **0.8552** | **0.9942** |
| **3** | T5 KDE | `var_smoothing=0.001` | 0.8111 | 0.8592 | 0.8290 | 0.8578 | 0.9716 | `alpha=0.1` | **0.8271** | **0.8619** | **0.8586** | **0.8605** | **0.9949** |
| **4** | T10 Original | `var_smoothing=0.001` | **0.8801** | 0.9037 | **0.8836** | 0.9015 | 0.9847 | `alpha=0.001` | 0.8745 | **0.9150** | 0.8754 | **0.9127** | **0.9983** |
| **5** | T10 SMOTE | `var_smoothing=0.001` | **0.8727** | **0.9009** | 0.8700 | **0.8985** | 0.9805 | `alpha=0.1` | 0.8721 | 0.8956 | **0.8915** | 0.8933 | **0.9982** |
| **6** | T10 KDE | `var_smoothing=0.001` | **0.8849** | 0.9037 | 0.8929 | 0.9015 | 0.9889 | `alpha=0.01` | 0.8801 | **0.9069** | **0.8975** | **0.9047** | **0.9983** |

---

### Table 9.3: Full Hyperparameter Tuning Trajectories (All 15 Candidates Across 6 Experiments)

#### A. GaussianNB (`var_smoothing` Grid)
| `var_smoothing` | Exp 1 (T5 Orig) | Exp 2 (T5 SMOTE) | Exp 3 (T5 KDE) | Exp 4 (T10 Orig) | Exp 5 (T10 SMOTE) | Exp 6 (T10 KDE) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `1e-09` | 0.6914 | 0.6555 | 0.6993 | 0.8280 | 0.8215 | 0.8239 |
| `1e-08` | 0.6906 | 0.6556 | 0.6991 | 0.8290 | 0.8212 | 0.8250 |
| `1e-07` | 0.6923 | 0.6530 | 0.6989 | 0.8286 | 0.8215 | 0.8273 |
| `1e-06` | 0.6890 | 0.6509 | 0.6970 | 0.8278 | 0.8192 | 0.8283 |
| `1e-05` | 0.6896 | 0.6510 | 0.6983 | 0.8287 | 0.8164 | 0.8288 |
| `0.0001` | 0.7165 | 0.6911 | 0.7364 | 0.8471 | 0.8428 | 0.8547 |
| `0.001` | **0.7944** | **0.7625** | **0.8111** | **0.8801** | **0.8727** | **0.8849** |

#### B. MultinomialNB (`alpha` Grid)
| `alpha` | Exp 1 (T5 Orig) | Exp 2 (T5 SMOTE) | Exp 3 (T5 KDE) | Exp 4 (T10 Orig) | Exp 5 (T10 SMOTE) | Exp 6 (T10 KDE) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `0.001` | 0.8030 | 0.8025 | 0.8172 | **0.8745** | 0.8713 | 0.8786 |
| `0.01` | **0.8046** | 0.8086 | 0.8238 | 0.8733 | 0.8689 | **0.8801** |
| `0.1` | 0.7921 | **0.8135** | **0.8271** | 0.8722 | **0.8721** | 0.8765 |
| `0.5` | 0.6719 | 0.8111 | 0.8190 | 0.8390 | 0.8699 | 0.8785 |
| `1.0` | 0.5340 | 0.8080 | 0.8154 | 0.7974 | 0.8688 | 0.8784 |
| `2.0` | 0.3227 | 0.8026 | 0.8123 | 0.7172 | 0.8675 | 0.8769 |
| `5.0` | 0.1163 | 0.7924 | 0.8036 | 0.3934 | 0.8642 | 0.8724 |
| `10.0` | 0.0392 | 0.7860 | 0.7880 | 0.1814 | 0.8616 | 0.8591 |

---

## 10. Reproducibility

### Exact Environment and Libraries
- **Python Version:** 3.13.5
- **Key Python Packages:**
  - `numpy`
  - `pandas`
  - `scipy` (`scipy.stats.gaussian_kde`)
  - `scikit-learn` (`GaussianNB`, `MultinomialNB`, `StratifiedKFold`, `MinMaxScaler`, `LabelEncoder`, metrics)
  - `imbalanced-learn` (`imblearn.over_sampling.SMOTE`)

### Random Seeds and Determinism
- `RANDOM_STATE = 42`:
  - Enforced in `StratifiedKFold(..., random_state=42)`
  - Enforced in `SMOTE(..., random_state=42)`
  - Enforced in `kde_oversample(..., random_state=42)` via `rng = np.random.RandomState(42)`

### Dataset Ingestion Requirements
- Path references in code assume working directory execution:
  - `'merged_min5.csv'`: exactly 3,665 rows, columns `'Sequence'` and `'Species'`.
  - `'merged_min10.csv'`: exactly 2,482 rows, columns `'Sequence'` and `'Species'`.

### Execution Order Dependency
- In the notebook, Cell 8 depends on the global variables `results_exp1`, `results_exp2`, `results_exp3`, `results_exp4`, `results_exp5`, and `results_exp6`.
- **Reproducibility Caveat:** All experiment cells (Cells 2, 3, 4, 5, 6, 7) must complete execution before Cell 8 is triggered to prevent the runtime `NameError`.

---

## 11. Methodological Considerations

### A. Confirmed Implementation Details
1. **Oversampling Confined to Training Folds:** Both SMOTE and KDE oversampling are executed exclusively on $(X_{tr}, y_{tr})$ inside the cross-validation fold loop. Validation folds are strictly preserved in their natural, un-augmented state.
2. **Scaler Hygiene:** `MinMaxScaler` for `MultinomialNB` is fitted strictly on the training partition and applied to the validation partition.
3. **Macro-Averaging Focus:** The optimization objective and primary reporting metric is unweighted Macro F1, reflecting standard practice for multiclass classification under severe class imbalance.
4. **Deterministic Feature Construction:** Tetranucleotide sliding window extraction is completely deterministic and stateless.

### B. Potential Concerns
1. **Hyperparameter Selection Bias (Lack of Outer Test Set / Nested CV):**
   The notebook evaluates grid candidates across a single 5-fold CV, selects the candidate maximizing mean validation Macro F1, and reports that exact score as the benchmark performance. Because hyperparameter tuning and model evaluation are performed on the same cross-validation splits, the reported metrics reflect an **optimistic selection bias**. True generalization performance should ideally be validated on an independent held-out test split or via nested cross-validation ($5 \times 5$).
2. **Feature Distortion via `MinMaxScaler` on MultinomialNB:**
   Relative k-mer frequencies inherently sum to $\le 1.0$. Column-wise Min-Max scaling alters the relative weighting across features: rare k-mers whose maximum empirical frequency is small (e.g. 0.001) are rescaled to 1.0, artificially inflating their relative influence in the multinomial likelihood calculation. While this empirical trick yielded strong benchmark scores, it deviates from the formal multinomial event model assumption.
3. **Hardcoded SMOTE $k=1$ Nearest Neighbor:**
   The parameterization `k_neighbors = max(1, min(1, min_samples - 1))` forces $k=1$ across all folds. SMOTE with 1-NN generates synthetic samples strictly along the single 1D chord connecting each minority instance to its nearest neighbor. In a 256-dimensional feature space, synthesizing dozens of samples along 1D chords creates localized linear artifacts and increases the risk of overfitting.
4. **Independent 1D KDE Feature Generation:**
   `kde_oversample` estimates 256 independent univariate marginal densities. DNA tetranucleotides physically overlap by 3 base pairs along the sequence, creating strong intrinsic covariance. Independent 1D sampling ignores this covariance structure and can produce synthetic frequency profiles that violate physical sequence overlap constraints.
5. **Hyperparameter Boundary Saturation (`GaussianNB`):**
   In all 6 experiments, `GaussianNB` achieved its highest performance at `var_smoothing = 0.001`, which was the upper bound of the tested search grid (`[1e-9, ..., 1e-3]`). The search grid was not expanded to determine whether higher variance smoothing (e.g., $10^{-2}, 10^{-1}$) would yield further improvements.
6. **Absence of Uncertainty Intervals:**
   Metrics are aggregated solely via arithmetic means. Fold-level standard deviations or confidence intervals are omitted, obscuring the stability and variance of the models across folds.

### C. Things That Cannot Be Determined From the Notebook
1. **Exact Genomic Markers:** The notebook does not record which gene regions (e.g., *rbcL*, *18S* / *SSU*, *ITS*) are present in `merged_min5.csv` and `merged_min10.csv`.
2. **Sequence Quality & Length Distributions:** The notebook does not inspect sequence length variance, read quality, or the proportion of ambiguous IUPAC bases.
3. **Upstream Filtering Logic:** The exact filtering scripts and criteria used to construct `merged_min5.csv` and `merged_min10.csv` from raw repositories are not defined within this notebook.

---

## 12. Paper-Relevant Methodology Summary

*The following synthesis provides a concise, formal description of the Naive Bayes benchmark suitable for direct adaptation into the Methods section of a scientific manuscript.*

> ### Historical full-dataset Naive Bayes tuning
> 
> To establish a generative probabilistic baseline for diatom taxonomic classification, we evaluated Gaussian Naive Bayes (`GaussianNB`) and Multinomial Naive Bayes (`MultinomialNB`) classifiers across two class-frequency filtering thresholds: species with at least 5 sequence occurrences ($N = 3,665$, $C = 279$) and species with at least 10 occurrences ($N = 2,482$, $C = 97$). Raw genomic DNA sequences were vectorized into fixed 256-dimensional numerical representations by computing the relative frequencies of all canonical tetranucleotides ($k=4$) over the alphabet $\{A, T, G, C\}$ using a sliding window of step size 1; non-canonical IUPAC characters were excluded from canonical frequency tallies.
> 
> Model evaluation and hyperparameter selection were conducted using a 5-fold Stratified Cross-Validation protocol (`random_state=42`). To mitigate severe class imbalance (up to $45.6:1$), three distinct sampling treatments were evaluated: (1) an unadjusted original baseline, (2) Synthetic Minority Over-sampling Technique (SMOTE), and (3) feature-wise 1D Gaussian Kernel Density Estimation (KDE) oversampling. In all resampled conditions, synthetic generation was applied strictly to the training folds, equalizing minority class abundances to the majority count in each training fold while preserving validation folds in their authentic empirical distributions. For `MultinomialNB`, feature matrices were scaled within each training fold via min-max normalization, whereas `GaussianNB` was trained directly on raw relative frequencies.
> 
> Hyperparameters were optimized via exhaustive grid search across cross-validation splits, evaluating variance smoothing for `GaussianNB` ($\text{var\_smoothing} \in [10^{-9}, 10^{-3}]$) and additive Laplace/Lidstone smoothing for `MultinomialNB` ($\alpha \in [10^{-3}, 10.0]$). Optimal configurations were selected based on unweighted Macro F1-score. Comprehensive classification performance was quantified across validation folds using Accuracy, Macro Precision, Macro Recall, Macro F1, Balanced Accuracy, Matthews Correlation Coefficient (MCC), and One-vs-Rest Macro ROC AUC.

---

## 13. Reproducible Pipeline Specification

```yaml
Pipeline_Specification:
  Task: Multiclass Genomic Diatom Species Classification
  Dataset:
    Threshold_5:
      Path: "merged_min5.csv"
      Samples: 3665
      Classes: 279
      Min_Class_Size: 5
      Max_Class_Size: 228
    Threshold_10:
      Path: "merged_min10.csv"
      Samples: 2482
      Classes: 97
      Min_Class_Size: 10
      Max_Class_Size: 228
  Features:
    Extraction: "Tetranucleotide (k=4) sliding window frequency"
    Alphabet: ['A', 'T', 'G', 'C']
    Dimensionality: 256
    Normalization: "L1 relative frequency (count / (len(seq) - k + 1))"
    Non_Canonical_Handling: "Ignored from canonical tallies"
  Target:
    Column: "Species"
    Encoding: "sklearn.preprocessing.LabelEncoder"
  Validation_Scheme:
    Method: "StratifiedKFold"
    Folds: 5
    Shuffle: True
    Random_State: 42
    Holdout_Test_Set: False
  Sampling_Treatments:
    - Condition: "Original"
      Description: "No resampling; raw class distribution"
    - Condition: "SMOTE"
      Implementation: "imblearn.over_sampling.SMOTE"
      Placement: "Strictly inside training folds"
      k_neighbors: 1 (formula: max(1, min(1, min_samples - 1)))
      Target_Size: "Equalized to the training-fold majority count"
      Random_State: 42
    - Condition: "KDE"
      Implementation: "Custom 1D scipy.stats.gaussian_kde per feature"
      Placement: "Strictly inside training folds"
      Bandwidth: "scott"
      Clipping: [0.0, 1.0]
      Target_Size: "Equalized to the training-fold majority count"
      Random_State: 42
  Preprocessing_Scaling:
    GaussianNB: "None (raw relative frequencies)"
    MultinomialNB: "sklearn.preprocessing.MinMaxScaler (fitted strictly on training fold)"
  Models_and_Grids:
    GaussianNB:
      Class: "sklearn.naive_bayes.GaussianNB"
      Parameter: "var_smoothing"
      Search_Values: [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
    MultinomialNB:
      Class: "sklearn.naive_bayes.MultinomialNB"
      Parameter: "alpha"
      Search_Values: [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
  Optimization_Objective: "f1_macro (5-fold cross-validation arithmetic mean)"
  Evaluation_Metrics:
    - Accuracy
    - Precision_Macro
    - Recall_Macro
    - F1_Macro
    - Balanced_Accuracy
    - Matthews_Correlation_Coefficient (MCC)
    - ROC_AUC (Macro, One-vs-Rest)
  Exported_Outputs:
    - "tuning_results_exp1_t5_original.csv"
    - "tuning_results_exp2_t5_smote.csv"
    - "tuning_results_exp3_t5_kde.csv"
    - "tuning_results_exp4_t10_original.csv"
    - "tuning_results_exp5_t10_smote.csv"
    - "tuning_results_exp6_t10_kde.csv"
    - "summary_best_per_experiment.csv" (scripted in Cell 8)
```
