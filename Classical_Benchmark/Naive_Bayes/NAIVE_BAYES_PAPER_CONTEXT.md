# Naive Bayes Classical Benchmark — Research Paper Context Document

> **Document Purpose:** Durable methodological and empirical reference to support the writing of the **Methods**, **Results**, and **Discussion** sections of a research paper on genomic diatom taxonomical classification.  
> **Sources:** [Naive Bayes notebook](nb_benchmark.ipynb) and [benchmark methods](NAIVE_BAYES_BENCHMARK_METHODS.md)
>
> **Strict Factuality Principle:** Contains only details directly confirmed by notebook code, execution logs, and outputs. Confirmed facts and scientific interpretations are strictly segregated.

---

# Current 80/20 evaluation for the manuscript

## Methods

The benchmark classifies diatom species from 256 tetranucleotide frequencies. Frequencies divide canonical 4-mer counts by all sliding windows, including windows with ambiguous bases. The two input datasets contain 3,665 sequences from 279 species (Min5) and 2,482 sequences from 97 species (Min10). One species-stratified 80/20 split per dataset at seed 42 produced 2,932 training and 733 test sequences for Min5 and 1,985 training and 497 test sequences for Min10. Each split matches the Random Forest indices in the original CSV row order and is shared by Original, SMOTE, and KDE.

The 80% training partition was also evaluated using shuffled stratified CV with four folds for Min5 and five for Min10. Original preserved class counts. SMOTE used up to five neighbors, adapting to the smallest eligible class, and KDE used class-specific PCA and multivariate Gaussian KDE with Silverman bandwidth. Both samplers targeted up to 30 samples per minority class. KDE synthetic frequencies were clipped at zero and normalized row-wise after inverse PCA. Resampling and `MinMaxScaler` fitting took place on the relevant training partition. Only `MultinomialNB` used the scaler. Each final model was fitted on its full training partition and evaluated on the original 20% test split.

Min5 used `MultinomialNB` with `alpha=0.01` for Original and `alpha=0.1` for SMOTE and KDE. Min10 used `GaussianNB(var_smoothing=0.001)` in all three conditions. The configurations were previously selected by mean Macro F1 in five-fold CV across the full datasets. [Reused hyperparameters](nb_heldout_results/nb_reused_hyperparameters.csv)

## Results

| Threshold | Sampling | Held-out accuracy | Held-out Macro F1 | Training CV Macro F1, mean ± SD |
|---|---|---:|---:|---:|
| 5 | Original | 0.8704 | 0.8000 | 0.7936 ± 0.0057 |
| 5 | SMOTE | 0.8704 | 0.8064 | 0.7979 ± 0.0014 |
| 5 | KDE | 0.8827 | **0.8239** | 0.8019 ± 0.0057 |
| 10 | Original | 0.8934 | 0.8763 | 0.8705 ± 0.0152 |
| 10 | SMOTE | 0.8934 | 0.8754 | 0.8526 ± 0.0121 |
| 10 | KDE | 0.8974 | **0.8789** | 0.8690 ± 0.0102 |

KDE had the highest observed held-out Macro F1 at both thresholds. Its gain over Original was 2.40 percentage points at Min5 and 0.26 percentage points at Min10, calculated before rounding. Min10 Original had the highest mean training CV Macro F1 for that threshold. CV standard deviations describe variation across validation folds. The test and CV files record accuracy, macro precision, macro recall, macro F1, MCC, balanced accuracy, and macro one-vs-rest ROC-AUC separately. [Held-out scores](nb_heldout_results/nb_final_heldout_results.csv) · [Training CV scores](nb_heldout_results/nb_cv_results.csv)

The notebook provides 300 DPI exports for all six confusion matrices, multiclass ROC and precision–recall curves, metric comparisons, training runtime, and training class distributions. The separate CV figure reports Macro F1 with fold standard deviations. [Figures](nb_heldout_results/plots/)

## Limitations and cross-model comparison

The 20% test rows were excluded from the new fitting, scaling, and oversampling. Historical hyperparameter selection used the full datasets, including those test rows, so the new test estimates are not independent of model selection. Historical oversampling balanced to the training-fold majority and used 1-neighbor SMOTE or feature-wise Scott-bandwidth KDE. The current Random Forest sampling protocol caps oversampling at 30 and uses adaptive SMOTE or multivariate PCA-based KDE. The fixed configurations therefore carry over from a different sampling protocol.

The held-out Naive Bayes and Random Forest scores share test rows and metric definitions. Their feature normalization and hyperparameter selection procedures differ. The new Naive Bayes run evaluates only the historically chosen model family for each condition, so the head-to-head family comparisons below come from the original tuning runs. Threshold comparisons span different species sets.

---

# Historical full-dataset tuning and research context

Sections A–N document the archived tuning workflow and its results. Use the current 80/20 results above when reporting the held-out benchmark.

## A. Study Context

Within the broader classical machine-learning benchmark for diatom taxonomic classification, the Naive Bayes experiment serves as the **foundational, generative probabilistic baseline**:
- It evaluates whether simple conditional independence assumptions ($P(X \mid Y) = \prod_{j=1}^D P(X_j \mid Y)$) can achieve competitive taxonomic classification accuracy on high-dimensional genomic sequence representations ($4^4 = 256$ tetranucleotides) without the complex non-linear interaction modeling of decision tree ensembles (e.g., XGBoost, Random Forest).
- It provides a low-variance, computationally lightweight comparison point against gradient-boosted trees.
- It tests two distinct probabilistic event models:
  1. **Gaussian Naive Bayes (`GaussianNB`)**: Models continuous feature densities under a univariate normal distribution assumption.
  2. **Multinomial Naive Bayes (`MultinomialNB`)**: Models multinomially distributed feature frequencies with additive Laplace/Lidstone smoothing.
- It systematically determines the extent to which synthetic oversampling strategies (SMOTE and 1D Gaussian KDE) assist simple linear/probabilistic decision boundaries under extreme class imbalance.

---

## B. Research Questions Supported by This Experiment

The Naive Bayes benchmark directly evaluates four empirical research questions:

1. **Generative Baseline Viability:** How accurately can classical Naive Bayes models classify diatom species from raw genomic DNA sequences represented as 256-dimensional tetranucleotide relative frequencies under severe class imbalance?
2. **Taxonomic Threshold Sensitivity:** How does restricting the dataset to species with at least 5 occurrences ($C = 279$ classes, imbalance ratio $45.6:1$) versus at least 10 occurrences ($C = 97$ classes, imbalance ratio $22.8:1$) impact classification performance and model stability?
3. **Efficacy of In-Fold Oversampling on Probabilistic Classifiers:** Does synthetic augmentation of minority classes via SMOTE (1-NN) or 1D feature-wise KDE—applied strictly inside training folds—improve unweighted macro-averaged metrics (Macro F1, Macro Recall, Balanced Accuracy) compared to training on the raw imbalanced empirical distribution?
4. **Gaussian vs. Multinomial Generative Models:** Which statistical formulation (`GaussianNB` vs. `MultinomialNB`) is better suited to genomic $k$-mer frequency data across differing class imbalance thresholds, and how sensitive is each model to its respective regularization/smoothing hyperparameter (`var_smoothing` vs. `alpha`)?

---

## C. Dataset Context

### Dataset Identity and Dimensions
The experiment evaluates two tabular datasets loaded directly from CSV files:

| Attribute | Threshold 5 Dataset (`merged_min5.csv`) | Threshold 10 Dataset (`merged_min10.csv`) |
|---|:---:|:---:|
| **Sample Size ($N$)** | 3,665 sequences | 2,482 sequences |
| **Taxonomic Classes / Species ($C$)** | 279 unique species | 97 unique species |
| **Target Column** | `'Species'` (taxonomic species names) | `'Species'` (taxonomic species names) |
| **Input Column** | `'Sequence'` (raw nucleotide strings) | `'Sequence'` (raw nucleotide strings) |
| **Class Abundance Maximum ($N_{max}$)** | 228 sequences (largest species) | 228 sequences (largest species) |
| **Class Abundance Minimum ($N_{min}$)** | 5 sequences (smallest species) | 10 sequences (smallest species) |
| **Class Imbalance Ratio ($N_{max} / N_{min}$)** | $228 : 5 = 45.6 : 1$ | $228 : 10 = 22.8 : 1$ |
| **Mean Sequences per Class** | $\approx 13.14$ sequences | $\approx 25.59$ sequences |

### Upstream Provenance (from Repository Context)
- These datasets represent a curated merge of **NCBI GenBank**, **BOLD Systems**, and the **French Diat.barcode** repository of diatom barcode marker sequences, primarily *rbcL* and *SSU* / 18S. [Upstream dataset documentation](../../data_extraction/genbank_bold_french/README.md)
- The notebook itself performs no row filtering; the filtering thresholds ($\ge 5$ and $\ge 10$ occurrences) were enforced upstream during dataset construction.

---

## D. Feature Context

### Feature Construction
- **Representation:** Canonical tetranucleotide ($k=4$) relative frequency encoding.
- **Alphabet:** Four standard DNA nucleotides: $\mathcal{A} = \{\text{'A'}, \text{'T'}, \text{'G'}, \text{'C'}\}$.
- **Dimensionality:** Exactly $4^4 = 256$ continuous numerical features (`float64`).
- **Extraction Mechanism:**
  - Sequences are converted to uppercase: `seq.upper()`.
  - A sliding window of length $k=4$ moves across the sequence with step size 1 ($L - k + 1$ total windows).
  - Tally increments only if the 4-mer is strictly composed of canonical bases $\{A, T, G, C\}$.
  - **Handling of Degenerate Bases:** Sequences containing ambiguous IUPAC codes (e.g., `N`, `R`, `Y`, `W`, `S`, `M`, `K`) are processed without crashing; any window containing a degenerate character produces no match in the canonical vocabulary and is ignored.
- **Normalization:** Each sequence row is divided by the total number of sliding windows ($L - k + 1$):
  $$X_{i,j} = \frac{\text{count}(\text{kmer}_j)}{\text{len}(seq_i) - 4 + 1}$$
  Consequently, each feature represents empirical relative frequency ($X_{i,j} \in [0.0, 1.0]$) and the feature row satisfies $\sum_{j=1}^{256} X_{i,j} \le 1.0$ (strictly $< 1.0$ if degenerate bases are present).
- **Feature Selection:** None. All 256 tetranucleotides are retained.

### Model-Specific Feature Transformation
- **`GaussianNB`:** Operates directly on raw relative frequencies. No scaling, centering, or standardization is applied.
- **`MultinomialNB`:** Scaled column-wise via `sklearn.preprocessing.MinMaxScaler()`. The scaler is fitted strictly on the training fold (`X_tr`) and applied to the validation fold (`X_val`).

---

## E. Experimental Method

Historical tuning used the following five-fold protocol.

```
Full Dataset (N samples, 256 features, C classes)
  │
  ▼
Stratified 5-Fold Cross-Validation (StratifiedKFold, shuffle=True, random_state=42)
  │
  ├─────────────────────────────────────────────────────────────────┐
  │ For each candidate (15 total: 7 GNB + 8 MNB):                   │
  │   │                                                             │
  │   ▼ Outer Candidate Loop                                        │
  │   For each Fold (1 to 5):                                       │
  │     │                                                           │
  │     ├─ Partition into Training (X_tr, y_tr) and Val (X_val, y_val)
  │     │                                                           │
  │     ├─ [In-Fold Oversampling]                                   │
  │     │    • Original: None                                       │
  │     │    • SMOTE: imblearn SMOTE(k=1, seed=42) on X_tr          │
  │     │    • KDE: 1D Gaussian KDE per feature on X_tr             │
  │     │                                                           │
  │     ├─ [In-Fold Scaling]                                        │
  │     │    • If MultinomialNB: MinMaxScaler.fit_transform(X_tr)   │
  │     │      and MinMaxScaler.transform(X_val)                    │
  │     │    • If GaussianNB: No scaling                            │
  │     │                                                           │
  │     ├─ [Model Training]                                         │
  │     │    • clf = ModelClass(**param)                            │
  │     │    • clf.fit(X_tr_fit, y_tr)                              │
  │     │                                                           │
  │     ├─ [Inference & Probability Alignment]                      │
  │     │    • y_pred = clf.predict(X_val_fit)                      │
  │     │    • y_proba = clf.predict_proba(X_val_fit)               │
  │     │    • full_proba aligned to global class space (N_val, C)  │
  │     │                                                           │
  │     └─ [Fold Metrics Computation]                               │
  │          • Acc, Prec_Macro, Rec_Macro, F1_Macro, BalAcc,        │
  │            MCC, ROC_AUC                                         │
  │                                                                 │
  │   ▼ Candidate Aggregation                                       │
  │   Mean of fold metrics via np.nanmean across 5 folds            │
  │   Store candidate evaluation row                                │
  │                                                                 │
  └─────────────────────────────────────────────────────────────────┘
  │
  ▼
Save Candidate Results CSV (tuning_results_exp*.csv)
Log Best Config per Model & Overall Best by F1 (Macro)
```

### Critical Implementation Details
- **Historical Evaluation:** The full dataset entered five-fold cross-validation during candidate selection.
- **Exhaustive Grid Evaluation:** Every candidate configuration is trained and evaluated across all 5 folds.
- **Selection Metric:** The optimal hyperparameter per model family and the overall winning model are selected strictly by highest 5-fold mean **Macro F1-Score (`f1_macro`)**.
- **Probability Alignment:** To ensure valid One-vs-Rest ROC AUC calculation even when some classes might be missing in a given fold, local classifier probabilities (`clf.classes_`) are mapped into a full $(N_{val}, C)$ probability array.

---

## F. Naive Bayes Method

### 1. Gaussian Naive Bayes (`GaussianNB`)
- **Scikit-Learn Class:** `sklearn.naive_bayes.GaussianNB`
- **Class Prior:** `priors=None` (estimated from empirical training fold class frequencies).
- **Tuned Hyperparameter:** `var_smoothing` (portion of the largest feature variance added to all variances to ensure numerical stability and prevent zero-variance division):
  $$\sigma_{cj}^2 \leftarrow \sigma_{cj}^2 + \epsilon \cdot \max_{j}(\sigma^2)$$
- **Tuning Grid (7 values):** `[1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]`
- **Default in scikit-learn:** `1e-9`
- **Empirical Observation:** In all 6 experiments, `GaussianNB` achieved its highest performance at the **upper boundary** of the grid (`var_smoothing = 0.001`).

### 2. Multinomial Naive Bayes (`MultinomialNB`)
- **Scikit-Learn Class:** `sklearn.naive_bayes.MultinomialNB`
- **Class Prior:** `fit_prior=True`, `class_prior=None`.
- **Tuned Hyperparameter:** `alpha` (additive Laplace/Lidstone smoothing parameter):
  $$\hat{\theta}_{cj} = \frac{N_{cj} + \alpha}{N_c + \alpha D}$$
- **Tuning Grid (8 values):** `[0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]`
- **Default in scikit-learn:** `1.0`
- **Empirical Observation:** Optimal performance consistently occurred at small smoothing values ($\alpha \in [0.001, 0.1]$). Standard Laplace smoothing ($\alpha = 1.0$) caused catastrophic degradation on unsampled data (F1 dropped to 0.5340 in Exp 1 and 0.7974 in Exp 4).

---

## G. Historical Benchmark Comparability

Historical Naive Bayes and XGBoost experiments covered the same two dataset thresholds, three sampling conditions, and seven metrics. Both used 256-dimensional tetranucleotide representations and confined sampling to training folds. Naive Bayes used an exhaustive 15-candidate search, 1-neighbor SMOTE, feature-wise KDE, and MinMax scaling for `MultinomialNB`. The current Random Forest comparison is described in the limitations above.

---

## H. Evaluation Framework

### Metrics Evaluated
Exactly seven metrics are calculated per validation fold:
1. **Accuracy:** Overall sample classification accuracy (`accuracy_score`).
2. **Precision (Macro):** Unweighted average class precision (`precision_score(..., average='macro', zero_division=0)`).
3. **Recall (Macro):** Unweighted average class sensitivity (`recall_score(..., average='macro', zero_division=0)`).
4. **F1-Score (Macro):** Unweighted average of per-species F1 scores (`f1_score(..., average='macro', zero_division=0)`).
5. **Balanced Accuracy:** Average class recall (`balanced_accuracy_score`).
6. **Matthews Correlation Coefficient (MCC):** Multiclass correlation coefficient (`matthews_corrcoef`).
7. **ROC AUC:** Macro-averaged One-vs-Rest ROC AUC (`roc_auc_score(..., multi_class='ovr', average='macro', labels=classes)`).

### Aggregation Protocol
- Metrics are averaged across the 5 validation folds using `np.nanmean`.
- **Uncertainty Reporting:** Fold-level standard deviations, standard errors, and confidence intervals are **not computed or logged**.

---

## I. Results Context

The original notebook execution streams report the following full-dataset tuning results.

### 1. Overall Best Model per Experiment
| Exp ID | Condition | Winning Model | Optimal Parameter | F1 (Macro) | Accuracy | Balanced Accuracy | MCC | ROC AUC |
|:---:|---|---|---|:---:|:---:|:---:|:---:|:---:|
| **1** | Threshold 5 — Original | **MultinomialNB** | `alpha = 0.01` | **0.8046** | 0.8693 | 0.8194 | 0.8677 | 0.9954 |
| **2** | Threshold 5 — SMOTE | **MultinomialNB** | `alpha = 0.1` | **0.8135** | 0.8568 | 0.8458 | 0.8552 | 0.9942 |
| **3** | Threshold 5 — KDE | **MultinomialNB** | `alpha = 0.1` | **0.8271** | 0.8619 | 0.8586 | 0.8605 | 0.9949 |
| **4** | Threshold 10 — Original | **GaussianNB** | `var_smoothing = 0.001` | **0.8801** | 0.9037 | 0.8836 | 0.9015 | 0.9847 |
| **5** | Threshold 10 — SMOTE | **GaussianNB** | `var_smoothing = 0.001` | **0.8727** | 0.9009 | 0.8700 | 0.8985 | 0.9805 |
| **6** | Threshold 10 — KDE | **GaussianNB** | `var_smoothing = 0.001` | **0.8849** | 0.9037 | 0.8929 | 0.9015 | 0.9889 |

### 2. Model Family Head-to-Head Comparison
- **Under Threshold 5 ($C = 279$, severe imbalance):**
  - `MultinomialNB` consistently outperformed `GaussianNB` across all sampling conditions:
    - Original: MNB F1 `0.8046` vs. GNB F1 `0.7944` ($\Delta = +0.0102$)
    - SMOTE: MNB F1 `0.8135` vs. GNB F1 `0.7625` ($\Delta = +0.0510$)
    - KDE: MNB F1 `0.8271` vs. GNB F1 `0.8111` ($\Delta = +0.0160$)
- **Under Threshold 10 ($C = 97$, moderate imbalance):**
  - `GaussianNB` achieved the highest Macro F1 in all conditions:
    - Original: GNB F1 `0.8801` vs. MNB F1 `0.8745`
    - SMOTE: GNB F1 `0.8727` vs. MNB F1 `0.8721`
    - KDE: GNB F1 `0.8849` vs. MNB F1 `0.8801`
  - Note: `MultinomialNB` achieved higher overall Accuracy and MCC on Threshold 10 Original (Acc `0.9150`, MCC `0.9127` vs. GNB Acc `0.9037`, MCC `0.9015`), but `GaussianNB` achieved superior unweighted minority class recall, driving a higher Macro F1.

### 3. Impact of Oversampling Treatments
- **Threshold 5:** Oversampling provided substantial gains. KDE produced the highest overall F1 (`0.8271`), improving over Original (`0.8046`) by $+2.25$ percentage points. SMOTE achieved `0.8135` ($+0.89$ percentage points).
- **Threshold 10:** Oversampling provided negligible benefit. SMOTE degraded performance (F1 dropped from `0.8801` to `0.8727`), while KDE offered a marginal $+0.48$ percentage point gain (`0.8849`).

---

## J. Figures and Tables Generated

### Graphical Figures
- The original tuning cells recorded scalar scores. The appended 80/20 section supplies the figures listed above.

### Tables and Files Generated
1. **Experiment 1 Tuning Results:** `tuning_results_exp1_t5_original.csv` (15 candidate rows $\times$ 13 columns).
2. **Experiment 2 Tuning Results:** `tuning_results_exp2_t5_smote.csv` (15 candidate rows $\times$ 13 columns).
3. **Experiment 3 Tuning Results:** `tuning_results_exp3_t5_kde.csv` (15 candidate rows $\times$ 13 columns).
4. **Experiment 4 Tuning Results:** `tuning_results_exp4_t10_original.csv` (15 candidate rows $\times$ 13 columns).
5. **Experiment 5 Tuning Results:** `tuning_results_exp5_t10_smote.csv` (15 candidate rows $\times$ 13 columns).
6. **Experiment 6 Tuning Results:** `tuning_results_exp6_t10_kde.csv` (15 candidate rows $\times$ 13 columns).
7. **Consolidated Summary Table:** `summary_best_per_experiment.csv` (Scripted in Cell 8, but not generated during execution due to runtime `NameError`).

---

## K. Reproducibility Checklist

To reproduce the experiment identically, the following parameters and configurations must be preserved:

- [ ] **Python Version:** 3.13.5
- [ ] **Dependencies:** `scikit-learn`, `imblearn` (`imbalanced-learn`), `scipy`, `numpy`, `pandas`
- [ ] **Global Random State:** `RANDOM_STATE = 42`
- [ ] **Feature Definition:** Tetranucleotides ($k=4$), alphabet $\{A, T, G, C\}$, step size 1, relative frequency normalized by all sliding windows ($L - 4 + 1$).
- [ ] **Dataset Dimensions:**
  - `merged_min5.csv`: 3,665 rows with `Sequence` and `Species` fields, 279 unique classes.
  - `merged_min10.csv`: 2,482 rows with `Sequence` and `Species` fields, 97 unique classes.
- [ ] **Cross-Validation:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- [ ] **SMOTE Configuration:** `SMOTE(k_neighbors=1, random_state=42)` (derived via `max(1, min(1, min_samples - 1))`).
- [ ] **KDE Configuration:** 1D `scipy.stats.gaussian_kde(bw_method='scott')` fitted independently per feature, resampled with seed `RandomState(42)`, clipped to $[0.0, 1.0]$.
- [ ] **Model Hyperparameter Grids:**
  - `GaussianNB`: `var_smoothing` $\in [10^{-9}, 10^{-8}, 10^{-7}, 10^{-6}, 10^{-5}, 10^{-4}, 10^{-3}]$
  - `MultinomialNB`: `alpha` $\in [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]$
- [ ] **Scaling Rule:** `MinMaxScaler` fitted on `X_tr` and applied to `X_val` for `MultinomialNB` only; no scaling for `GaussianNB`.
- [ ] **Execution Order Fix:** Cell 3 (Experiment 2) must complete before Cell 8 (Summary Table) is executed.

---

## L. Important Caveats

1. **Hyperparameter Selection Optimism:** Hyperparameters were tuned on the validation folds of the same 5-fold CV used to report final performance. This reuse of the validation folds can make the historical scores optimistic.
2. **MinMaxScaler on MultinomialNB:** Rescaling relative frequencies column-wise with `MinMaxScaler` alters feature proportions across sequences, violating formal multinomial event trial assumptions. However, this empirical modification was necessary to achieve high classification accuracy.
3. **Hardcoded SMOTE Neighborhood ($k=1$):** SMOTE was constrained to 1-nearest-neighbor interpolation across all folds, generating synthetic samples along linear chords between pairs of points.
4. **Independent 1D KDE Sampling:** KDE oversampling treated all 256 tetranucleotide features as independent marginals, ignoring the intrinsic physical covariance of overlapping $k$-mers.
5. **Upper Boundary Saturation (`GaussianNB`):** `GaussianNB` peaked at `var_smoothing = 0.001` in all 6 experiments, indicating that the parameter search space was truncated before reaching an inflection point.
6. **No Uncertainty Estimates:** The absence of standard deviations or fold-level exports obscures inter-fold performance variance.

---

## M. Facts vs. Interpretation

### Confirmed Facts from Notebook
- The notebook evaluates exactly two datasets: `merged_min5.csv` ($N=3665$, $C=279$) and `merged_min10.csv` ($N=2482$, $C=97$).
- Features are strictly 256 canonical tetranucleotide relative frequencies. Non-canonical IUPAC bases produce no matches.
- The historical search used full-dataset five-fold stratified CV with seed 42.
- Oversampling is strictly performed inside training folds. Validation folds are never resampled.
- SMOTE uses $k=1$ nearest neighbor in all folds.
- KDE samples each of the 256 features independently as a 1D Gaussian KDE.
- `MultinomialNB` uses `MinMaxScaler`; `GaussianNB` uses unscaled frequencies.
- Exactly 15 candidate parameterizations are tested per experiment.
- `MultinomialNB` achieves highest Macro F1 in all Threshold 5 experiments (peak: 0.8271 with KDE).
- `GaussianNB` achieves highest Macro F1 in all Threshold 10 experiments (peak: 0.8849 with KDE).
- In all 6 experiments, `GaussianNB` peaks at the upper boundary `var_smoothing = 0.001`.
- Cell 8 threw a runtime `NameError` due to out-of-order cell execution.

### Scientific Interpretation
- **Why MultinomialNB excels at Threshold 5:** With 279 classes and extreme sparsity (many classes having only 4 training samples), estimating continuous class-conditional means and variances in `GaussianNB` is statistically noisy and unstable. `MultinomialNB`, with additive smoothing and Min-Max scaling, behaves as a regularized linear classifier in log-space, preventing variance collapse on micro-classes.
- **Why GaussianNB excels at Threshold 10:** With fewer classes ($C=97$) and larger class sizes ($\ge 10$ samples), Gaussian class-conditional parameter estimation stabilizes. Large variance smoothing (`var_smoothing = 0.001`) acts as heavy Gaussian regularizing noise, preventing overconfident false predictions and improving minority-class recall.
- **Why Oversampling benefits Threshold 5 more than Threshold 10:** Under Threshold 5, severe class starvation ($N=5$) degrades decision boundaries. Expanding minority representations helps delineate boundaries. Under Threshold 10, class representations are sufficiently dense that synthetic points (especially from 1-NN SMOTE) introduce noise and boundary distortion.
- **Laplace Smoothing Collapse in MultinomialNB:** Standard Laplace smoothing ($\alpha = 1.0$) assumes high prior uncertainty across 256 features. Because sequence length normalization compresses relative frequencies into small numbers, setting $\alpha \ge 1.0$ overwhelms empirical sequence evidence with uniform pseudocounts, collapsing discriminative power. Small smoothing ($\alpha \le 0.1$) is critical.

---

## N. Paper Writing Notes for Historical Tuning

### Practical Guidance for the Methods Section
- **Feature Extraction:** Accurately describe tetranucleotide relative frequency calculation. Note that degenerate IUPAC bases are omitted from canonical tallies.
- **Factorial Design:** Frame the methodology as a $2 \times 3$ factorial benchmark (2 taxonomic thresholds $\times$ 3 class-balancing treatments).
- **Leakage Prevention:** Emphasize that all oversampling (SMOTE and KDE) and feature scaling (`MinMaxScaler`) were fitted strictly inside training folds of the 5-fold Stratified CV.
- **Model Details:** Clearly state that `GaussianNB` operated on unscaled relative frequencies while `MultinomialNB` received min-max normalized features. Report the exact hyperparameter search spaces.
- **SMOTE & KDE Mechanics:** Accurately document that SMOTE operated with $k=1$ and KDE sampled features as independent 1D distributions.

### Practical Guidance for the Results Section
- **Primary Comparison Table:** Construct a table reporting Macro F1, Accuracy, Balanced Accuracy, MCC, and ROC AUC across all 6 experiments using the exact numbers from Table 9.1 and Table 9.2.
- **Model Dominance Inversion:** Highlight the shift in winning model architecture: `MultinomialNB` dominates in the high-class/high-imbalance regime (Threshold 5: F1 `0.8046`–`0.8271`), whereas `GaussianNB` dominates in the moderate-imbalance regime (Threshold 10: F1 `0.8801`–`0.8849`).
- **Oversampling Effects:** Report that KDE oversampling provided the highest overall Macro F1 across both thresholds ($+2.25\%$ at T5; $+0.48\%$ at T10), while SMOTE provided modest gains at T5 ($+0.89\%$) and degraded performance at T10 ($-0.74\%$).
- **Hyperparameter Trajectories:** Include a figure or table showing the sharp drop-off of `MultinomialNB` performance when $\alpha > 0.1$, and the monotonic increase of `GaussianNB` performance as `var_smoothing` approaches $10^{-3}$.

### Practical Guidance for the Discussion Section
- **Baseline Context:** Contrast Naive Bayes performance against tree ensembles (e.g., XGBoost achieved ~0.83–0.84 Macro F1 on T5 and ~0.91–0.93 on T10). Point out that `MultinomialNB` achieves ~0.827 F1 on T5, capturing the vast majority of tree ensemble performance at a fraction of computational cost.
- **Feature Independence vs. Biological Sequence Coherence:** Discuss how Naive Bayes performs surprisingly well despite violating biological $k$-mer correlation assumptions.
- **Methodological Limitations:** The historical CV scores reuse the folds used for selection. `var_smoothing` peaked at the upper boundary of the searched grid.
