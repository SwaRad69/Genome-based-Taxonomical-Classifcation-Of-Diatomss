


# Random Forest Classical Benchmark — Methods and Results

> **Document Classification:** Research context, methods, and verified results<br>
> **Source Artifact:** `Classical_Benchmark/Random_Forest/random_forest_benchmark.ipynb`<br>
> **Integrity Verification:** Read against all 39 notebook cells, including code, Markdown, execution counts, text outputs, and displayed tables. The notebook and its results were not changed. Cell numbers below are **1-based positions in the notebook**, not execution counts.<br>
> **Reporting Rule:** Executed code and saved notebook outputs govern the implementation and results. Theoretical descriptions are identified separately. Where a requested item cannot be established, it is marked **Not specified in the notebook**.

---

## 1. Purpose of the Experiment

The experiment benchmarks `sklearn.ensemble.RandomForestClassifier` for multiclass diatom species classification from DNA barcode sequences. It crosses two species-frequency datasets (`merged_min5.csv` and `merged_min10.csv`) with three training-sampling choices: Original, SMOTE, and KDE. Each sequence is represented by 256 relative tetranucleotide frequencies. The six conditions are separate tuned Random Forest configurations, rather than six runs of one fixed model. [Notebook Cells 1, 8, 10, 23, 26–31]

Random Forest supplies a tree-ensemble classical baseline in the repository's broader classifier comparison. In this notebook, the principal selection criterion is **macro F1 within training-only cross-validation**; the reported final performance comes from a **stratified 20% held-out test partition**. The notebook's opening Markdown instead describes a full-dataset CV experiment without a test set. That description is superseded by the executed split, search calls, and final evaluation in Cells 13, 26–31, and 37. [Notebook Cells 1, 13, 22, 23, 26–31, 37]

---

## 2. Experimental Overview

| Condition | Dataset | Training sampling | Training rows | Held-out test rows | Classes |
|:---|:---|:---|---:|---:|---:|
| `Threshold5_Original` | `merged_min5.csv` | None | 2,932 | 733 | 279 |
| `Threshold5_SMOTE` | `merged_min5.csv` | SMOTE to a cap of 30 per eligible class | 2,932 | 733 | 279 |
| `Threshold5_KDE` | `merged_min5.csv` | PCA-space KDE to a cap of 30 per eligible class | 2,932 | 733 | 279 |
| `Threshold10_Original` | `merged_min10.csv` | None | 1,985 | 497 | 97 |
| `Threshold10_SMOTE` | `merged_min10.csv` | SMOTE to a cap of 30 per eligible class | 1,985 | 497 | 97 |
| `Threshold10_KDE` | `merged_min10.csv` | PCA-space KDE to a cap of 30 per eligible class | 1,985 | 497 | 97 |

The three sampling conditions at each threshold share the same train/test split. Search uses five stratified folds **within the training partition**. For every condition, the selected configuration is fitted again on that condition's full training partition and scored on its corresponding untouched test partition. No separate external dataset or outer cross-validation loop is used. [Notebook Cells 13, 23, 26–31, 37]

---

## 3. Dataset

### Dataset source and observed structure

The notebook reads `merged_min5.csv` and `merged_min10.csv` from its working directory. Its environment check found both files with 11 columns: `Accession`, `Species`, `Genus`, `Kingdom`, `Phylum`, `Class`, `Order`, `Family`, `Length`, `Sequence`, and `N_fraction`. Only `Sequence` becomes a predictor and only `Species` becomes the target. The other columns are not passed to the forest. [Notebook Cells 5, 8, 10]

The repository's [data extraction README](../../data_extraction/README.md) describes these files as abundance-filtered outputs of a curated merge of NCBI GenBank, BOLD Systems, and Diat.barcode *rbcL* barcode records. This upstream provenance is **repository documentation**, not a source audit performed by the Random Forest notebook. The notebook does not print per-source composition or verify the underlying marker for each row. [Notebook Cells 5, 10; `data_extraction/README.md`, “Stage 3” and “Abundance Thresholding”]

| Recorded property | Threshold 5 | Threshold 10 | Evidence |
|:---|---:|---:|:---|
| Total sequences | 3,665 | 2,482 | Cells 5, 10 |
| Species classes | 279 | 97 | Cells 10, 12 |
| Source table columns | 11 | 11 | Cell 5 |
| Numeric features per sequence | 256 | 256 | Cells 8, 10 |
| Encoded target range | 0–278 | 0–96 | Cell 12 |
| Class minimum/maximum counts | **Not specified in the notebook** | **Not specified in the notebook** | No class-count table is produced |
| Missing-value counts | **Not specified in the notebook** | **Not specified in the notebook** | No missingness report is produced |

The upstream minimum-frequency cutoffs implied by the filenames are explained in the data extraction documentation. The Random Forest notebook itself does not apply a row-frequency filter after reading either CSV. [Notebook Cell 10; `data_extraction/genbank_bold_french/README.md`, “Abundance Filtering”]

---

## 4. Data Preprocessing and Feature Engineering

### Executed sequence-to-feature transformation

1. Generate the 256 ordered canonical 4-mers from `['A', 'T', 'G', 'C']` using `itertools.product(..., repeat=4)`. The resulting order defines every feature column. [Cell 8]
2. Uppercase each `Sequence` value, then count every overlapping window of length four, moving one character at a time. [Cell 8]
3. Sum counts for **canonical 4-mers only**. A window containing a noncanonical character is counted by the temporary `Counter` but contributes neither to a feature nor to the normalization denominator. [Cell 8]
4. Divide each canonical count by the **total canonical 4-mer count**, not by the total number of windows. If that total is zero, return a zero vector. [Cell 8]
5. Stack the vectors into `float64` matrices of shape `(3665, 256)` and `(2482, 256)`. [Cells 8, 10]
6. Use separate `LabelEncoder` instances to map `Species` strings into integer class IDs for the two datasets. [Cell 12]

For sequence $s_i$ and canonical 4-mer $m_j$, the implemented feature is

$$
X_{ij} =
\begin{cases}
\dfrac{c_i(m_j)}{\sum_{\ell=1}^{256} c_i(m_\ell)}, & \sum_{\ell=1}^{256}c_i(m_\ell)>0,\\[6pt]
0, & \text{otherwise},
\end{cases}
$$

where $c_i(m_j)$ counts overlapping occurrences. Nonzero rows sum to one across the 256 features. This denominator matters when ambiguous bases occur: it differs from dividing by $|s_i|-4+1$. [Notebook Cell 8]

No scaling, imputation, sequence-length adjustment, feature selection, or additional predictor engineering is executed in the Random Forest workflow. The notebook does not report checks for null `Sequence`/`Species` entries, exact duplicate sequences, or duplicate accessions. The row-wise 4-mer transform uses no statistics from other rows; `LabelEncoder` is fitted on all labels before the split, and no training-fold-only feature transform needs fitting. [Notebook Cells 8, 10, 12, 13, 23]

### Data partition and leakage boundary

`train_test_split` is called separately for each threshold with `test_size=0.20`, `stratify=y_*_encoded`, and `random_state=42`. The same partition objects are passed to Original, SMOTE, and KDE tuning and final fitting at that threshold. `SampledRandomForest.fit()` receives only the fold-training subset during `HalvingGridSearchCV`, and only the complete training subset during the final fit. Validation folds and the held-out test rows are not oversampled. This prevents synthetic samples from being directly generated from evaluation rows. [Notebook Cells 13, 23, 26–31, 37]

The notebook does **not** implement accession-level, source-level, or sequence-similarity grouping across splits. Whether homologous or otherwise related sequences are shared between training and test partitions is **Not specified in the notebook**. The test is a holdout from the same input CSV, not an independent collection. [Notebook Cells 10, 13]

---

## 5. Random Forest: Mathematical Background

**This section explains the algorithm; the actual settings and evaluation protocol are in Sections 6–10.** The code constructs scikit-learn Random Forests but does not expose or inspect their individual trees. [Notebook Cell 23]

### Decision-tree splits and impurity

A tree recursively chooses a feature and threshold $(j,t)$ to split the examples at a node into $L=\{i:X_{ij}\le t\}$ and $R=\{i:X_{ij}>t\}$. For a node with class proportions $p_c$, Gini impurity is

$$
G = 1-\sum_{c=1}^{C}p_c^2.
$$

A candidate split can be assessed by its weighted impurity decrease:

$$
\Delta G = G_{\mathrm{parent}}-\frac{n_L}{n}G_L-\frac{n_R}{n}G_R.
$$

Larger `max_depth` permits more split levels; `min_samples_split` limits whether a node is eligible to split. Here the notebook searches `max_depth` and `min_samples_split`, while it does not explicitly pass a `criterion` or `min_samples_leaf` argument to `RandomForestClassifier`. Thus their effective values rely on the installed scikit-learn defaults, rather than being independently configured or printed in the notebook. [Notebook Cells 21, 23]

### Bagging and random feature selection

In standard Random Forest training, each tree receives a bootstrap sample drawn with replacement from the training set. For $n$ training rows and tree $b$, the sampling step can be represented by

$$
\mathcal D_b=\{(x_{I_{bk}},y_{I_{bk}})\}_{k=1}^{n},
\qquad I_{bk}\overset{\mathrm{iid}}{\sim}\operatorname{Uniform}\{1,\ldots,n\}.
$$

Tree predictions are combined to reduce sensitivity to any one tree's sample. The notebook does not explicitly pass `bootstrap`; it relies on the library default. No bootstrap indices or out-of-bag estimates are recorded. [Notebook Cell 23]

At a split, only a subset of features is considered. With $D=256$ features, the searched `max_features` choices correspond to 16 (`'sqrt'`), 8 (`'log2'`), or all 256 (`None`) candidate features, subject to scikit-learn's split behavior. The final selected values are reported in Section 8. [Notebook Cells 8, 21, 26–31]

### Ensemble prediction

The wrapper calls `RandomForestClassifier.predict()` for class labels and `predict_proba()` for class probabilities. For $B$ trees, the forest's class probability can be written as the mean of the trees' class probabilities,

$$
\hat p(c\mid x)=\frac{1}{B}\sum_{b=1}^{B}\hat p_b(c\mid x),\qquad
\hat y(x)=\operatorname*{arg\,max}_{c}\hat p(c\mid x).
$$

Majority voting describes the common special case in which each tree supplies a single class vote. The notebook's AUC computation uses the probability output, not hard votes. [Notebook Cells 17, 23, 37]

---

## 6. Sampling and Class Balance

All three strategies are applied **inside `SampledRandomForest.fit()`**; therefore the search's validation folds and final test rows retain their original distributions. The target of 30 samples is a **cap for raising smaller classes**, not a complete rebalance to the largest class. Classes already containing at least 30 examples are left unchanged. [Notebook Cells 15, 23]

### Original

The wrapper passes the training subset through without resampling. [Cell 23]

### SMOTE

For each training subset, `apply_smote` constructs `sampling_strategy={class: 30}` only for classes with fewer than 30 examples. It selects $k_{\mathrm{neighbors}}=\min(5,n_{\min}-1)$, where $n_{\min}$ is the smallest count among classes selected for oversampling. It then calls `imblearn.over_sampling.SMOTE(..., random_state=42)` once on that training subset. If no class is below 30, the data pass through. The function has **no special singleton-class fallback**; a fold containing an eligible class with one example would make $k_{\mathrm{neighbors}}=0$. The notebook does not print per-fold resampled counts. [Cell 15]

### PCA-space KDE

`apply_kde_oversampling` loops over each class with $3\le n_c<30$; classes with fewer than three or at least 30 examples are left unchanged. For each eligible class it sets `n_components=min(n_c-1, 50)`, fits `PCA(random_state=42)`, and fits `scipy.stats.gaussian_kde` to the projected samples using Silverman's bandwidth. It draws $30-n_c$ synthetic vectors with `seed=42`, inverse-transforms them, clips negative feature values to zero, and divides each synthetic row by its sum (using one if the sum is zero). A `LinAlgError` or `ValueError` leaves that class unaugmented. Per-class successes, skips, and actual final training sizes are **Not specified in the notebook**. [Cell 15]

The notebook Markdown says KDE's PCA retains 95% variance. **The executed PCA call does not set `n_components=0.95` or another explained-variance target**; it sets an integer number of components from class count, capped at 50. Therefore a 95% retained-variance claim is unsupported for this run. [Notebook Cells 1, 14, 15]

---

## 7. Model Implementation and Hyperparameter Search

### Software and estimator

The executed environment printed NumPy `1.26.4`, pandas `2.3.3`, scikit-learn `1.7.2`, SciPy `1.16.3`, imbalanced-learn `0.14.2`, and Matplotlib `3.10.9`; notebook metadata identifies Python `3.12.14`. Matplotlib and several imported diagnostic functions are not used to produce figures or reports in this notebook. The runtime printed 16 CPU cores and 61.77 GB total RAM. [Notebook Cells 4–6, metadata]

The custom `SampledRandomForest` wrapper constructs `RandomForestClassifier` with `n_estimators`, `max_depth`, `min_samples_split`, `max_features`, `random_state`, and `n_jobs=1`. Its `fit` applies the specified sampling method before fitting; its `predict` and `predict_proba` delegate to the fitted forest. `n_jobs=1` avoids nested model parallelism while the search itself uses `n_jobs=-1`. No GPU setting, class weights, or early stopping is configured. Parameters not passed to the constructor use library defaults; their exact values are **not explicitly specified in the notebook**. [Notebook Cell 23]

### Search space and procedure

| Parameter | Role | Searched values | Final status |
|:---|:---|:---|:---|
| `max_depth` | Tree depth limit | `None`, `10`, `20`, `30` | Selected separately for each condition |
| `min_samples_split` | Minimum examples needed to split a node | `2`, `5`, `10` | Selected separately for each condition |
| `max_features` | Features considered at a split | `'sqrt'`, `'log2'`, `None` | Selected separately for each condition |
| `n_estimators` | Number of trees; **halving resource**, not grid axis | `50` → `100` → `200` | `200` selected in all six conditions |
| `random_state` | Estimator seed | `42` | Fixed |
| `n_jobs` | Forest fit parallelism | `1` | Fixed |
| `criterion`, `bootstrap`, `min_samples_leaf`, `class_weight` | Other forest behavior | **Not specified in the notebook** | Constructor leaves them to scikit-learn defaults |

The grid has $4\times3\times3=36$ unique hyperparameter combinations. `HalvingGridSearchCV` uses `resource='n_estimators'`, `min_resources=50`, `max_resources=200`, `factor=2`, `scoring='f1_macro'`, `refit=True`, `return_train_score=False`, and five-fold `StratifiedKFold(shuffle=True, random_state=42)`. It evaluates 36 candidates with 50 trees, then 18 with 100 trees, then 9 with 200 trees; each stage uses five validation folds. Each of the six search outputs reports three iterations and 315 fold fits across candidate stages. The best estimator is refitted by the search on its full input training partition; Cell 37 subsequently creates and fits a separate final forest with the selected settings. [Notebook Cells 21, 23, 26–31, 37]

The helper `run_cv_experiment` in Cell 19 defines a separate cross-validation routine, but **no later cell calls it**. Its fold metrics are therefore not results of this benchmark. `HalvingRandomSearchCV` is imported in Cell 6, but the executed search uses **`HalvingGridSearchCV`**. [Notebook Cells 6, 19, 23, 26–31]

---

## 8. Selected Configurations and Tuning Results

The table contains the winning configurations printed by each search and displayed again in the best-configuration table. `None` is an unbounded `max_depth` argument; the displayed pandas tables show it as `NaN` because they mix it with numeric depths. **CV macro F1 is a training-partition search score, not held-out test performance.** [Notebook Cells 26–34]

| Condition | `n_estimators` | `max_depth` | `min_samples_split` | `max_features` | Best CV macro F1 | Tuning time (min) |
|:---|---:|:---:|---:|:---:|---:|---:|
| `Threshold5_Original` | 200 | `None` | 2 | `'log2'` | 0.8150 | 13.80 |
| `Threshold5_SMOTE` | 200 | `None` | 2 | `'log2'` | 0.8385 | 90.07 |
| `Threshold5_KDE` | 200 | 30 | 5 | `'sqrt'` | 0.8567 | 50.11 |
| `Threshold10_Original` | 200 | 30 | 5 | `'log2'` | 0.9104 | 2.52 |
| `Threshold10_SMOTE` | 200 | 30 | 5 | `'log2'` | 0.9271 | 7.64 |
| `Threshold10_KDE` | 200 | `None` | 2 | `'sqrt'` | 0.9323 | 7.46 |

All six selected `n_estimators=200`, the maximum resource in the search; the notebook gives no evidence that performance has plateaued beyond 200 trees. Search times are the printed rounded minutes and include search work and its refit, not just one final fit. [Notebook Cells 21, 23, 26–31]

---

## 9. Evaluation Methodology

### Final test procedure

Cell 37 iterates over the six conditions in the same order as `best_configs`, builds a new `SampledRandomForest` for each, fits it on the full threshold-specific training partition, and calls `predict` and `predict_proba` on the corresponding held-out partition. The test partition is shared by the three sampling conditions within a threshold and is used for six reported evaluations overall (three per threshold). The notebook does not designate one globally selected Random Forest model. [Notebook Cells 26–31, 37]

### Metrics and definitions

`compute_metrics` calculates accuracy, macro precision, macro recall, macro F1, Matthews correlation coefficient (MCC), balanced accuracy, and macro one-vs-rest ROC-AUC. `precision_score`, `recall_score`, and `f1_score` use `average='macro', zero_division=0`. ROC-AUC calls `roc_auc_score(..., multi_class='ovr', average='macro', labels=list(range(n_classes)))` and returns `NaN` on `ValueError` or `IndexError`. The six final runs printed numeric AUC values. [Notebook Cells 17, 37]

For class $c$, with $TP_c,FP_c,FN_c$ computed one-versus-rest,

$$
P_c=\frac{TP_c}{TP_c+FP_c},\qquad R_c=\frac{TP_c}{TP_c+FN_c},\qquad F_{1,c}=\frac{2P_cR_c}{P_c+R_c}.
$$

The notebook reports $P_{\mathrm{macro}}=C^{-1}\sum_cP_c$, $R_{\mathrm{macro}}=C^{-1}\sum_cR_c$, and $F_{1,\mathrm{macro}}=C^{-1}\sum_cF_{1,c}$. Its macro F1 is therefore the **mean of per-class F1 scores**, not the harmonic mean of the displayed macro precision and macro recall. Accuracy is $N^{-1}\sum_i\mathbf{1}(y_i=\hat y_i)$; the reported unadjusted balanced accuracy equals mean class recall for these multiclass test sets. Macro OvR AUC averages the class-versus-rest ROC areas computed from predicted probabilities. [Notebook Cell 17]

No fold-level metric table, standard deviation, confidence interval, significance test, per-class classification report, confusion matrix, plotted ROC curve, precision–recall curve, calibration analysis, or OOF prediction file is produced by the executed notebook. `classification_report`, `confusion_matrix`, and Matplotlib are imported but never called in the executed benchmark. [Notebook Cells 6, 17, 19, 26–39]

---

## 10. Held-Out Test Results

These are the **executed Cell 37 held-out test metrics**, rounded to four decimals as printed. The CV scores above and the test metrics below measure different stages. `Balanced_Accuracy` and `Recall_macro` have the same displayed values because both average class recall here. [Notebook Cells 17, 37]

| Condition | Accuracy | Precision macro | Recall macro | F1 macro | MCC | Balanced accuracy | ROC-AUC macro OvR |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `Threshold5_Original` | 0.9100 | 0.8582 | 0.8578 | 0.8452 | 0.9088 | 0.8578 | 0.9968 |
| `Threshold5_SMOTE` | 0.9236 | 0.8708 | 0.8809 | 0.8623 | 0.9226 | 0.8809 | 0.9938 |
| `Threshold5_KDE` | 0.9236 | 0.8792 | 0.8887 | 0.8699 | 0.9226 | 0.8887 | 0.9936 |
| `Threshold10_Original` | 0.9437 | 0.9444 | 0.9251 | 0.9210 | 0.9422 | 0.9251 | 0.9990 |
| `Threshold10_SMOTE` | 0.9437 | 0.9472 | 0.9336 | 0.9267 | 0.9422 | 0.9336 | 0.9995 |
| `Threshold10_KDE` | 0.9437 | 0.9441 | 0.9350 | 0.9265 | 0.9422 | 0.9350 | 0.9996 |

The final training runtimes printed in Cell 37, in condition order, are approximately `0.17`, `0.80`, `1.43`, `0.05`, `0.11`, and `0.23` minutes. These are fit times for the six final models and exclude the tuning times in Section 8. Cell 38 displays a shorter table containing accuracy, macro F1, MCC, and balanced accuracy, while Cell 37 prints the full metric suite. [Notebook Cells 37–38]

Cell 38 attempts to add an AUC column named `ROC_AUC`, but `compute_metrics` stores it as `AUC_macro`. Consequently **the displayed Cell 38 table omits AUC**, even though Cell 37 prints it and Cell 39's full `final_df` export includes it. This is a presentation-key mismatch, not evidence that AUC was uncomputed. [Notebook Cells 17, 37–39]

---

## 11. Interpretation and Discussion

- At threshold 5, the observed held-out macro F1 increases from `0.8452` (Original) to `0.8623` (SMOTE) and `0.8699` (KDE). KDE and SMOTE have the same rounded accuracy (`0.9236`), while KDE has the higher macro recall and macro F1 on this split. These are observations for this split, without confidence intervals. [Cell 37]
- At threshold 10, all three conditions have the same rounded accuracy (`0.9437`). SMOTE has the highest held-out macro F1 (`0.9267`), narrowly above KDE (`0.9265`); KDE has the highest macro recall (`0.9350`) and AUC (`0.9996`). The small macro F1 difference does not establish a general ranking. [Cell 37]
- Threshold 10 has fewer samples and far fewer classes than threshold 5. Its higher scores cannot by themselves show that the frequency threshold, or a sampling method, caused a general performance gain; these are different classification tasks. [Cells 10, 12, 37]
- Macro metrics give each species equal weight, making them useful with many infrequent classes. OvR AUC is very high in all six runs, but it summarizes class-versus-rest ranking and does not substitute for species-level error analysis. No confusion matrices or per-class results were generated to locate errors among particular taxa. [Cells 17, 37–39]
- Deep trees and two-sample split settings occur among selected configurations, but the notebook does not report training scores or train/test gaps. **Overfitting magnitude is Not specified in the notebook**. The held-out test offers one generalization estimate from a single stratified split; uncertainty across alternative splits, biological sources, or sequence groups is not assessed. [Cells 13, 21, 26–31, 37]

The highest training-CV macro F1 in each threshold is from KDE (`0.8567` at threshold 5 and `0.9323` at threshold 10). The threshold-10 held-out macro F1 is instead marginally higher for SMOTE. This illustrates why the two stages should remain separately labeled. The notebook does not identify a single final condition chosen **before** evaluating all six test results. [Cells 26–31, 37]

---

## 12. Model Interpretability, Figures, and Artifacts

The notebook does **not** calculate `feature_importances_`, permutation importance, SHAP values, decision paths, or per-species explanations. Feature-importance rankings are **Not specified in the notebook**. No plots or image outputs occur in its executed cells. A confusion matrix is available as an imported function but is not called; there is therefore no confusion-matrix figure or count table to cite from this run. [Notebook Cells 6, 23, 26–39]

| Artifact written by code | Contents | Source |
|:---|:---|:---|
| `rf_hyperparameter_tuning/rf_tuning_Threshold5_Original.csv`, `...Threshold5_SMOTE.csv`, `...Threshold5_KDE.csv`, and the three analogous threshold-10 files | Full `HalvingGridSearchCV.cv_results_` tables, one per condition | Cells 25–31 |
| `rf_hyperparameter_tuning/rf_best_hyperparameters_all_experiments.csv` | Six best configurations, CV macro F1, tuning runtime | Cell 32 |
| `rf_best_hyperparameters.csv` | Rounded version of the best-configuration summary | Cells 34–35 |
| `rf_final_tuned_results.csv` | Six final test rows with selected settings, CV score, runtimes, and all metrics, including `AUC_macro` | Cells 37–39 |

These relative paths refer to the notebook's working directory; its execution output printed `/home/sagemaker-user`. CSVs with the same basenames were committed at the `Random_Forest` folder root and are currently deleted in this checkout. The notebook writes `rf_best_hyperparameters_all_experiments.csv` inside `rf_hyperparameter_tuning/`, whereas the committed copy was at the folder root; the copy or move that placed it there is **Not specified in the notebook**. This documentation does not recreate or overwrite the CSVs. No trained model serialization (`joblib`, pickle, etc.), test predictions, or probability arrays are saved by the notebook. [Notebook Cells 4, 25–32, 35, 37–39; repository tree and working-tree status at documentation audit]

---

## 13. Reproducibility and Methodological Notes

1. **Seeds:** `RANDOM_STATE=42` is used for the stratified holdout, stratified search folds, and Random Forest initialization. SMOTE, PCA, and KDE resampling also use literal seed `42`. No repeated holdout or repeated CV is run. [Cells 6, 13, 15, 23]
2. **Search resource:** All selected configurations use the 200-tree upper budget. The notebook does not explore more trees. [Cells 21, 26–31]
3. **Sampling intensity:** `target_per_class=30` does not balance classes already above 30; actual synthetic counts and skipped KDE classes are not logged. [Cell 15]
4. **Leakage scope:** The executed code keeps the test set out of tuning and generates synthetic data only from training subsets. It does not test sequence similarity or source-level independence across partitions. [Cells 13, 15, 23, 37]
5. **Selection scope:** Search selects hyperparameters within each of six fixed conditions. Choosing a single condition after inspecting all six held-out test scores would be a further selection step and is not documented as a predeclared procedure. [Cells 26–31, 37]
6. **Unavailable detail:** Exact dataset snapshot identifiers, per-species test supports, test-set uncertainty, per-class errors, feature rankings, and saved model paths are **Not specified in the notebook**. [Cells 5, 10, 37–39]

---

## 14. Notebook and Documentation Discrepancy Register

| Location | Stated or displayed | Executed evidence and documentation decision |
|:---|:---|:---|
| Notebook Cells 1 and 22, plus the repository's `CLASSICAL_BENCHMARK_COMMON_PROTOCOL.md` | Notebook Markdown says no held-out test set; the common protocol says 100% of samples are evaluated by CV | Cell 13 creates stratified 80/20 partitions; Cells 26–31 search **only training rows**; Cell 37 evaluates held-out rows. The common protocol's separate statement that there is no **external** test dataset remains true for RF. |
| Notebook Cells 1 and 14 | KDE PCA retains 95% variance | Cell 15 sets integer `n_components=min(count-1, 50)` and does not enforce 95% variance. This document reports the code. |
| Notebook Cell 38 | Conditional display checks for `ROC_AUC` | Cells 17 and 37 use `AUC_macro`; the Cell 38 summary omits AUC. This document takes AUC from the printed Cell 37 outputs. |
| Notebook Cell 19 and import in Cell 6 | A standalone CV runner and `HalvingRandomSearchCV` are defined/imported | Neither is used in the six executed searches; Cell 23 uses `HalvingGridSearchCV`. |
| Repository `CLASSICAL_BENCHMARK_COMMON_PROTOCOL.md` | Normalization stated as division by all $L-4+1$ windows | RF Cell 8 divides by the number of **canonical** counted windows. This document follows RF Cell 8. |
| Notebook Cell 32 versus committed CSV path | Cell 32 writes `rf_hyperparameter_tuning/rf_best_hyperparameters_all_experiments.csv` | Repository history stores a same-named CSV at the `Random_Forest` root. Its values match the displayed Cell 32 table; how it was relocated is **Not specified in the notebook**. |

The previous tracked file `Random_forest explanation (to be updated)` contains no substantive text and is deleted in the current working tree, so there is no prior Random Forest narrative to preserve. The deleted CSV artifacts are not restored or modified here. The XGBoost methods file supplies the numbered research-document structure, while the Random Forest notebook governs every model-specific claim and result. [Repository status and tracked file at audit; `Classical_Benchmark/XGBoost/XGBOOST_BENCHMARK_METHODS.md`]

---

## 15. Research Paper Reference

### Concise methodology

The study encodes each diatom DNA barcode sequence as a 256-dimensional vector of canonical tetranucleotide relative frequencies and labels each row by `Species`. For each of two abundance-filtered datasets, a stratified 80/20 train/test split is made with seed 42. Three Random Forest conditions per dataset use the original training data, capped SMOTE, or capped PCA-space KDE. Within each training partition, a five-fold stratified `HalvingGridSearchCV` selects depth, split threshold, and feature-subset rule by macro F1 while increasing the tree budget from 50 to 200. A new model with the selected settings is fitted to the full training partition and evaluated on the held-out test rows. [Notebook Cells 8, 10, 12–15, 21, 23, 26–31, 37]

### Experimental setup at a glance

| Item | Verified setting |
|:---|:---|
| Task | Multiclass `Species` classification from `Sequence` [Cells 8, 10] |
| Datasets | `merged_min5.csv`: 3,665 rows / 279 classes; `merged_min10.csv`: 2,482 rows / 97 classes [Cells 5, 10] |
| Features | 256 `float64` canonical 4-mer frequencies; denominator is canonical count [Cells 8, 10] |
| Train / held-out test | 2,932 / 733 (threshold 5); 1,985 / 497 (threshold 10); stratified, seed 42 [Cell 13] |
| Sampling | Original; SMOTE to 30 below-cap samples per class; KDE to 30 for eligible classes with at least three samples [Cells 15, 23] |
| Search | `HalvingGridSearchCV`, 5 stratified folds on training rows, macro F1, factor 2, 36 → 18 → 9 candidates [Cells 21, 23, 26–31] |
| Test evaluation | One reported held-out evaluation for each of six configurations; same test partition reused within a threshold [Cell 37] |

### Selected hyperparameters

| Condition | Trees | Depth | Min. split | Max. features | Training CV macro F1 |
|:---|---:|:---:|---:|:---:|---:|
| T5 Original | 200 | `None` | 2 | `'log2'` | 0.8150 |
| T5 SMOTE | 200 | `None` | 2 | `'log2'` | 0.8385 |
| T5 KDE | 200 | 30 | 5 | `'sqrt'` | 0.8567 |
| T10 Original | 200 | 30 | 5 | `'log2'` | 0.9104 |
| T10 SMOTE | 200 | 30 | 5 | `'log2'` | 0.9271 |
| T10 KDE | 200 | `None` | 2 | `'sqrt'` | 0.9323 |

All rows also use forest `random_state=42` and `n_jobs=1`. Search scores are `best_score_` from five folds within the training partition. [Notebook Cells 23, 26–34]

### Verified held-out evaluation metrics

| Condition | Test $N$ | Accuracy | Macro precision | Macro recall | Macro F1 | MCC | Balanced accuracy | Macro OvR AUC |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| T5 Original | 733 | 0.9100 | 0.8582 | 0.8578 | 0.8452 | 0.9088 | 0.8578 | 0.9968 |
| T5 SMOTE | 733 | 0.9236 | 0.8708 | 0.8809 | 0.8623 | 0.9226 | 0.8809 | 0.9938 |
| T5 KDE | 733 | 0.9236 | 0.8792 | 0.8887 | 0.8699 | 0.9226 | 0.8887 | 0.9936 |
| T10 Original | 497 | 0.9437 | 0.9444 | 0.9251 | 0.9210 | 0.9422 | 0.9251 | 0.9990 |
| T10 SMOTE | 497 | 0.9437 | 0.9472 | 0.9336 | 0.9267 | 0.9422 | 0.9336 | 0.9995 |
| T10 KDE | 497 | 0.9437 | 0.9441 | 0.9350 | 0.9265 | 0.9422 | 0.9350 | 0.9996 |

Values are rounded directly from Cell 37's printed outputs. For exact saved decimal values, see `rf_final_tuned_results.csv` if that historical artifact is restored; it is absent from the current working tree. [Notebook Cells 37–39]

### Findings and equations to retain

- Report within-threshold, held-out differences as observations from one split. At threshold 5, KDE has the highest observed macro F1; at threshold 10, SMOTE's macro F1 is very slightly above KDE's. Do not infer statistical significance or a universal winner. [Cell 37]
- Keep the CV selection scores separate from final test metrics. The six arm-specific models were tuned independently; no single model was predeclared as the overall winner. [Cells 26–31, 37]
- Explain 4-mer encoding with $X_{ij}=c_i(m_j)/\sum_\ell c_i(m_\ell)$ for positive canonical count, or zero otherwise; explain tree splitting with $G=1-\sum_cp_c^2$ and $\Delta G=G_{\rm parent}-(n_L/n)G_L-(n_R/n)G_R$; explain forest probabilities with $\hat p(c\mid x)=B^{-1}\sum_b\hat p_b(c\mid x)$. The first equation is implemented by Cell 8; the latter two describe the model family and are not separately instrumented in the notebook. [Cells 8, 23]
- State limitations: no species-level confusion matrix, no feature importance, no repeated-split uncertainty, and no verification of sequence/source independence between train and test. [Cells 6, 13, 37–39]
