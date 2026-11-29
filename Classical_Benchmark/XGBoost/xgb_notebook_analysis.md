# XGBoost Benchmark Notebook — Structured Internal Analysis

## Notebook Identity

| Item | Value |
|---|---|
| File | `XGBoost_Benchmark_Results.ipynb` |
| Kernel | `Python (XGBoost Env)` — Python 3.13.14 |
| Total cells | 67 (60 historical and 7 appended) |
| Historical archive | Cells 49–52 contain the archived full-data evaluation |
| XGBoost version | 3.4.0 (CUDA 13.3, GPU-enabled, `tree_method='hist'`) |

---

## Section 17 — 80/20 fixed-parameter evaluation

The notebook appends this section after the 60 historical cells. The original cells and output records were preserved byte for byte. Cell numbers below are one-based.

| Cell | Purpose |
|---|---|
| 61 | Protocol, run instructions, and historical tuning limitations |
| 62 | Dependencies, full-precision winners, 4-mer encoding, ordered-input checks, species mapping, and split creation |
| 63 | Capped resampling, CUDA probe and CPU fallback, model fit and inference, and metric definitions |
| 64 | Executes the benchmark and exports the separate test and CV tables, predictions, and models |
| 65–67 | Documents, generates, and displays the held-out figures and training diagnostics |

Each threshold has one shared split matching the Random Forest row indices. Threshold 5 uses 2,932 training rows and 733 test rows with four-fold training CV. Threshold 10 uses 1,985 training rows and 497 test rows with five-fold training CV. Every fold and final model uses its full historical boosting-round count. Oversampling targets 30 training rows for each eligible minority class and occurs only on the current fitting partition. The final test predictions use probability argmax with no confidence cutoff. [Methods and complete score tables](XGBOOST_BENCHMARK_METHODS.md#current-8020-evaluation)

### Verified results and artifact provenance

| Experiment | Accuracy | Macro precision | Macro recall | Macro F1 | MCC | Balanced accuracy | Macro OvR ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Threshold5_Original | 0.8990 | 0.8358 | 0.8406 | 0.8235 | 0.8977 | 0.8406 | 0.9932 |
| Threshold5_SMOTE | 0.9045 | 0.8568 | 0.8629 | 0.8459 | 0.9033 | 0.8629 | 0.9951 |
| Threshold5_KDE | 0.9154 | 0.8494 | 0.8641 | 0.8438 | 0.9143 | 0.8641 | 0.9962 |
| Threshold10_Original | 0.9376 | 0.9336 | 0.9221 | 0.9146 | 0.9360 | 0.9221 | 0.9993 |
| Threshold10_SMOTE | 0.9416 | 0.9352 | 0.9287 | 0.9206 | 0.9401 | 0.9287 | 0.9989 |
| Threshold10_KDE | 0.9396 | 0.9341 | 0.9313 | 0.9205 | 0.9380 | 0.9313 | 0.9990 |

The six CUDA runs produced 27 CV fold records, six model files, and 22 inline figures with matching 300-DPI exports. Reloaded models reproduced the held-out predictions and probabilities. The test CSVs and figure inputs use the same disjoint 20% partitions, and the split files match the existing Naive Bayes exports. Use `Sample_ID` within the corresponding threshold for comparisons.

The historical search used the entire corresponding dataset, including the new test rows. The new fits keep those rows held out, and the fixed-parameter CV results retain the historical model-selection bias. Historical SMOTE and KDE targeted the majority-class count. Their selected parameter values may be suboptimal under the new cap of 30.

The remaining numbered sections document the historical notebook sections 1–16, including the full-dataset tuning, two CV reports, and archived full-data predictions.

---

## 1. Dataset

| Property | Threshold-5 | Threshold-10 |
|---|---|---|
| File | `merged_min5.csv` | `merged_min10.csv` |
| Rows (samples) | 3,665 | 2,482 |
| Classes (species) | 279 | 97 |
| Min class size (raw) | 5 | 10 |
| Max class size (raw) | 228 | 228 |
| Columns required | `Sequence`, `Species` | same |

The historical loader resolves both CSVs relative to the working directory.
Dataset origin (e.g., GenBank, BOLD, merged) is **not stated inside the notebook** — it is assumed to be pre-existing.
Class imbalance thresholds (5, 10) define the minimum number of samples a species must have to be retained in the dataset.

---

## 2. Feature Engineering

- **Method:** Tetranucleotide (k=4) frequency encoding.
- **k-mer set:** All 4^4 = 256 canonical DNA k-mers from alphabet {A, T, G, C}.
- **Non-standard IUPAC characters** (R, Y, W, M, K, S, B, etc.) are tolerated; k-mers containing them produce no matches and contribute 0 to frequency.
- **Normalization:** Each k-mer count is divided by the total number of canonical k-mers found in the sequence. If total = 0, frequencies are all 0.
- **Output shape:** (n_samples, 256) float64 numpy array.
- Processing progress is logged every 500 sequences.

---

## 3. Label Encoding

- scikit-learn `LabelEncoder` applied to species strings.
- Two independent encoders: `le_min5` (279 classes, 0-278) and `le_min10` (97 classes, 0-96).
- The `SampledXGBoost` wrapper applies a **per-fold internal LabelEncoder** during `.fit()` to handle potentially non-consecutive class labels after oversampling.

---

## 4. Preprocessing

- No scaling, normalization, or PCA applied to the main feature matrix before XGBoost training.
- PCA is used **only inside KDE oversampling**.
- No missing value imputation documented (assumed clean inputs).
- No feature selection is performed.

---

## 5. Historical oversampling methods

### 5a. Original (No oversampling)
- Training fold is used as-is.

### 5b. SMOTE
- Library: `imbalanced-learn` 0.14.2, `SMOTE`.
- `k_neighbors` is adaptively set to `min(5, min_class_count - 1)`.
- Classes with < 2 samples in the fold are excluded from SMOTE and kept unchanged.
- Applied **only to training folds**; validation fold is never modified.
- Expansion ratios observed:
  - Threshold-5: ~17.36x (3,665 to ~63,612 samples on full data)
  - Threshold-10: ~8.91x (2,482 to ~22,116 samples on full data)
- After SMOTE all classes are equalized to the majority class count (228).

### 5c. KDE (Gaussian Kernel Density Estimation)
- Applied per minority class.
- **PCA dimensionality reduction first:** `n_components = min(n_samples_in_class - 1, 50)`.
- KDE fitted in PCA space using Silverman's bandwidth rule.
- Synthetic samples drawn via `kde.resample(n_synthetic, seed=42)`.
- Inverse-PCA-transformed back to 256-dim space.
- Synthetic samples are clipped to [0, infinity) then **re-normalized per row** so each row sums to 1.
- Classes with < 3 samples in the fold are skipped.
- Singular matrix errors are caught and the class is skipped.

---

## 6. Experimental Configurations

Six independent experiments, forming a 2x3 factorial design:

| Exp | Name | Dataset | Sampling |
|---|---|---|---|
| 1 | Threshold5_Original | merged_min5.csv (3,665 / 279 classes) | Original |
| 2 | Threshold5_SMOTE | merged_min5.csv | SMOTE |
| 3 | Threshold5_KDE | merged_min5.csv | KDE |
| 4 | Threshold10_Original | merged_min10.csv (2,482 / 97 classes) | Original |
| 5 | Threshold10_SMOTE | merged_min10.csv | SMOTE |
| 6 | Threshold10_KDE | merged_min10.csv | KDE |

---

## 7. XGBoost Configuration

### Fixed parameters

| Parameter | Value |
|---|---|
| `objective` | `multi:softprob` |
| `eval_metric` | `mlogloss` |
| `tree_method` | `hist` |
| `device` | `cuda` (GPU acceleration, in SampledXGBoost) |
| `max_bin` | 64 |
| `random_state` | 42 |
| `verbosity` | 0 |

### Variable parameters (tuned per experiment)

| Parameter | Search Range |
|---|---|
| `n_estimators` | randint(200, 600) |
| `learning_rate` | loguniform(0.03, 0.3) |
| `max_depth` | randint(3, 9) |
| `min_child_weight` | randint(1, 11) |
| `gamma` | uniform(0, 5) |
| `subsample` | uniform(0.5, 0.5) i.e. [0.5, 1.0] |
| `colsample_bytree` | uniform(0.5, 0.5) i.e. [0.5, 1.0] |
| `reg_alpha` (L1) | loguniform(1e-3, 10) |
| `reg_lambda` (L2) | loguniform(1e-3, 10) |

> [!NOTE]
> `scale_pos_weight` is listed in the markdown description of Section 8 but is **absent from `param_distributions`** in the code. It was never actually searched. This is an inconsistency between documentation and implementation.

---

## 8. Hyperparameter Search

- **Algorithm:** `HalvingRandomSearchCV` (successive halving).
- **Scoring:** `f1_macro`.
- **CV inside search:** Stratified 5-fold, `shuffle=True`, `random_state=42`.
- **Initial candidates:** `n_candidates=50`.
- **Halving factor:** `factor=2`.
- **Min resources:** `min_resources=100` samples per candidate per fold.
- **n_jobs:** 4.
- **refit:** True.
- Halving progression (T5): 6 iterations: 50->25->13->7->4->2 candidates.
- Halving progression (T10): 5 iterations (stops earlier due to smaller dataset).

**Best CV F1-macro from tuning (inner loop) and runtimes:**

| Experiment | CV F1-macro | Runtime |
|---|---|---|
| T5_Original | 0.8058 | 161.73 min |
| T5_SMOTE | 0.8148 | 188.93 min |
| T5_KDE | 0.8105 | 182.96 min |
| T10_Original | 0.8758 | 83.83 min |
| T10_SMOTE | 0.8776 | 89.90 min |
| T10_KDE | 0.8744 | 83.49 min |

---

## 9. Best Hyperparameters (Selected by Tuning)

| Experiment | colsample | gamma | lr | max_depth | min_child_w | n_est | reg_alpha | reg_lambda | subsample |
|---|---|---|---|---|---|---|---|---|---|
| T5_Original | 0.6559 | 2.6003 | 0.1056 | 8 | 2 | 417 | 0.0630 | 0.0381 | 0.9633 |
| T5_SMOTE | 0.8238 | 0.0026 | 0.0676 | 5 | 7 | 397 | 0.1104 | 0.0467 | 0.6111 |
| T5_KDE | 0.9869 | 1.1639 | 0.0370 | 8 | 3 | 563 | 0.1140 | 0.2342 | 0.5232 |
| T10_Original | 0.8676 | 1.0454 | 0.1044 | 4 | 3 | 462 | 0.4365 | 1.8573 | 0.7776 |
| T10_SMOTE | 0.5971 | 0.3547 | 0.0748 | 8 | 3 | 342 | 0.0318 | 0.0024 | 0.7891 |
| T10_KDE | 0.5451 | 4.1765 | 0.0628 | 8 | 3 | 347 | 0.0201 | 0.0076 | 0.8556 |

---

## 10. Cross-Validation Protocol (Three Phases)

### Phase 1 — Hyperparameter Search (inner CV inside HalvingRandomSearchCV)
- Stratified 5-fold CV embedded inside HalvingRandomSearchCV.
- Score: f1_macro.

### Phase 2 — Intermediate Evaluation (Section 12)
- Function: `run_cv_experiment_with_early_stopping`
- Stratified 5-fold CV with best hyperparameters.
- Oversampling inside each training fold.
- Early stopping monitors a 10% subset of the fold after resampling, with patience of 20 rounds.
- Results stored in `final_results`.

### Phase 3 — Historical pooled out-of-fold evaluation (section 13)
- Function: `run_full_evaluation` (corrected version in Cell 42).
- Stratified 5-fold CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Oversampling **only on training fold** each iteration.
- The 10% early-stopping subset is drawn after fold resampling.
- Predictions collected as **Out-of-Fold (OOF)** predictions on the validation fold.
- Metrics computed:
  - (a) Per-fold metrics
  - (b) Mean +/- std across 5 folds
  - (c) Full OOF set metrics
- Confusion matrix, ROC curve, PR curve from **concatenated OOF predictions** (not training data).
- The full dataset supplies the resampling input for the final model used for SHAP and feature importance.

---

## 11. Training Procedure

- XGBClassifier instantiated fresh for each fold with best_params.
- Each resampled fold is split into 90% for fitting and 10% for early-stopping monitoring.
- Early stopping on `mlogloss`, patience = 20 rounds.
- GPU (CUDA) acceleration used in SampledXGBoost.
- Final model (for SHAP): trained on full dataset + oversampling.

---

## 12. Evaluation Metrics

| Metric | Averaging |
|---|---|
| Accuracy | -- |
| Precision | macro |
| Recall | macro |
| F1-score | macro |
| MCC | -- (multiclass MCC) |
| Balanced Accuracy | -- |
| ROC AUC | macro, OvR |

AUC is set to NaN if fewer than 2 classes exist in a fold or if probability shape mismatch occurs.

---

## 13. Historical results

### Phase 2 historical fold means (from `xgb_summary_all_experiments_cv_corrected.csv`)

| Experiment | Accuracy | Precision | Recall | F1 | MCC | Bal.Acc | AUC |
|---|---|---|---|---|---|---|---|
| T5_Original | 0.8898 | 0.8372 | 0.8434 | 0.8282 | 0.8884 | 0.8434 | 0.9960 |
| T5_SMOTE | 0.8977 | 0.8378 | 0.8572 | 0.8328 | 0.8964 | 0.8572 | 0.9935 |
| T5_KDE | 0.9042 | 0.8459 | 0.8652 | 0.8425 | 0.9030 | 0.8652 | 0.9958 |
| T10_Original | 0.9392 | 0.9392 | 0.9082 | 0.9111 | 0.9375 | 0.9082 | 0.9986 |
| T10_SMOTE | 0.9380 | 0.9307 | 0.9176 | 0.9117 | 0.9363 | 0.9176 | 0.9981 |
| T10_KDE | 0.9472 | 0.9380 | 0.9340 | 0.9269 | 0.9458 | 0.9340 | 0.9986 |

> [!IMPORTANT]
> These are historical fold means. The detailed phase 3 block also reports pooled OOF metrics. Both phases used the datasets that supplied the historical hyperparameter search.

### Archived / Superseded Results (from Cell 52 — biased, training-set evaluation)

| Experiment | Accuracy | F1 | MCC | AUC |
|---|---|---|---|---|
| T5_Original | 0.9787 | 0.9748 | 0.9784 | 0.9996 |
| T5_SMOTE | 0.9951 | 0.9954 | 0.9950 | 1.0000 |
| T5_KDE | 0.9940 | 0.9949 | 0.9939 | 1.0000 |
| T10_Original | 0.9875 | 0.9850 | 0.9872 | 1.0000 |
| T10_SMOTE | 0.9968 | 0.9966 | 0.9967 | 1.0000 |
| T10_KDE | 0.9907 | 0.9909 | 0.9905 | 1.0000 |

> [!WARNING]
> These numbers (~97-99.7%) are from training-set evaluation (model evaluated on the same data it was trained on). They are **explicitly declared superseded** in the notebook (Cell 49) and must not be used for reporting.

---

## 14. SHAP and Feature Importance

### XGBoost Native Feature Importance
- `model.feature_importances_` from final full-data model.
- Saved as CSV. Top 20 features plotted as horizontal bar chart.

### SHAP Analysis
- Library: `shap` 0.52.0.
- Explainer: `shap.TreeExplainer(model)`.
- Sample: up to 200 random samples from X (using `np.random.default_rng(42)`).
- For multiclass: mean absolute SHAP taken across classes.
- Two plots per experiment: SHAP Summary Plot (beeswarm) and SHAP Bar Plot (top 20 by mean |SHAP|).
- SHAP computed from the **final model trained on full data**, not CV fold models.
- Feature names: 256 canonical 4-mers (AAAA, AAAT, ..., TTTT).

---

## 15. Output Files

### Top-level CSVs and PNGs
- `xgb_best_hyperparameters.csv` — Best hyperparameters per experiment.
- `xgb_final_tuned_results.csv` — Phase 2 CV results.
- `xgb_threshold_optimization.csv` — Threshold optimization results.
- `xgb_summary_all_experiments.csv` — Summary (from archived pipeline; biased).
- `xgb_summary_all_experiments_cv_corrected.csv` — historical phase 2 CV fold means.
- `summary_best_per_experiment.csv` — Naive-Bayes-compatible format (biased).
- `summary_best_per_experiment_cv_corrected.csv` — NB-compatible format (corrected).
- `xgb_benchmark_comparison.png` — Bar charts (5 metrics x 6 experiments).
- `xgb_cv_threshold_comparison_overfitting_corrected.png` — Grouped by threshold.

### Per-experiment results (in `xgb_results/{experiment}/`) — 12 files each
- `*_best_params.json`, `*_confusion_matrix.png`, `*_feature_importance.csv`
- `*_metrics.json`, `*_model.json`, `*_model.joblib`
- `*_precision_recall.png`, `*_predictions.csv` (from archived pipeline, in-sample)
- `*_roc_curve.png`, `*_shap_bar.png`, `*_shap_summary.png`, `*_top_feature_importance.png`

> [!CAUTION]
> The `*_predictions.csv` files in `xgb_results/*/` are from the **archived biased pipeline** (Cell 52) and contain training-set predictions, not OOF predictions. The `*_oof_predictions.csv` files from the corrected pipeline are the valid prediction files.

### Hyperparameter tuning (`xgb_hyperparameter_tuning/`)
- `xgb_best_hyperparameters_all_experiments.csv`
- 6 x `xgb_tuning_{experiment}.csv` — Full HalvingRandomSearchCV cv_results_ (~66-68 KB each)

---

## 16. Threshold Optimization (Section 14)

Post-hoc confidence threshold sweep (0.05 to 0.99 in steps of 0.01).
For each threshold: only predictions with `max(y_proba) >= threshold` are evaluated.
Threshold maximizing macro F1 is selected; Coverage = fraction of samples above threshold.

> [!WARNING]
> Threshold optimization uses `all_eval_results[name]['y_proba']` from the **archived pipeline** (Cell 52). These are in-sample probabilities, not OOF. Results should be treated as indicative only.

| Experiment | Optimal Threshold | Best F1 | Coverage |
|---|---|---|---|
| T5_Original | 0.850 | 1.0000 | 37.05% |
| T5_SMOTE | 0.980 | 1.0000 | 39.32% |
| T5_KDE | 0.950 | 1.0000 | 91.79% |
| T10_Original | 0.850 | 1.0000 | 61.56% |
| T10_SMOTE | 0.980 | 0.9996 | 86.18% |
| T10_KDE | 0.990 | 1.0000 | **0.24%** |

The T10_KDE coverage of 0.24% at threshold 0.99 is a notable outlier.

---

## 17. Historical methodological notes

### Confirmed design decisions (explicit in notebook)
1. **Historical evaluation scope.** Historical tuning and CV use the full datasets. The appended section adds one 20% test split per dataset for the new fits.
2. **Historical selection bias.** Hyperparameter selection and the historical evaluation share the same data. Section 17 retains the selected parameters and their exposure to the test rows.
3. **Oversampling strictly inside training folds.** Enforced via `SampledXGBoost` and the corrected `run_full_evaluation`.
4. **Historical early stopping.** A 10% split of the resampled training fold monitors early stopping. The outer validation fold remains untouched.

### Ambiguities and issues identified

1. **`scale_pos_weight` discrepancy:** Listed in markdown as tuned but absent from `param_distributions` in code. Never searched. Documentation inconsistent with implementation.

2. **Two evaluation pipelines coexist in the same notebook.** Cell 42 (corrected OOF) and Cell 50 (old, biased). Cell 52 (old pipeline call) was **executed** and produced outputs. Files written to disk (`*_predictions.csv`, `*_metrics.json`) are from the biased run. The corrected run's outputs (`*_oof_predictions.csv`, per-fold JSON) are distinct files.

3. **Summary table discrepancy.** Cell 59 (`xgb_summary_all_experiments.csv`) reports **archived pipeline metrics** (0.97-0.99 Accuracy). The historical phase 2 fold means are in cell 48 (`xgb_summary_all_experiments_cv_corrected.csv`).

4. **Threshold optimization uses archived in-sample probabilities** (not OOF). Perfect F1 at high thresholds and 0.24% coverage for T10_KDE are artifacts of evaluating on training data.

5. **`device='cuda'` inconsistency.** `SampledXGBoost` hard-codes `device='cuda'`. The corrected `run_full_evaluation` (Cell 42) does **not** specify `device='cuda'`. The corrected final evaluation may have run on CPU.

6. **Historical KDE target and PCA.** Both oversamplers target the majority-class count. KDE passes the integer component count `min(n_samples - 1, 50)` to PCA, and its implementation uses no 95% variance cutoff.

7. **SHAP API version compatibility.** The code checks `isinstance(shap_values, list)` to branch between old and new SHAP API. Given shap 0.52.0 + XGBoost 3.4.0, the actual behavior at runtime should be verified.

8. **Dataset provenance and labels.** The extraction project documents the merged inputs. Section 17 exports the species names and their probability column order. [Data extraction and dataset splits](../../data_extraction/genbank_bold_french/README.md)

9. **`RANDOM_STATE` global constant is unused.** `RANDOM_STATE = 42` is defined but all functions hard-code `random_state=42` directly. The global constant serves no functional purpose.

10. **Historical aggregation.** The phase 2 summary averages the fold metrics. Phase 3 reports fold statistics and metrics recomputed on concatenated OOF predictions. These aggregates can differ, and the two runners also use different model settings.
