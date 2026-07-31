# Diatom Species Classification Using GenBank *rbcL* DNA Sequences

## Overview

This project investigates the feasibility of **automated diatom species identification** from chloroplast *rbcL* gene sequences using classical machine learning classifiers. Diatoms (Bacillariophyta) are unicellular microalgae widely used as bioindicators for water quality assessment, paleoclimatology, and environmental monitoring. Accurate species-level identification traditionally requires expert microscopy; this work explores whether DNA barcoding combined with k-mer frequency features can serve as a reliable, scalable alternative.

Four classifiers — **Multinomial Naive Bayes**, **Linear SVM**, **Random Forest**, and **XGBoost** — are trained and evaluated under identical experimental conditions (same features, same data splits) to provide a fair comparison.

## Dataset

| Property | Value |
|---|---|
| **Source** | NCBI GenBank (nucleotide database) |
| **Query** | `"Bacillariophyta"[Organism] AND rbcL[All Fields]` filtered for genomic, chloroplast, DDBJ/EMBL/GenBank records |
| **Gene** | *rbcL* (ribulose-1,5-bisphosphate carboxylase/oxygenase large subunit) |
| **Format** | GenBank flat files, parsed into tabular CSV |
| **Total sequences (after cleaning & filtering)** | **1,478** |
| **Number of species (classes)** | **64** |
| **Sequence length range** | 436–1,480 bp |
| **Mean sequence length** | ~1,193 bp |
| **Median sequence length** | ~1,331 bp |
| **Minimum sequences per species** | 10 (species with fewer than 10 sequences were excluded) |

Each record contains: Accession, Species, Genus, Kingdom, Phylum, Class, Order, Family, Length, Sequence, and N_fraction (fraction of ambiguous bases).

### Class Distribution

The dataset is **imbalanced**. The largest class (*Pinnularia borealis complex sp.*) has 15 test samples while 8 classes have only 1 test sample each. This imbalance is reflected in per-class performance, particularly for rare species.

## Data Preprocessing

The preprocessing pipeline (implemented in separate Python scripts) consists of the following steps:

1. **Download** — All *rbcL* chloroplast sequences for Bacillariophyta were bulk-downloaded from NCBI GenBank via the Entrez API (`data_download.py`).

2. **Extraction** — Taxonomic metadata (Species, Genus, Family, Order, Class, Phylum, Kingdom) and nucleotide sequences were parsed from GenBank flat files into a CSV (`data_extractor.py`).

3. **Cleaning** (`data_clean.py`):
   - Removed duplicate accessions
   - Removed duplicate Species + Sequence pairs
   - Standardized sequences to uppercase, removed whitespace
   - Filtered out sequences containing non-standard bases (only A, T, G, C, N retained)
   - Removed sequences shorter than **400 bp**
   - Removed sequences with >**5% ambiguous bases** (N fraction > 0.05)

4. **Filtering** (`data_divider.py`):
   - Created dataset subsets requiring a minimum of 5, 10, or 20 sequences per species
   - The **min-10** subset (`diatom_rbcl_min10.csv`, 1,478 sequences, 64 species) was used for modeling

5. **Train/Validation/Test Split** (`train_split.py`):
   - **Stratified** split preserving class proportions across all partitions
   - `random_state=42` for reproducibility

| Split | Samples | Proportion |
|---|---|---|
| Train | 1,034 | 70% |
| Validation | 222 | 15% |
| Test | 222 | 15% |

All 64 species are represented in every split.

## Feature Engineering

### K-mer Frequency Vectors

DNA sequences were converted into feature vectors using a **k-mer (subsequence) approach**:

1. **K-mer generation** — Each sequence is decomposed into overlapping subsequences of length **k = 6** using a sliding window. For example, `ATGCATG` with k=3 produces `ATG TGC GCA CAT ATG`.

2. **Vectorization** — `sklearn.feature_extraction.text.CountVectorizer` treats each k-mer as a "word" and each sequence's k-mer string as a "document," producing a **bag-of-words frequency matrix**.

3. **Vocabulary size** — The fitted vocabulary contains **3,917 unique 6-mers**.

4. The vectorizer was fit **only on training data** (`fit_transform` on train, `transform` on validation/test) to prevent data leakage.

This produces a sparse matrix of shape **(n_samples × 3,917)** for each split.

## Models Implemented

---

### Model 1: Multinomial Naive Bayes

**Description** — A probabilistic classifier based on Bayes' theorem with the "naive" assumption of feature independence. Particularly well-suited for text classification and count/frequency data, making it a natural baseline for k-mer frequency vectors.

**Implementation** — `sklearn.naive_bayes.MultinomialNB` with default hyperparameters (α = 1.0 Laplace smoothing).

| Metric | Value |
|---|---|
| Validation Accuracy | **88.74%** |
| Test Accuracy | **87.39%** |
| Macro Precision | 0.8323 |
| Macro Recall | 0.8394 |
| Macro F1-Score | 0.8238 |
| Weighted Precision | 0.8685 |
| Weighted Recall | 0.8739 |
| Weighted F1-Score | 0.8591 |
| Classes with Perfect F1 (1.0) | 39 / 64 |
| Classes with Zero F1 (0.0) | 6 / 64 |

**Strengths:**
- Extremely fast to train (suitable as a baseline)
- Handles high-dimensional sparse data naturally
- Achieved 87%+ accuracy with no tuning
- 39 out of 64 species classified perfectly

**Weaknesses:**
- Highest number of completely failed species (6 classes with F1 = 0.0)
- The naive independence assumption is violated by k-mer sequences, which are inherently overlapping and correlated
- Struggles with morphologically similar or closely related species (e.g., *Amphora sp.*, *Surirella sp.*, *Halamphora sp.*)
- Confusion between *Pinnularia borealis* and *P. borealis complex sp.* (precision 0.62 / 0.90, significant cross-misclassification)

**Observations:**
- Lowest overall accuracy of all four models
- Despite its simplicity, it correctly classifies the majority of well-represented species
- The gap between macro (0.82) and weighted (0.86) F1 indicates that performance on rare species drags down the average

---

### Model 2: Linear SVM

**Description** — A maximum-margin classifier that finds a hyperplane separating classes in the high-dimensional k-mer feature space. Linear SVMs are highly effective for text classification and high-dimensional sparse data.

**Implementation** — `sklearn.svm.LinearSVC` with `random_state=42` and `max_iter=2000` (increased from default 1000 to ensure convergence).

| Metric | Value |
|---|---|
| Validation Accuracy | **93.69%** |
| Test Accuracy | **90.99%** |
| Macro Precision | 0.8959 |
| Macro Recall | 0.9091 |
| Macro F1-Score | 0.8889 |
| Weighted Precision | 0.9225 |
| Weighted Recall | 0.9099 |
| Weighted F1-Score | 0.9000 |
| Classes with Perfect F1 (1.0) | 46 / 64 |
| Classes with Zero F1 (0.0) | 2 / 64 |

**Strengths:**
- Second-best test accuracy (90.99%)
- Fewest completely failed species (only 2 with F1 = 0.0)
- 46 species classified perfectly — the most of any model
- Strong macro recall (0.91), meaning it handles minority classes better than average
- Highest weighted precision (0.9225) of all models

**Weaknesses:**
- *Nitzschia sp. (in: diatoms)* had extremely poor recall (0.14; only 1 of 7 correctly classified), suggesting the linear decision boundary misroutes this taxon
- Confusion in the *Fragilaria* complex (*F. radians* vs. *Fragilaria sp.*)
- Required `max_iter=2000` to converge, suggesting the optimization landscape is challenging

**Observations:**
- Substantial improvement over Naive Bayes (+3.6 percentage points test accuracy)
- The high number of perfect-F1 classes (46) with only 2 zero-F1 classes makes it the most "reliable" model on a per-species basis
- The *Nitzschia sp.* failure (F1 = 0.25) is an outlier — the SVM's rigid linear boundary may not accommodate the within-genus variability of this catch-all taxon

---

### Model 3: Random Forest

**Description** — An ensemble of decision trees, each trained on a bootstrap sample of the data with random feature subsets. The final prediction is determined by majority vote. Random Forests are robust to overfitting and handle high-dimensional data well.

**Implementation** — `sklearn.ensemble.RandomForestClassifier` with:

| Hyperparameter | Value |
|---|---|
| `n_estimators` | 300 |
| `random_state` | 42 |
| `n_jobs` | -1 (all CPU cores) |

| Metric | Value |
|---|---|
| Validation Accuracy | **94.14%** |
| Test Accuracy | **93.24%** |
| Macro Precision | 0.8925 |
| Macro Recall | 0.9101 |
| Macro F1-Score | 0.8983 |
| Weighted Precision | 0.9183 |
| Weighted Recall | 0.9324 |
| Weighted F1-Score | 0.9228 |
| Classes with Perfect F1 (1.0) | 48 / 64 |
| Classes with Zero F1 (0.0) | 4 / 64 |

**Strengths:**
- **Highest test accuracy** of all four models (**93.24%**)
- **Highest macro F1** (0.8983) and **highest weighted F1** (0.9228)
- 48 out of 64 species classified perfectly — more than any other model
- Best at resolving the *Pinnularia borealis* / *P. borealis complex sp.* confusion (10/11 and 14/15 correct, respectively)
- Robust handling of the imbalanced dataset

**Weaknesses:**
- 4 classes with F1 = 0.0 (more than Linear SVM's 2)
- *Amphora sp.* and *Halamphora sp.* remain unclassifiable (0 correct predictions)
- *Nitzschia sp.* recall is moderate (0.57), indicating some confusion within the *Nitzschia* genus
- Slower training than Naive Bayes and SVM due to 300 decision trees

**Observations:**
- Achieved the best overall balance between accuracy and per-class reliability
- The ensemble approach effectively captures complex feature interactions in k-mer space
- The *Cylindrotheca closterium* → *Nitzschia sp.* confusion (2 of 6 samples misclassified) persists, likely reflecting genuine sequence similarity between these genera

---

### Model 4: XGBoost

**Description** — A gradient boosted tree ensemble that builds trees sequentially, with each tree correcting the residual errors of the previous ones. XGBoost is known for strong performance on structured/tabular data.

**Implementation** — `xgboost.XGBClassifier` with:

| Hyperparameter | Value |
|---|---|
| `eval_metric` | mlogloss |
| `random_state` | 42 |
| `n_estimators` | 300 |
| `max_depth` | 6 |
| `learning_rate` | 0.1 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |

Note: Because XGBoost requires numeric class labels, a `LabelEncoder` was used to transform species names to integers before training, with predictions decoded back to strings for evaluation.

| Metric | Value |
|---|---|
| Validation Accuracy | **94.14%** |
| Test Accuracy | **90.54%** |
| Macro Precision | 0.8518 |
| Macro Recall | 0.8666 |
| Macro F1-Score | 0.8455 |
| Weighted Precision | 0.8988 |
| Weighted Recall | 0.9054 |
| Weighted F1-Score | 0.8885 |
| Classes with Perfect F1 (1.0) | 37 / 64 |
| Classes with Zero F1 (0.0) | 5 / 64 |

**Strengths:**
- Tied for highest validation accuracy (94.14%) with Random Forest
- Capable of capturing complex non-linear feature interactions
- Strong overall accuracy (>90%)

**Weaknesses:**
- Fewest perfectly classified species (37/64) despite strong overall accuracy
- 5 classes with F1 = 0.0 — second worst after Naive Bayes
- Notable 3.6-point gap between validation (94.14%) and test (90.54%) accuracy, suggesting mild overfitting
- *Nitzschia sp.* recall is the worst of all models (0.29; only 2 of 7 correct)
- *Melosira varians* completely fails (F1 = 0.0) — a species that all other models classify correctly
- Lowest macro precision (0.8518) and macro F1 (0.8455) of all models

**Observations:**
- Despite being the most parameter-rich model, XGBoost does not outperform simpler alternatives on this dataset
- The large val–test accuracy gap (3.6 points) is the biggest of any model, indicating possible overfitting to the training distribution
- With only 1,034 training samples across 64 classes, the dataset may be too small for XGBoost's capacity — regularization hyperparameters (subsample, colsample_bytree) partially mitigate this but are insufficient
- The failure on *Melosira varians* (which other models handle perfectly) suggests the sequential boosting may overfit to noise in rare classes

## Results Summary

| Metric | Naive Bayes | Linear SVM | Random Forest | XGBoost |
|---|---|---|---|---|
| **Validation Accuracy** | 88.74% | 93.69% | **94.14%** | **94.14%** |
| **Test Accuracy** | 87.39% | 90.99% | **93.24%** | 90.54% |
| **Macro Precision** | 0.8323 | **0.8959** | 0.8925 | 0.8518 |
| **Macro Recall** | 0.8394 | 0.9091 | **0.9101** | 0.8666 |
| **Macro F1-Score** | 0.8238 | 0.8889 | **0.8983** | 0.8455 |
| **Weighted Precision** | 0.8685 | **0.9225** | 0.9183 | 0.8988 |
| **Weighted Recall** | 0.8739 | 0.9099 | **0.9324** | 0.9054 |
| **Weighted F1-Score** | 0.8591 | 0.9000 | **0.9228** | 0.8885 |
| **Perfect F1 Classes** | 39 / 64 | 46 / 64 | **48 / 64** | 37 / 64 |
| **Zero F1 Classes** | 6 / 64 | **2 / 64** | 4 / 64 | 5 / 64 |
| **Val–Test Gap** | 1.35 pp | 2.70 pp | **0.90 pp** | 3.60 pp |
| ROC-AUC | Not computed | Not computed | Not computed | Not computed |
| Training Time | Not recorded | Not recorded | Not recorded | Not recorded |

## Model Comparison

| Model | Validation Accuracy | Test Accuracy |
|---|---|---|
| Multinomial Naive Bayes | 0.8874 (88.74%) | 0.8739 (87.39%) |
| Linear SVM | 0.9369 (93.69%) | 0.9099 (90.99%) |
| **Random Forest** | **0.9414 (94.14%)** | **0.9324 (93.24%)** |
| XGBoost | 0.9414 (94.14%) | 0.9054 (90.54%) |

## Best Performing Model

### 🏆 Random Forest (Test Accuracy: 93.24%)

The Random Forest classifier is the **best-performing model** based on the notebook evidence, for the following reasons:

1. **Highest test accuracy** (93.24%) — outperforming the second-best Linear SVM by 2.25 percentage points.

2. **Highest macro F1-score** (0.8983) — indicating the best balanced performance across all 64 species, including rare ones.

3. **Most perfectly classified species** (48/64) — three-quarters of all species achieve perfect precision, recall, and F1.

4. **Smallest validation–test gap** (0.90 pp) — suggesting the model generalizes well and is not overfitting to the training data, unlike XGBoost (3.60 pp gap).

5. **Strong per-class consistency** — the ensemble of 300 trees averages out individual tree errors, producing the most stable species-level predictions.

The Random Forest's superiority likely stems from its ability to capture **non-linear feature interactions** in the high-dimensional k-mer space through tree-based splits, while its bagging procedure provides **built-in regularization** that prevents overfitting on this relatively small dataset (1,034 training samples).

## Key Findings

1. **K-mer frequency vectors work well for diatom DNA classification.** Even the simplest model (Naive Bayes) achieves 87.4% accuracy across 64 species using only 6-mer counts, demonstrating that k-mer frequencies capture meaningful taxonomic signal from *rbcL* sequences.

2. **Ensemble methods outperform single models.** Random Forest (93.2%) provides a clear advantage over both the linear models (NB: 87.4%, SVM: 91.0%) and even the more complex XGBoost (90.5%).

3. **Model complexity does not guarantee better performance.** XGBoost, despite having the most hyperparameters and the highest model capacity, is outperformed by Random Forest. This suggests the dataset size (1,034 training samples) is insufficient to fully leverage XGBoost's capacity.

4. **Certain species are consistently misclassified across all models.** *Amphora sp.*, *Psammodictyon panduriforme var. continuum*, and *Surirella sp.* achieve F1 = 0.0 in three or more models. These failures likely reflect either (a) genuine sequence similarity with other taxa, (b) taxonomic ambiguity in the genus-level "sp." labels, or (c) insufficient training examples.

5. **Genus-level confusion is a recurring pattern.** Misclassifications concentrate within genera: *Nitzschia* spp., *Pinnularia borealis* vs. *P. borealis complex sp.*, *Fragilaria* spp., and *Ulnaria* spp. This is biologically expected — closely related species share conserved *rbcL* sequences.

6. **Linear SVM has the best per-species reliability.** Despite slightly lower overall accuracy than Random Forest, the SVM has the fewest zero-F1 classes (2/64), making it the safest choice if minimizing total failures is the priority.

## Limitations

1. **Small dataset.** Only 1,478 sequences across 64 species (minimum 10 per species). Many classes have very few test samples (8 classes with only 1 test sample), making per-class metrics statistically unreliable.

2. **Class imbalance.** Species representation ranges from 10 to over 100 sequences. No class balancing techniques (oversampling, class weights, SMOTE) were applied.

3. **Single gene marker.** Only the *rbcL* gene was used. Multi-locus approaches (e.g., combining *rbcL* + 18S rDNA) could provide stronger discriminative power.

4. **No hyperparameter tuning.** All models were run with a single set of hyperparameters. No grid search, random search, or cross-validation-based tuning was performed.

5. **Simple feature representation.** Only raw k-mer counts with k=6 were used. Alternative k values, TF-IDF weighting, or higher-order n-gram combinations were not explored.

6. **No ROC-AUC or training time reported.** These metrics would provide additional insight into model discrimination ability and computational cost.

7. **Taxonomic ambiguity.** Many class labels use "sp." designations (e.g., *Amphora sp.*, *Navicula sp.*), which may group multiple undescribed species under a single label, creating inherent noise in the classification target.

## Challenges Encountered

1. **LinearSVC convergence** — The default `max_iter=1000` was insufficient for the high-dimensional k-mer feature space. Increasing to `max_iter=2000` resolved the convergence warning.

2. **XGBoost label encoding** — XGBoost requires numeric class labels for multiclass classification. A `LabelEncoder` was needed to map species names to integers and decode predictions back to strings.

3. **Package installation** — A typo in the pip install command (`matpllotlib` instead of `matplotlib`) prevented initial installation; `xgboost` also required separate installation.

## Future Work

- **Hyperparameter optimization** — Grid/random search with cross-validation for all models
- **Alternative k-mer sizes** — Systematic evaluation of k = 3, 4, 5, 6, 7, 8
- **TF-IDF weighting** — Replace raw counts with TF-IDF to down-weight ubiquitous k-mers
- **Class balancing** — Apply SMOTE, class weights, or stratified oversampling for rare species
- **Deep learning** — Evaluate CNN or transformer-based models (e.g., DNABERT) on raw sequences
- **Multi-locus data** — Incorporate additional barcode markers beyond *rbcL*
- **Ensemble stacking** — Combine predictions from the four models via a meta-learner
- **Expanded dataset** — Include sequences from BOLD Systems or Diat.barcode for broader taxonomic coverage

## Requirements

The following packages are required (inferred from notebook imports):

```
pandas >= 3.0
scikit-learn >= 1.9
xgboost >= 3.3
matplotlib (optional, for visualization)
seaborn (optional, for visualization)
```

Python version: **3.13.14**

## Repository Structure

```
genbank model/
├── models.ipynb                        # Main experiment notebook (all 4 models)
├── train_split.py                      # Stratified train/val/test split script
├── train.csv                           # Training set (1,034 sequences)
├── val.csv                             # Validation set (222 sequences)
├── test.csv                            # Test set (222 sequences)
├── diatom_rbcl_min10.csv              # Source dataset (≥10 seq/species, 1,478 rows)
├── naive_bayes_confusion_matrix.csv   # NB confusion matrix (64×64)
├── naive_bayes_predictions.csv        # NB test predictions with correctness flag
├── svm_confusion_matrix.csv           # SVM confusion matrix
├── svm_predictions.csv                # SVM test predictions
├── random_forest_confusion_matrix.csv # RF confusion matrix
├── random_forest_predictions.csv      # RF test predictions
├── xgboost_confusion_matrix.csv       # XGBoost confusion matrix
├── xgboost_predictions.csv            # XGBoost test predictions
└── model_comparison.csv               # Summary table of all 4 models

data extraction/                        # Parent directory
├── data_download.py                    # GenBank bulk download via Entrez API
├── data_extractor.py                   # Parse GenBank files to CSV
├── data_clean.py                       # Quality filtering & deduplication
├── data_divider.py                     # Min-sequence-per-species filtering
├── eda.py                              # Exploratory data analysis
├── diatom_rbcl_dataset.csv            # Raw extracted dataset
├── diatom_rbcl_dataset_clean.csv      # Cleaned dataset
├── diatom_rbcl_min5.csv               # ≥5 sequences/species subset
├── diatom_rbcl_min10.csv              # ≥10 sequences/species subset
└── diatom_rbcl_min20.csv              # ≥20 sequences/species subset
```
