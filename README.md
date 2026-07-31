# Next Phase Roadmap

The initial phase of the project has been completed, including dataset collection, cleaning, merging, preprocessing, and evaluation using classical machine learning models.

Before proceeding with any implementation, thoroughly review and understand the entire project, including the codebase, datasets, notebooks, documentation, and project workflow. Ensure that all future work is consistent with the existing architecture and objectives.

---

## 1. Understand the Existing Project

Before making any changes:

- Study the complete project structure.
- Understand the data collection and cleaning pipeline.
- Understand how the merged datasets (`min5`, `min10`, and `min20`) were created.
- Review the machine learning pipeline, including preprocessing, feature extraction, model training, and evaluation.
- Familiarize yourself with the experimental results and current limitations.
- Avoid modifying existing functionality unless necessary, and maintain compatibility with the current workflow.

---

## 2. Statistical Significance Testing

The classical machine learning experiments have been completed using:

- Multinomial Naive Bayes
- Linear SVM
- Random Forest
- XGBoost

The next objective is to determine whether the observed differences in model performance are statistically significant.

Planned analyses include:

- McNemar's Test
- Cochran's Q Test
- Pairwise model comparisons
- Confidence interval estimation

This will provide stronger evidence when identifying the best-performing classifier.

---

## 3. DNABERT Fine-Tuning on the Merged Dataset

Train and evaluate DNABERT using the curated merged datasets:

- `merged_rbcl_min5.csv`
- `merged_rbcl_min10.csv`

The objectives are to:

- Fine-tune DNABERT for diatom species classification.
- Compare transformer-based performance with the classical machine learning models.
- Evaluate the strengths and limitations of deep learning for DNA barcode classification.

---

## 4. Address Class Imbalance

Although minimum sequence thresholds have been applied, the datasets still contain unequal numbers of sequences per species.

Investigate methods for reducing the impact of class imbalance during training without compromising biological diversity.

Potential approaches include:

- Class-weighted loss functions
- Weighted random sampling
- Balanced mini-batch generation
- Comparison between original and balanced training strategies

Evaluate their impact using metrics such as:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1 Score
- Weighted F1 Score

---

## Expected Outcome

By completing these tasks, the project should:

- Produce statistically validated comparisons between classical machine learning models.
- Extend the work using DNABERT on the merged datasets.
- Improve handling of class imbalance during training.
- Generate a more robust and publication-ready evaluation of DNA barcode-based diatom species classification.
