# Breast Cancer Classification with Support Vector Machines

Compares Linear and RBF kernel SVMs for classifying breast tumours as benign or malignant, using the Breast Cancer Wisconsin (Diagnostic) dataset. Completed as an individual assignment for an MSc machine learning module.

## Dataset

- 569 observations, 30 numerical features measured from cell nuclei
- 357 benign (62.74%), 212 malignant (37.26%), no missing values
- Loaded through scikit-learn's `load_breast_cancer`, so there is nothing to download
- Labels are remapped to **benign = 0, malignant = 1**, with malignant as the positive class

## Method

1. Stratified 80/20 split: 455 training and 114 test observations (`random_state=42`)
2. A pipeline of median imputation, standardization and SVM, fitted inside each fold to avoid data leakage
3. Grid search with stratified 5-fold cross-validation on the training set, selecting by mean ROC-AUC
4. Evaluation of both tuned models on the held-out test set

## Results

Cross-validation on the training set:

| Model | Best parameters | Mean CV ROC-AUC | Mean CV recall |
|---|---|---|---|
| Linear SVM | `C=0.1` | 0.9944 | 0.9353 |
| **RBF SVM (selected)** | `C=100`, `gamma=0.001` | **0.9960** | **0.9529** |

Held-out test set:

| Metric | Linear SVM | RBF SVM |
|---|---|---|
| Accuracy | 0.9825 | 0.9737 |
| Precision | 1.0000 | 1.0000 |
| Recall | 0.9524 | 0.9286 |
| F1-score | 0.9756 | 0.9630 |
| ROC-AUC | 0.9964 | 0.9957 |
| Missed malignant cases | 2 of 42 | 3 of 42 |

The RBF model was selected by cross-validation before the test set was used. The Linear model scored slightly higher on the test set, but the gap is one observation, so it does not show that either kernel is better in general.

## Running the notebook

```bash
git clone https://github.com/AkithWijesundara/BreastCancer_SVM.git
cd BreastCancer_SVM
pip install notebook numpy pandas matplotlib scikit-learn
jupyter notebook SVM_Classification.ipynb
```

Run all cells in order. Figures are saved to `svm_assignment_outputs/`.

The saved results were produced with Python 3.13, scikit-learn 1.6.1, pandas 2.2.3, NumPy 2.1.3 and Matplotlib 3.10.0.

## Limitations

The results come from a single split of a small benchmark dataset. This is a coursework demonstration and is not suitable for clinical use.

## Reference

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
