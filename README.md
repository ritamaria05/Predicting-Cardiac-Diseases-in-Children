# Predicting-Cardiac-Diseases-in-Children

Run every script from the project root (`python src/...`). Each analysis writes its
tables to `results/<topic>/` and its figures to `figures/<topic>/`, using the same
topic name as the folder the script lives in.

## Folder map

| Topic | Scripts | Tables | Figures |
|---|---|---|---|
| Data description | `src/data_description/` | `results/data_description/` | `figures/data_description/` |
| Preprocessing | `src/preprocessing/` | `data/` (intermediate CSVs) | – |
| Bivariate, numerical | `src/analysis/bivariate_numerical/` | – | `figures/bivariate_numerical/` |
| Bivariate, categorical and mixed | `src/analysis/bivariate_categorical/` | `results/bivariate_categorical/` | `figures/bivariate_categorical/` |
| Feature ranking (MI, mRMR) | `src/analysis/feature_ranking/` | `results/feature_ranking/` | `figures/feature_ranking/` |
| Multivariate (PCA, logistic regression, clustering) | `src/analysis/multivariate/` | `results/multivariate/` | `figures/multivariate/pca/`, `figures/multivariate/clustering/` |
| Predictive models (decision tree, random forest) | `src/modeling/` | `results/modeling/` (+ `models/`) | `figures/modeling/` |
| Data checks | `src/analysis/check/` | – | – |

## Scripts by topic

### `src/analysis/bivariate_numerical/`
- `correlations.py`: Pearson and Spearman for numerical pairs, raw and with age removed (partial correlations), with linear fit and LOWESS.

### `src/analysis/bivariate_categorical/`
Run `categorical_vs_target.py` first; the others import its helpers.
- `categorical_vs_target.py`: chi-square and bias-corrected Cramér's V of each categorical variable against the target.
- `categorical_vs_target_plots.py`: abnormal rate per category.
- `categorical_vs_categorical.py`: Cramér's V between categorical pairs (heatmap; derived pairs marked).
- `numerical_vs_target.py`: Mann-Whitney, AUC and rank-biserial, raw and age-adjusted.
- `numerical_vs_categorical.py`: Kruskal-Wallis and eta², raw and age-adjusted.
- `missingness.py`: whether missing values are related to the target and to age.
- `sanity_checks.py`: target associations within age groups, plus an audit of the saved results.

### `src/analysis/feature_ranking/`
- `mutual_information.py`: simple MI of each variable with the target.
- `mutual_info_perm.py`: MI with a permutation test (which variables are above chance).
- `mi_check.py`: MI of heart rate with age removed.
- `mRMR.py`: mRMR with symmetric uncertainty, with and without exam findings.
- `plot_feature_ranking.py`: figures for the above (reads the saved tables).
- `results/feature_ranking/superseded/`: first mRMR version (unnormalized), kept for reference only.

### `src/analysis/multivariate/`
- `pca.py`: PCA with and without blood pressure.
- `logistic_regression.py`: explanatory logistic regression (odds ratios and likelihood-ratio importance), with and without exam findings.
- `clustering.py`: Gower distance + k-medoids, with and without exam findings (`--mode with-exam|without-exam|both`).

### `src/modeling/`
Run in this order:
1. `prepare_split.py`: stratified 80/20 split (`data/UCMF_train.csv`, `data/UCMF_test.csv`).
2. `train_test_rf.py`: tunes and evaluates the decision tree and random forest; saves the models.
3. `feature_importance.py`: impurity and permutation importance, plus a model without the exam findings (sopro, b2, pulsos).
4. `error_analysis.py`: errors and performance by age group.
5. `svm_logistic.py`: SVM and logistic regression as classifiers, on the same split, variables and metrics (`--model svm|logistic|both`).
