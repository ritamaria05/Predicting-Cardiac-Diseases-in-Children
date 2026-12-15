# Predicting Cardiac Diseases in Children

Beatriz Castro and Rita Moreira

Can the routine measurements from a first paediatric cardiology visit tell a healthy heart from a sick one? This project uses 17,873 records of children aged 0 to 19 referred to the cardiology clinic of the Real Hospital Português (Brazil). It cleans and describes the data, studies which variables are related to the diagnosis (`NORMAL` or `ANORMAL`), and trains models that predict it.

The written report (ds_report.pdf) explains the reasoning and results. This repository holds the code that produced every table and figure in it. Each section below points to the scripts behind one part of the report.

---

## Contents

1. [Quick start](#quick-start)
2. [Repository layout](#repository-layout)
3. [The data](#the-data)
4. [The pipeline, step by step](#the-pipeline-step-by-step)
   - [1. Preprocessing](#1-preprocessing)
   - [2. Data description](#2-data-description)
   - [3. Data checks](#3-data-checks)
   - [4. Bivariate analysis](#4-bivariate-analysis)
   - [5. Feature ranking](#5-feature-ranking)
   - [6. Multivariate analysis](#6-multivariate-analysis)
   - [7. Predictive models](#7-predictive-models)
5. [Main results](#main-results)
6. [Where each report section comes from](#where-each-report-section-comes-from)
7. [Variable names](#variable-names)

---

## Quick start

```bash
pip install -r requirements.txt

# put the hospital's Excel file here (if it is not in the folder):
mkdir -p data/raw
#   data/raw/UCMF(5).xls

python run_all.py              # runs everything, in order
python run_all.py --list       # shows every step without running it
python run_all.py modeling     # runs one stage only (needs the stages before it to have run once)
```

Stages, in order: `preprocessing`, `description`, `checks`, `analysis`, `modeling`.

Each script can also be run on its own, always **from the project root**:

```bash
python src/preprocessing/add_features.py
```

Every script writes its tables to `results/<topic>/` and its figures to `figures/<topic>/`. The topic is the name of the folder the script is in.

Tested with Python 3.13. Random seeds are fixed (`random_state=42`), so a new run gives the same split and almost the same metrics. Random forest scores can move in the fourth decimal place between machines.

---

## Repository layout

```
.
├── run_all.py               runs the whole pipeline in order
├── ds_report.pdf             the written report
├── requirements.txt
├── data/
│   ├── raw/                 the original Excel file (might not be in the repository/folder)
│   ├── reference/           WHO/CDC growth references and blood-pressure tables (inputs)
│   ├── biv_decisions.csv    our manual review of implausible growth values (input)
│   └── UCMF_*.csv           files written by the pipeline (not in the repository, will be created by the scripts)
├── src/
│   ├── preprocessing/       raw Excel -> analysis dataset
│   ├── data_description/    univariate description of the raw and cleaned data
│   ├── analysis/
│   │   ├── check/           quick checks of the intermediate files
│   │   ├── bivariate_numerical/
│   │   ├── bivariate_categorical/
│   │   ├── feature_ranking/
│   │   └── multivariate/
│   └── modeling/            predictive models
├── results/                 tables (CSV), same sub-folders as src/
└── figures/                 figures (PNG), same sub-folders as src/
```

| Topic | Scripts | Tables | Figures |
|---|---|---|---|
| Preprocessing | `src/preprocessing/` | `data/` (intermediate CSVs) | - |
| Data description | `src/data_description/` | `results/data_description/` | `figures/data_description/` |
| Data checks | `src/analysis/check/` | printed only | - |
| Bivariate, numerical | `src/analysis/bivariate_numerical/` | `results/bivariate_numerical/` | `figures/bivariate_numerical/` |
| Bivariate, categorical and mixed | `src/analysis/bivariate_categorical/` | `results/bivariate_categorical/` | `figures/bivariate_categorical/` |
| Feature ranking (MI, mRMR) | `src/analysis/feature_ranking/` | `results/feature_ranking/` | `figures/feature_ranking/` |
| Multivariate (PCA, logistic regression, clustering) | `src/analysis/multivariate/` | `results/multivariate/` | `figures/multivariate/pca/`, `figures/multivariate/clustering/` |
| Predictive models | `src/modeling/` | `results/modeling/` | `figures/modeling/` |

---

## The data

**Raw data.** `UCMF(5).xls` has 17,873 rows and 21 columns, one row per visit. It contains patient data, so it is **not** in the repository: `.gitignore` excludes every `.xls` and `.csv` file except the ones listed below. To reproduce the work, place the file at `data/raw/UCMF(5).xls`.

**Inputs that are in the repository**

| File | What it is |
|---|---|
| `data/reference/WHOref_d.sas7bdat` | WHO Child Growth Standards (0 to 2 years), from the WHO SAS program |
| `data/reference/CDCref_d.sas7bdat` | CDC 2000 Growth Charts (2 to 20 years), from the CDC SAS program |
| `data/reference/bp_tables_raw.txt` | Blood-pressure percentiles by age, sex and height (NHBPEP Fourth Report, 2004, tables 3 and 4) |
| `data/biv_decisions.csv` | Our decision (`keep` / `remove`) for each row with a biologically implausible growth value that no automatic rule resolved. It holds row numbers and notes only, no patient data. |

**Files written by the pipeline**, in the order they are created:

| File | Rows | Written by | Content |
|---|---:|---|---|
| `UCMF_cleaned.csv` | 16,957 | `clean_data.py` | Names, dates, numbers and labels fixed; empty rows and exact duplicates removed |
| `UCMF_labelled.csv` | 16,562 | `split_data.py` | Rows that have the target |
| `UCMF_unlabelled.csv` | 395 | `split_data.py` | Rows without the target (not used further) |
| `UCMF_annotated.csv` | 16,562 | `run_biv_pipeline.py` | Every labelled row with growth z-scores, BIV flags and the removal decision |
| `UCMF_clean.csv` | 16,288 | `run_biv_pipeline.py` | Rows kept after the BIV step |
| `UCMF_final.csv` | 16,088 | `finalize_rows.py` | Rows with no information and duplicate visits removed |
| `UCMF_final_removed.csv` | 200 | `finalize_rows.py` | The removed rows and the reason |
| `UCMF_bp.csv` | 16,088 | `run_bp.py` | Adds the computed blood-pressure category |
| `UCMF_features.csv` | 16,088 | `add_features.py` | Adds the new variables; keeps every column, so each calculation can be checked |
| **`UCMF_analysis.csv`** | **16,088** | `add_features.py` | **The dataset used by every analysis and model** (30 columns) |
| `UCMF_train.csv`, `UCMF_test.csv` | 12,870 / 3,218 | `prepare_split.py` | Stratified 80/20 split for the models |
| `UCMF_bn_train.csv`, `UCMF_bn_test.csv` | 12,870 / 3,218 | `bn_prepare.py` | The same split, discretised for the Bayesian network |

In the final dataset, 9,622 children are `NORMAL` and 6,466 are `ANORMAL` (40.2 %).

---

## The pipeline, step by step

### 1. Preprocessing

`src/preprocessing/` turns the raw Excel file into `data/UCMF_analysis.csv`. The steps must run in this order. Each one reads the file written by the one before.

1. **`initial_cleaning/clean_data.py`**: raw Excel -> `UCMF_cleaned.csv`.
   Renames the columns, reads dates in their mixed formats (Excel serial numbers and text) and recovers dates that were typed into the insurer column. Age is computed from the visit and birth dates when both are valid; otherwise the recorded age is kept. Decimal separators and units are fixed in weight, height, blood pressure and heart rate. Values outside plausible limits for the child's age are blanked. Category spellings are unified. Nearly empty rows and duplicate records are removed. All lookup tables and limits are in `initial_cleaning/mappings.py`.
2. **`split_data.py`**: keeps the rows that have the target (`UCMF_labelled.csv`).
3. **`biv_analysis/run_biv_pipeline.py`**: growth z-scores and implausible values.
   - `growth_scores.py` is a Python port of the WHO and CDC SAS programs. It computes height-for-age, weight-for-age, BMI-for-age and weight-for-length z-scores, plus the BIV (biologically implausible value) flags. WHO is used under 2 years and CDC from 2 to 20.
   - `biv_removal.py` decides what to do with each flagged row. Rows with a suspicious age, a baby that is too tall, or one value too low and another too high are removed automatically. Every other flagged row was reviewed by hand, and the decisions are in `data/biv_decisions.csv`. If that file is missing, the script writes `data/biv_to_review.csv` instead.
   - `test_growth_scores.py` checks the z-score code against known reference values.
4. **`finalize_rows.py`**: removes rows with none of the core measurements, and duplicate visits (same child, same day). When duplicates disagree on the target, every copy is removed. This happens after the BIV step because `biv_decisions.csv` refers to row positions in `UCMF_labelled.csv`.
5. **`ppa_bp_analysis/run_bp.py`**: computes the blood-pressure category (`NORMAL`, `PRE-HIPERTENSAO`, `HAS-1`, `HAS-2`) from the NHBPEP tables (`bp_tables.py`, `bp_categories.py`). It also compares the result with the category stored by the clinic (`ppa`).
6. **`add_features.py`**: adds `age_group`, `bmi_cat`, `whz_cat`, `sintomas`, `motivo2_grupo` and `convenio_grupo`, then saves the slim `UCMF_analysis.csv`. The definitions and cut-offs are in the script's docstring.

Imputation, one-hot encoding and standardisation are **not** applied to the dataset. They happen inside each model's pipeline and are fitted on the training set only (see `prepare_split.build_preprocessor`).

### 2. Data description

`src/data_description/` describes each variable, before and after cleaning.

| Script | What it does |
|---|---|
| `load_data.py` | Helper: opens the raw Excel or any cleaned CSV with the same column names |
| `numerical_data_description.py`, `categorical_data_description.py` | First look at the raw file (printed) |
| `numerical_summary.py`, `categorical_summary.py` | Summary tables for raw, cleaned and final data; target balance |
| `numerical_preliminary_analysis.py <file>` | Histograms and box plots of the numerical variables of the given file |
| `categorical_preliminary_analysis.py <file>` | Bar charts of the categorical (and, for the raw file, date) variables |
| `heart_rate_limits.py` | Heart rate by age with the plausibility limits used in cleaning |

The figure names end in the file they describe: `_raw`, `_UCMF_cleaned`, `_UCMF_final` or `_UCMF_analysis`.

### 3. Data checks

`src/analysis/check/` holds quick, print-only checks used while cleaning. `data_inventory.py` lists every file in `data/` and what changed from the previous one, `cleaned_overview.py` gives an overview of `UCMF_cleaned.csv`, and `numerical_checks.py` lists the values in `UCMF_final.csv` still outside the expected intervals.

### 4. Bivariate analysis

**`src/analysis/bivariate_numerical/`**
- `correlations.py`: Pearson and Spearman correlations for numerical pairs, raw and with the effect of age removed, with linear fit and LOWESS. One figure per pair.
- `correlations_heatmap.py`: Spearman correlation matrix.

**`src/analysis/bivariate_categorical/`**: run `categorical_vs_target.py` first, because the other scripts import its helpers.
- `categorical_vs_target.py`: chi-square test and bias-corrected Cramér's V of each categorical variable against the target (Holm correction).
- `categorical_vs_target_plots.py`: share of `ANORMAL` children in each category.
- `categorical_vs_categorical.py`: Cramér's V between pairs of categorical variables. Pairs where one variable is derived from the other are marked.
- `numerical_vs_target.py`: Mann-Whitney test, AUC and rank-biserial correlation, raw and age-adjusted.
- `numerical_vs_categorical.py`: Kruskal-Wallis test and eta², raw and age-adjusted.
- `missingness.py`: whether a missing value is itself related to the target or to age.
- `sanity_checks.py`: associations with the target within each age group, plus an audit of the saved tables.

### 5. Feature ranking

`src/analysis/feature_ranking/`
- `mutual_information.py`: mutual information (MI) of each variable with the target.
- `mutual_info_perm.py`: MI with a permutation test, to see which variables are above chance.
- `mi_check.py`: MI of heart rate once age is removed. Heart rate falls with age, so this checks whether it adds anything beyond age.
- `mRMR.py`: minimum-redundancy maximum-relevance ranking with symmetric uncertainty, with and without the exam findings.
- `plot_feature_ranking.py`: figures for the above. It reads the saved tables, so it must run last.
- `results/feature_ranking/superseded/` holds the first (unnormalised) mRMR version, kept for reference only.

### 6. Multivariate analysis

`src/analysis/multivariate/`
- `pca.py`: principal component analysis of the numerical variables, with and without blood pressure.
- `logistic_regression.py`: explanatory logistic regression (odds ratios and likelihood-ratio importance), with and without the exam findings.
- `clustering.py`: Gower distance and k-medoids on a sample of 4,000 children, with and without the exam findings (`--mode with-exam|without-exam|both`).

### 7. Predictive models

`src/modeling/`, in this order:

1. `prepare_split.py`: stratified 80/20 split (`random_state=42`). It also defines the variable lists and the leak-free preprocessing used by every model.
2. `train_test_rf.py`: tunes the decision tree and random forest with 5-fold cross-validation, evaluates them on the test set and saves them to `results/modeling/models/`. They are not in the repository: run the scripts to generate them. Each model is trained with and without the exam findings (`sopro`, `b2`, `pulsos`). 
3. `feature_importance.py`: impurity and permutation importance, and the random forest without the exam findings.
4. `error_analysis.py`: profile of the false negatives and false positives, and performance by age group.
5. `svm_logistic.py`: SVM and logistic regression as classifiers on the same split, variables and metrics (`--model svm|logistic|both`).
6. `robustness_checks.py`: bootstrap confidence intervals of the test ROC-AUC, decision thresholds for 90 % and 95 % sensitivity, and evaluation on test children whose birth date and sex never appear in the training set.
7. Bayesian network:
   - `bn_prepare.py`: discretises the variables on the same split.
   - `bn_structure.py`: learns the network structure (hill climbing + BIC), with and without clinical constraints on the edge directions.
   - `bn_evaluate.py`: learns the probability tables, evaluates the network, compares all models (`all_models_comparison.csv`, `all_models_roc_pr_curves.png`) and answers clinical "what-if" queries.
   - `bn_no_exam.py`: the same network without the exam findings.

`results/modeling/output_error_analysis.txt` and `output_feature_importance.txt` are saved console output of steps 3 and 4. `robustness_checks.txt` is written by step 6.

---

## Main results

Test set: 3,218 children, 40.2 % `ANORMAL`.

| Model | Test ROC-AUC | Sensitivity | Specificity | Test ROC-AUC without exam findings |
|---|---:|---:|---:|---:|
| Decision tree | 0.944 | 87.3 % | 97.0 % | 0.746 |
| Random forest | 0.952 | 87.4 % | 97.0 % | 0.768 |
| SVM (RBF) | 0.937 | 85.6 % | 96.9 % | 0.750 |
| Logistic regression | 0.945 | 87.2 % | 97.0 % | 0.748 |
| Bayesian network | 0.946 | 86.9 % | 97.2 % | 0.753 |

All models perform about the same. Most of the predictive power comes from the heart murmur (`sopro`): without the exam findings, every model drops to a ROC-AUC of about 0.75. The full tables are in `results/modeling/`.

---

## Where each report section comes from

| Report section | Code | Output |
|---|---|---|
| Raw data: description and preliminary analysis | `src/data_description/` (on `data/raw/UCMF(5).xls`) | `figures/data_description/*_raw.png`, `results/data_description/` |
| Preprocessed data: initial cleaning | `src/preprocessing/initial_cleaning/` | `data/UCMF_cleaned.csv`, `figures/data_description/heart_rate_limits.png` |
| Split data, BIV analysis, row cleaning | `split_data.py`, `biv_analysis/`, `finalize_rows.py` | `data/UCMF_clean.csv`, `data/UCMF_final.csv` |
| Blood-pressure classification, new features | `ppa_bp_analysis/`, `add_features.py` | `data/UCMF_analysis.csv` |
| Basic description | `src/data_description/` (on `data/UCMF_analysis.csv`) | `figures/data_description/*_UCMF_analysis.png`, `target_distribution.png` |
| Bivariate analysis | `src/analysis/bivariate_numerical/`, `src/analysis/bivariate_categorical/` | `results/` and `figures/` sub-folders of the same names |
| Multivariate analysis | `src/analysis/feature_ranking/`, `src/analysis/multivariate/` | `results/` and `figures/` sub-folders of the same names |
| Predictive models and comparison | `src/modeling/` | `results/modeling/`, `figures/modeling/` |
| Appendix: plausibility limits, consistency rules | `initial_cleaning/mappings.py`, `src/analysis/check/numerical_checks.py` | - |
| Appendix: growth references and BIV | `biv_analysis/growth_scores.py`, `biv_analysis/biv_removal.py` | `data/UCMF_annotated.csv` |

---

## Variable names

The column names are in Portuguese, as in the original file.

| Column | Meaning |
|---|---|
| `normal_x_anormal` | **Target**: `NORMAL` or `ANORMAL` (cardiac pathology) |
| `idade`, `sexo` | Age (years), sex |
| `peso`, `altura`, `imc` | Weight (kg), height (cm), body mass index |
| `pa_sistolica`, `pa_diastolica` | Systolic and diastolic blood pressure (mmHg) |
| `fc` | Heart rate (bpm) |
| `ppa` | Blood-pressure category recorded by the clinic |
| `pulsos` | Peripheral pulses on examination |
| `b2` | Second heart sound on auscultation |
| `sopro` | Heart murmur |
| `hda_1`, `hda_2` | History of present illness (symptoms) |
| `motivo_1`, `motivo_2` | Reason for referral |
| `convenio` | Health insurer |
| `atendimento`, `data_nascimento` | Visit date, birth date |
| `haz`, `waz`, `bmiz`, `whz` | Height-for-age, weight-for-age, BMI-for-age and weight-for-length z-scores |
| `growth_ref` | Growth reference used (`WHO` under 2 years, `CDC` from 2 to 20) |
| `bp_cat` | Blood-pressure category computed by us from the NHBPEP tables |
| `age_group`, `bmi_cat`, `whz_cat`, `sintomas`, `motivo2_grupo`, `convenio_grupo` | New variables (see `add_features.py`) |

`pulsos`, `b2` and `sopro` are the **exam findings**. Several analyses are run with and without them, to see what the other variables can predict on their own.

---

## License

Apache 2.0, see `LICENSE`.
