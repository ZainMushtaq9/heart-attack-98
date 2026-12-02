# Heart Attack Prediction
## Complete Report
**Notebook:** `heart-attack-98.ipynb` (52 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used where the pipeline sets one:** 42
**What changed in this build:** training and results are identical to the checked baseline — same models, same split, same seed where the baseline sets one. Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed. The notebook is code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line.
**Changes made for this environment:**
- The data file is read from the local data/ folder.
- The Result column is cast to int after recoding, so the correlation step sees it as numeric.
- The confusion-matrix variable was renamed so it no longer shadows the metric function.
- Each per-model confusion matrix is saved to its own PNG file.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Medicaldataset.csv (1319 rows, 9 columns) |
| Models | Random Forest, Decision Tree, AdaBoost, Logistic Regression, Gradient Boosting, Naive Bayes |
| Train / test split | 80/20 split, seed 42 |
| Target | `Result` — Result: 0 = negative (509, 38.6%), 1 = positive (810, 61.4%) |

What the code does: The Result label is recoded to 0/1; an 80/20 split (seed 42) is used; six classifiers are trained with default settings and compared on accuracy, precision, recall and F1.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Rows | **1319** |
| Columns | **9** |
| Target | `Result` — Result: 0 = negative (509, 38.6%), 1 = positive (810, 61.4%) |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in total** |
| Local copy in this repo | `data/Medicaldataset.csv` |

Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| Age | 56.1918 | 13.6473 | 14.0 | 58.0 | 103.0 |
| Gender | 0.6596 | 0.474 | 0.0 | 1.0 | 1.0 |
| Heart rate | 78.3366 | 51.6303 | 20.0 | 74.0 | 1111.0 |
| Systolic blood pressure | 127.1706 | 26.1227 | 42.0 | 124.0 | 223.0 |
| Diastolic blood pressure | 72.2691 | 14.0339 | 38.0 | 72.0 | 154.0 |
| Blood sugar | 146.6343 | 74.923 | 35.0 | 116.0 | 541.0 |
| CK-MB | 15.2743 | 46.3271 | 0.321 | 2.85 | 300.0 |
| Troponin | 0.3609 | 1.1546 | 0.001 | 0.014 | 10.3 |

---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data (`eda_df`), so they cannot change the training data or the results.
| # | EDA cell | Key finding |
|---|---|---|
| 1 | Dataset shape, columns and data types | 1319 rows x 9 columns; all column types listed in outputs/tables/dtypes.csv |
| 2 | First 10 rows | First 10 records of the file. |
| 3 | Last 10 rows | Last 10 records of the file. |
| 4 | Descriptive statistics | Descriptive statistics for the numeric columns. e.g. Age: mean 56.1918, min 14.0, max 103.0 |
| 5 | Target balance | Target balance: 1: 810 (61.41%); 0: 509 (38.59%) |
| 6 | Missing values | Literal missing values: 0 in total across all columns. |
| 7 | Duplicates and unique values | Duplicated rows: 0. |
| 8 | Histograms of all features | Histograms of the 7 numeric features. |
| 9 | Boxplots and outliers (IQR rule) | Boxplots and IQR outlier counts. most outliers in Troponin (257, 19.48%) |
| 10 | Correlation matrix (numbers) | Correlation matrix of the numeric features. strongest pair Systolic blood pressure / Diastolic blood pressure (r = 0.59) |
| 11 | Correlation heatmap | Correlation heatmap of the same matrix. |
| 12 | Feature distribution by target (1) | Distribution of Age by Result. |
| 13 | Feature distribution by target (2) | Distribution of Heart rate by Result. |
| 14 | Feature distribution by target (3) | Distribution of Systolic blood pressure by Result. |
| 15 | Scatter plot by target (1) | Scatter: Age vs Heart rate, coloured by Result. |
| 16 | Scatter plot by target (2) | Scatter: Systolic blood pressure vs Diastolic blood pressure, coloured by Result. |
| 17 | Boxplot by target (1) | Boxplot: Age by Result. |
| 18 | Boxplot by target (2) | Boxplot: Heart rate by Result. |
| 19 | Group means by target | Group means by Result. largest group-mean gap: CK-MB (20.7115) |
| 20 | Pair relationships | Pair plot of Age, Heart rate, Systolic blood pressure, Diastolic blood pressure, coloured by Result. |
| 21 | Crosstab by target (1) | Crosstab of Gender vs Result (row percentages) with a stacked bar chart. |
| 22 | Crosstab by target (2) | Crosstab of Age vs Result (row percentages) with a stacked bar chart. |
| 23 | Grouped boxplots by target | Boxplots of Age, Heart rate, Systolic blood pressure, Diastolic blood pressure, Blood sugar, CK-MB by Result. |
| 24 | Crosstab by target (3) | Crosstab of Troponin vs Result (row percentages) with a stacked bar chart. |
| 25 | Feature-target association, ranked | Ranked correlation of each feature with Result. Strongest: Age +0.238, Troponin +0.229, CK-MB +0.218 |
| 26 | Banded rates (1) | Target rate by Age band. highest rate in band >60 (0.7121, n=514) |
| 27 | Banded rates (2) | Target rate by Heart rate band. highest rate in band >100 (0.6463, n=82) |
| 28 | Banded rates (3) | Target rate by Troponin band. highest rate in band 0.5-1 (1.0, n=67) |
| 29 | Banded rates (4) | Target rate by CK-MB band. highest rate in band >10 (1.0, n=226) |
| 30 | Rates by group | Target rate by Gender. highest rate: 1 (0.6471, n=870) |
---
## 4. Models
| Step | Settings |
|---|---|
| Model(s) | Random Forest, Decision Tree, AdaBoost, Logistic Regression, Gradient Boosting, Naive Bayes |
| Train / test split | 80/20 split, seed 42 |
| Preprocessing | See Section 1 pipeline |
---
## 5. Results
All numbers below are what this project measured by running the code (test set n=264). The notebook title carries a 98% figure. This run measured **0.9811 (259/264)** for the best model.
The majority-class test accuracy is 0.6174, so the model beats guessing the majority class.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | Test n |
|---|---|---|---|---|---|---|
| Random Forest Classifier | **0.9811** | 0.9809 | 0.9790 | 0.9799 | 0.9901 | 264 |
| Decision Tree Classifier | **0.9773** | 0.9759 | 0.9759 | 0.9759 | 0.9759 | 264 |
| Gradiant Boosting Classifier | **0.9773** | 0.9778 | 0.9741 | 0.9759 | 0.9886 | 264 |
| Ada Boost Classifier | **0.9735** | 0.9711 | 0.9729 | 0.9720 | 0.9923 | 264 |
| Logistic Regression | **0.7992** | 0.7881 | 0.7847 | 0.7863 | 0.8941 | 264 |
| Naive Bayes Classifier | **0.7879** | 0.8180 | 0.8263 | 0.7877 | 0.9340 | 264 |

Full table: `outputs/tables/model_comparison.csv`.

Per-class results for Random Forest Classifier (test set, n=264):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 | 0.9800 | 0.9703 | 0.9751 | 101.0 |
| 1 | 0.9817 | 0.9877 | 0.9847 | 163.0 |

Full table: `outputs/tables/classification_report.csv`.
---
## 6. Model validation
### 6.1 5-fold cross-validation (training set)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Full table: `outputs/tables/cv_table.csv`.
| Model | CV mean | CV std | Fold scores |
|---|---|---|---|
| Random Forest Classifier | 0.9886 | 0.0097 | 0.9858, 0.9716, 0.9905, 0.9953, 1.0000 |
| Decision Tree Classifier | 0.9943 | 0.0055 | 0.9905, 0.9953, 0.9858, 1.0000, 1.0000 |
| Ada Boost Classifier | 0.9867 | 0.0101 | 0.9858, 0.9810, 0.9716, 0.9953, 1.0000 |
| Logistic Regression | 0.8095 | 0.0434 | 0.7962, 0.7393, 0.8009, 0.8578, 0.8531 |
| Gradiant Boosting Classifier | 0.9858 | 0.0116 | 0.9858, 0.9668, 0.9810, 0.9953, 1.0000 |
| Naive Bayes Classifier | 0.8029 | 0.0591 | 0.7678, 0.7299, 0.9052, 0.8199, 0.7915 |

### 6.2 Confusion matrix (test set, n=264; rows = true, columns = predicted)
| | Predicted 0 | Predicted 1 |
|---|---|---|
| **True 0** | **98** | 3 |
| **True 1** | 2 | **161** |
Chart: `outputs/figures/confusion_matrix.png`.

### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| Random Forest Classifier | **0.9901** |
Chart: `outputs/figures/roc_curve.png`.

### 6.4 Feature importance
Full table: `outputs/tables/feature_importance.csv`. Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | Troponin | 0.5788 |
| 2 | CK-MB | 0.2719 |
| 3 | Age | 0.0516 |
| 4 | Blood sugar | 0.0254 |
| 5 | Systolic blood pressure | 0.0245 |
| 6 | Diastolic blood pressure | 0.0214 |
| 7 | Heart rate | 0.0155 |
| 8 | Gender | 0.0109 |

### 6.5 Learning curve
Full table: `outputs/tables/learning_curve.csv`.
| Training examples | Training F1 | Validation F1 |
|---|---|---|
| 70 | 1.0000 | 0.9390 |
| 228 | 1.0000 | 0.9811 |
| 386 | 1.0000 | 0.9811 |
| 544 | 1.0000 | 0.9851 |
| 703 | 1.0000 | 0.9880 |

---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (36 files)
| File | Content |
|---|---|
| `confusion_matrix.png` | Confusion matrix (test set) |
| `confusion_matrix_ada_boost_classifier.png` | Confusion matrix for one model (test set) |
| `confusion_matrix_decision_tree_classifier.png` | Confusion matrix for one model (test set) |
| `confusion_matrix_gradiant_boosting_classifier.png` | Confusion matrix for one model (test set) |
| `confusion_matrix_logistic_regression.png` | Confusion matrix for one model (test set) |
| `confusion_matrix_naive_bayes_classifier.png` | Confusion matrix for one model (test set) |
| `confusion_matrix_random_forest_classifier.png` | Confusion matrix for one model (test set) |
| `correlation_heatmap.png` | Correlation heatmap |
| `eda05_target_balance.png` | Target balance chart |
| `eda06_missing.png` | Missing values per column |
| `eda08_histograms.png` | Histograms of numeric features |
| `eda09_boxplots.png` | Boxplots and outliers |
| `eda11_correlation_heatmap.png` | Correlation heatmap |
| `eda12_age_by_target.png` | Feature distribution by target |
| `eda13_heart_rate_by_target.png` | Feature distribution by target |
| `eda14_systolic_blood_pressure_by_target.png` | Feature distribution by target / scatter |
| `eda15_age_vs_heart_rate.png` | Scatter plot by target / top words |
| `eda16_systolic_blood_pressure_vs_diastolic_blood_pressure.png` | Scatter plot by target |
| `eda17_age_box_by_target.png` | Boxplot by target |
| `eda18_heart_rate_box_by_target.png` | Boxplot by target |
| `eda20_pairplot.png` | Pair plot / density plot |
| `eda21_gender_by_target.png` | Crosstab chart by target |
| `eda22_age_band_by_target.png` | Crosstab chart by target |
| `eda23_group_boxplots.png` | Grouped boxplots by target |
| `eda24_troponin_band_by_target.png` | Crosstab / band chart by target |
| `eda25_feature_target_corr.png` | Ranked feature-target association |
| `eda26_age_bands.png` | Target rate by band |
| `eda27_heart_rate_bands.png` | Target rate by band |
| `eda28_troponin_bands.png` | Target rate by band |
| `eda29_ck_mb_bands.png` | Target rate by band |
| `eda30_rates_by_target.png` | Target rate by group |
| `eda_target_countplot.png` | Target count plot |
| `feature_importance.png` | Feature importance (top 20) |
| `learning_curve_rf.png` | Learning curve |
| `model_metrics_bar.png` | Model metrics comparison bar chart |
| `roc_curve.png` | ROC curve |
### Tables — `outputs/tables/` (30 files)
| File | Content |
|---|---|
| `classification_report.csv` | Precision, recall, F1 per class |
| `classification_report_ada_boost_classifier.csv` | Precision, recall, F1 per class for one model |
| `classification_report_decision_tree_classifier.csv` | Precision, recall, F1 per class for one model |
| `classification_report_gradiant_boosting_classifier.csv` | Precision, recall, F1 per class for one model |
| `classification_report_logistic_regression.csv` | Precision, recall, F1 per class for one model |
| `classification_report_naive_bayes_classifier.csv` | Precision, recall, F1 per class for one model |
| `classification_report_random_forest_classifier.csv` | Precision, recall, F1 per class for one model |
| `correlation_matrix.csv` | Feature correlation / association matrix |
| `cv_table.csv` | Cross-validation accuracy per fold |
| `dataset_summary.csv` | Descriptive statistics |
| `dtypes.csv` | Column names, types, non-null counts, unique counts |
| `duplicates_unique.csv` | Unique values per column |
| `eda21_gender_by_target.csv` | Crosstab by target (row percentages) |
| `eda22_age_band_by_target.csv` | Crosstab by target (row percentages) |
| `eda24_troponin_band_by_target.csv` | Crosstab / band table by target |
| `eda25_feature_target_corr.csv` | Ranked feature-target association |
| `eda26_age_bands.csv` | Counts and target rate by band |
| `eda27_heart_rate_bands.csv` | Counts and target rate by band |
| `eda28_troponin_bands.csv` | Counts and target rate by band |
| `eda29_ck_mb_bands.csv` | Counts and target rate by band |
| `eda30_rates_by_target.csv` | Target rate by group |
| `feature_importance.csv` | Feature importance (or top TF-IDF terms) |
| `group_means_by_target.csv` | Group means (or rates) by target |
| `head.csv` | First 10 rows |
| `learning_curve.csv` | Training / validation F1 by training-set size |
| `missing_zero_counts.csv` | Missing values and zero counts per column |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC per model |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `tail.csv` | Last 10 rows |
| `target_distribution.csv` | Target counts and percentages |
### Other files in this folder
| File | Content |
|---|---|
| `heart-attack-98.ipynb` | **The notebook** — 52 code cells, 0 markdown cells, executed, no errors |
| `data/Medicaldataset.csv` | The dataset (1319 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
| `outputs/models/run_summary.txt` | One-page run summary |
---
## 8. Limitations
1. The six models carry no seed in this notebook, so a re-run can shift their scores slightly.
2. No scaling or preprocessing: tree models do not need it, but Logistic Regression and Naive Bayes run on raw units.
3. Heart rate has an extreme value (1111) and CK-MB reaches 300; outliers are kept as-is, matching the baseline pipeline.
4. Single dataset, 1319 rows, no external test set; results do not generalise to other hospitals without validation.
5. Not a medical device. This is a learning notebook and must not be used to diagnose or to make treatment decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 32-heart-attack-98
# 2. Use the project Python environment
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
heart-attack-98.ipynb \
--output heart-attack-98.ipynb \
--ExecutePreprocessor.timeout=1800
```
The notebook reads `data/Medicaldataset.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`.
