# Heart Attack Prediction — Model Comparison on Clinical Measurements

## 1. Title

**Heart Attack Prediction from Routine Clinical Measurements: a Seven-Model Comparison**

Notebook: `32-heart-attack-98-github.ipynb`
Best model: Random Forest — test accuracy **0.9848**, 5-fold cross-validation **0.9877**, ROC-AUC **0.9954**.

## 2. Abstract

This notebook predicts whether a patient had a heart attack (`Result`: positive / negative) from eight routine clinical measurements: age, gender, heart rate, systolic and diastolic blood pressure, blood sugar, CK-MB and troponin. The data file holds 1,319 patients with no missing values and no duplicate rows. After exploratory analysis and a stratified 80/20 train/test split, seven classifiers were trained on the same split and compared with the same five metrics: accuracy, macro-averaged precision, macro-averaged recall, macro-averaged F1 and ROC-AUC. Four models tied at a test accuracy of 0.9848 — Random Forest, AdaBoost, Gradient Boosting and XGBoost. Random Forest is reported as the best model because it has the highest ROC-AUC (0.9954) and the only cross-validated score measured (5-fold CV mean 0.9877). On the 264-patient test set the best model classified 260 correctly (4 errors: 2 false positives, 2 false negatives). A final demo on three held-out test patients predicted all three correctly (3/3). Troponin dominates the model: it carries 0.5832 of the Random Forest feature importance, and 99.09% of patients with troponin above 0.4 were positive.

## 3. Gap

Heart-attack risk is usually judged from one marker at a time — most often troponin alone — and a single model tried in isolation hides how much the choice of model matters. A single accuracy number also hides whether the model is better than the trivial option of predicting the majority class for everyone (here that already scores 0.6141), and whether a high score survives a different split of the data. This notebook closes that gap in a narrow, checkable way: it puts seven different classifiers on exactly the same stratified split, scores them with the same five metrics, checks the winner with 5-fold cross-validation, compares it against a majority-class baseline, and tests simple clinical thresholds (troponin, CK-MB, blood sugar) directly against the outcome. No claim is made against any published paper or existing system — the gap addressed is the missing head-to-head comparison on this dataset, with the same split and the same metrics for every model.

## 4. Innovation

The contribution of this notebook is the comparison design, not a new algorithm:

- **Seven models, one fixed split.** Logistic Regression, Decision Tree, Random Forest (300 trees), Gradient Boosting, AdaBoost, GaussianNB and XGBoost are all trained on the same stratified 80/20 split (`random_state=42`), so the numbers are directly comparable.
- **Macro-averaged metrics.** Precision, recall and F1 are macro-averaged, so the minority class (negative, 38.59%) counts as much as the majority class (positive, 61.41%). A model cannot look good by only predicting the majority class.
- **Tie broken by evidence, not by order.** Four models tie at 0.9848 test accuracy. The winner is picked with the extra evidence available: the highest ROC-AUC (0.9954) and a 5-fold cross-validated mean of 0.9877.
- **Threshold checks alongside the models.** Troponin above 0.4, CK-MB above 5 and blood sugar above 200 are tested as plain rules against the outcome, showing what a single-marker rule can and cannot do next to the full model.
- **A visible final demo.** The notebook ends by predicting three held-out test patients one by one and printing predicted vs. true for each, so the result can be checked by eye.

## 5. Methodology

1. **Load.** The notebook loads the file `Medicaldataset.csv` (1,319 rows, 9 columns) and prints its shape, columns and dtypes.
2. **Explore.** Missing values per column, exact duplicate rows, full descriptive statistics, target distribution, per-feature histograms, boxplots by target, correlation of every feature with the target, group means by target, positive rate by age band and by gender, and two scatterplots (Age vs. Heart rate; Troponin vs. CK-MB).
3. **Clean.** Exact duplicates are dropped (none were found, so the row count stays 1,319). The text target `Result` is encoded to `target`: 1 = positive, 0 = negative. No missing values needed filling and no outlier removal is applied.
4. **Split.** Stratified 80/20 split with `random_state=42`: 1,055 training rows, 264 test rows. Train positive rate 0.6142, test positive rate 0.6136.
5. **Train and score.** Seven models are fitted on the training set and scored on the test set with accuracy, macro precision, macro recall, macro F1 and ROC-AUC. Logistic Regression, Decision Tree and XGBoost use a `StandardScaler` pipeline; Random Forest uses 300 trees; Gradient Boosting, AdaBoost and GaussianNB use their default settings.
6. **Pick the best model.** Models are ranked by test accuracy; the tie at the top is resolved by ROC-AUC and cross-validation (see Section 8).
7. **Validate.** 5-fold stratified cross-validation on the training set for the best model; confusion matrix and per-class report; ROC curves for all seven models; Random Forest feature importances; train-vs-test accuracy gap with a fit verdict; majority-class dummy baseline; clinical threshold checks; a 3-sample prediction demo.

## 6. Dataset

- **File:** `Medicaldataset.csv` — 1,319 rows, 9 columns. The notebook looks for this file by name in a small list of candidate locations and loads the first copy found; the recorded run loaded a local copy of the file. No download address is recorded in the notebook code, and no local copy of the data file is stored in this folder.
- **Columns:** `Age`, `Gender`, `Heart rate`, `Systolic blood pressure`, `Diastolic blood pressure`, `Blood sugar`, `CK-MB`, `Troponin`, `Result`.
- **Target:** `Result` — `positive` 810 patients (61.41%), `negative` 509 patients (38.59%). Encoded to `target` 1 = positive, 0 = negative. The majority-class baseline accuracy is 0.6141.
- **Quality:** 0 missing cells in every column; 0 exact duplicate rows; after cleaning, still 0 missing values and 0 duplicate rows. The dataset is complete as loaded — nothing was imputed or dropped.
- **Descriptive statistics (from the notebook output):**

| Feature | Mean | Std | Min | 25% | 50% | 75% | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Age | 56.19 | 13.65 | 14 | 47 | 58 | 65 | 103 |
| Gender | 0.66 | 0.47 | 0 | 0 | 1 | 1 | 1 |
| Heart rate | 78.34 | 51.63 | 20 | 64 | 74 | 85 | 1111 |
| Systolic blood pressure | 127.17 | 26.12 | 42 | 110 | 124 | 143 | 223 |
| Diastolic blood pressure | 72.27 | 14.03 | 38 | 62 | 72 | 81 | 154 |
| Blood sugar | 146.63 | 74.92 | 35 | 98 | 116 | 169.5 | 541 |
| CK-MB | 15.27 | 46.33 | 0.321 | 1.655 | 2.85 | 5.805 | 300 |
| Troponin | 0.36 | 1.15 | 0.001 | 0.006 | 0.014 | 0.0855 | 10.3 |

- **Data-quality note (honest):** the data contains extreme values that the notebook does not remove — heart rate reaches 1,111 and CK-MB reaches 300.00, far above their medians (74 and 2.85). These rows stay in both training and test sets, so the reported scores include their effect.
- **Group means by target (positive patients vs. negative patients):** age 58.77 vs. 52.09; heart rate 78.62 vs. 77.89; systolic blood pressure 126.74 vs. 127.86; diastolic blood pressure 72.16 vs. 72.44; blood sugar 144.67 vs. 149.76; CK-MB 23.27 vs. 2.56; troponin 0.57 vs. 0.03. The positive group is older and has far higher CK-MB and troponin.
- **Positive rate by age band:** under 40: 0.403; 40–55: 0.562; 55–70: 0.684; over 70: 0.742. Positive rate rises steadily with age.
- **Positive rate by gender:** gender 0: 0.550; gender 1: 0.647.
- **Correlation with the target:** Age 0.238, Troponin 0.229, CK-MB 0.218, Gender 0.094, Blood sugar -0.033, Systolic blood pressure -0.021, Diastolic blood pressure -0.010, Heart rate 0.007.

## 7. Results

All numbers below come from the stored notebook outputs and `results_summary.csv`, rounded to 4 decimal places. Precision, recall and F1 are macro-averaged.

### 7.1 Model comparison

| Model | Test accuracy | Precision | Recall | F1 | ROC-AUC | 5-fold CV |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.9848** | **0.9840** | **0.9840** | **0.9840** | **0.9954** | **0.9877** |
| AdaBoost | 0.9848 | 0.9840 | 0.9840 | 0.9840 | 0.9850 | — |
| Gradient Boosting | 0.9848 | 0.9840 | 0.9840 | 0.9840 | 0.9853 | — |
| XGBoost | 0.9848 | 0.9840 | 0.9840 | 0.9840 | 0.9832 | — |
| Decision Tree | 0.9811 | 0.9809 | 0.9791 | 0.9800 | 0.9791 | — |
| Logistic Regression | 0.7992 | 0.7895 | 0.7838 | 0.7863 | 0.8885 | — |
| GaussianNB | 0.6970 | 0.7746 | 0.7513 | 0.6956 | 0.8483 | — |

Four models tie at 0.9848 test accuracy. Cross-validation was measured only for the best model (Random Forest), so the "—" entries mean "not measured", not zero. Random Forest wins the tie on ROC-AUC (0.9954, the highest of all seven) and on its cross-validated mean (0.9877). Logistic Regression (0.7992) and GaussianNB (0.6970) are far behind the tree-based models on this data.

### 7.2 Best model — per-class results (Random Forest, test set n = 264)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 (negative) | 0.9804 | 0.9804 | 0.9804 | 102 |
| 1 (positive) | 0.9877 | 0.9877 | 0.9877 | 162 |
| Macro avg | 0.9840 | 0.9840 | 0.9840 | 264 |
| Weighted avg | 0.9848 | 0.9848 | 0.9848 | 264 |

Test set: 264 patients, 260 correct, 4 wrong.

### 7.3 Confusion matrix (Random Forest, rows = true, columns = predicted)

|  | Predicted 0 | Predicted 1 |
|---|---:|---:|
| **True 0** | 100 | 2 |
| **True 1** | 2 | 160 |

2 false positives and 2 false negatives — the errors are balanced across the two classes.

![Confusion matrix](figures/fig_confusion_matrix.png)

### 7.4 ROC curves

![ROC curves](figures/fig_roc_curves.png)

All four tied models sit close together at the top; Random Forest has the highest area (0.9954), followed by Gradient Boosting (0.9853), AdaBoost (0.9850) and XGBoost (0.9832). Logistic Regression (0.8885) and GaussianNB (0.8483) are clearly lower.

### 7.5 Feature importances (Random Forest)

| Feature | Importance |
|---|---:|
| Troponin | 0.5832 |
| CK-MB | 0.2618 |
| Age | 0.0549 |
| Blood sugar | 0.0253 |
| Systolic blood pressure | 0.0251 |
| Diastolic blood pressure | 0.0215 |
| Heart rate | 0.0206 |
| Gender | 0.0076 |

Troponin alone carries more than half the importance (0.5832); together with CK-MB (0.2618) the two cardiac markers account for 0.8450 of the total. Age is a distant third at 0.0549.

![Feature importances](figures/fig_feature_importances.png)

### 7.6 Exploratory graphs

![Feature distributions](figures/fig_histograms.png)

![Boxplots by target](figures/fig_boxplots.png)

![Feature correlation with target](figures/fig_correlation.png)

![Scatterplots](figures/fig_scatter.png)

### 7.7 Clinical threshold checks

Simple one-marker rules, tested directly against the outcome:

| Rule | Rows | Positive share |
|---|---:|---:|
| Troponin above 0.4 | 219 | 0.9909 |
| Troponin 0.4 or below | 1,100 | 0.5391 |
| CK-MB above 5 | 379 | 0.9235 |
| Blood sugar above 200 | 240 | 0.5792 |

Troponin above 0.4 is a strong single rule (99.09% of those patients were positive), but troponin at or below 0.4 still leaves 53.91% positive — a single threshold cannot separate the groups, which is why the full model is needed. CK-MB above 5 is also strong (92.35% positive); blood sugar above 200 is weak (57.92% positive).

## 8. Validation

### 8.1 Cross-validation (Random Forest, 5-fold stratified, training set)

| Fold | Accuracy |
|---:|---:|
| 1 | 0.9953 |
| 2 | 0.9858 |
| 3 | 0.9810 |
| 4 | 0.9858 |
| 5 | 0.9905 |
| **Mean** | **0.9877** |
| **Std** | **0.0048** |

The cross-validated mean (0.9877) is close to the test accuracy (0.9848) and the fold-to-fold spread is small (std 0.0048), so the score is stable across splits rather than a lucky single split. Cross-validation was measured only for the best model; the other six models have no CV score in the notebook output.

### 8.2 Train/test gap and fit verdict

| Measure | Value |
|---|---:|
| Train accuracy (Random Forest) | 1.0000 |
| Test accuracy (Random Forest) | 0.9848 |
| Train minus test gap | 0.0152 |
| Verdict (notebook rule) | fit looks balanced |

The notebook's rule is: overfitting if the gap exceeds 0.10, underfitting if test accuracy is below 0.60, otherwise the fit looks balanced. The gap here is 0.0152, so the verdict is **fit looks balanced**. One honest caveat: the training accuracy of 1.0000 means the forest fits the training data perfectly, which is typical for unpruned trees. The small gap (0.0152) and the cross-validated mean (0.9877) are the evidence that this perfect training fit still generalises to unseen patients in this dataset.

### 8.3 Baseline comparison

| Model | Test accuracy |
|---|---:|
| Majority-class dummy (always predict positive) | 0.6136 |
| Random Forest (best model) | 0.9848 |

The best model beats the trivial baseline by 0.3712 — the score is earned by the features, not by the class balance.

## 9. Final Prediction Demo + Verdict

The notebook's last cell predicts three held-out test patients, one by one, and prints predicted vs. true for each:

| Sample | Predicted | True | Result |
|---:|---:|---:|---:|
| 0 | 1 | 1 | CORRECT |
| 1 | 0 | 0 | CORRECT |
| 2 | 1 | 1 | CORRECT |

**Demo result: 3 of 3 correct.**

**Overall verdict:** the Random Forest model predicts heart-attack outcome on this dataset at 0.9848 test accuracy with a 5-fold CV mean of 0.9877, a balanced error profile (2 false positives, 2 false negatives out of 264), and a small train/test gap (0.0152). The result is strong but narrow: it is measured on one dataset of 1,319 patients, with troponin and CK-MB doing most of the work. It is a modelling result, not a clinical tool — see Section 10.

## 10. Future Plan

1. **External validation.** Test the model on patients from a different hospital and time period before trusting the 0.9848 figure outside this dataset.
2. **Outlier handling.** Decide how to treat the extreme values (heart rate up to 1,111, CK-MB up to 300.00) — verify them, cap them, or model them explicitly — and measure whether the scores change.
3. **Cross-validate every model.** The current notebook measures CV only for the winner; running 5-fold CV for all seven models would make the tie at 0.9848 fully comparable.
4. **Tune the winner.** Grid-search the Random Forest (tree depth, minimum samples per leaf, number of trees) and check whether the train accuracy of 1.0000 can be lowered without losing test accuracy.
5. **Calibration and thresholds.** Check whether the predicted probabilities are calibrated, and pick a decision threshold by clinical cost (a missed positive costs more than a false alarm) instead of the default 0.5.
6. **Explainability.** Add per-patient explanations (for example SHAP values) so a prediction can be traced back to troponin, CK-MB and age for an individual patient.
7. **More data and features.** Add further clinical measurements and a larger, more diverse patient sample; re-check the age-band and gender patterns on the larger sample.
8. **No clinical use without review.** Any move toward real patient use needs clinical review, regulatory checks and a prospective study — none of that is part of this notebook.

## 11. References

- Pedregosa, F. et al. Scikit-learn: Machine Learning in Python. https://scikit-learn.org/stable/ — used for the train/test split, cross-validation, all models except XGBoost, and all metrics.
- Chen, T. and Guestrin, C. XGBoost: A Scalable Tree Boosting System. https://xgboost.readthedocs.io/ — used for the XGBoost classifier.
- McKinney, W. pandas: data structures for data analysis. https://pandas.pydata.org/docs/ — used for data loading, cleaning and analysis.
- Hunter, J. D. Matplotlib: A 2D graphics environment. https://matplotlib.org/stable/ — used for all figures.
- Waskom, M. seaborn: statistical data visualization. https://seaborn.pydata.org/ — used for the boxplots, scatterplots and the confusion-matrix heatmap.
- Harris, C. R. et al. NumPy. https://numpy.org/doc/ — used for numerical work throughout the notebook.
- Dataset file used by the notebook: `Medicaldataset.csv` (1,319 rows, 9 columns), as described in Section 6.

## 12. Reproducibility

- **Notebook:** `32-heart-attack-98-github.ipynb` — 34 code cells, 0 markdown cells, 0 comments, 0 error outputs. Every cell was executed end to end; the last cell is the 3-sample prediction demo (3/3 correct).
- **Data:** the file `Medicaldataset.csv` (1,319 rows, 9 columns) must be present where the notebook looks for it. The notebook searches a small list of candidate locations by file name and loads the first copy found.
- **Environment:** Python 3.12, pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost. The notebook sets `random_state=42` everywhere a random choice is made (split, cross-validation folds, all models that accept it), so re-running it on the same data file gives the same numbers.
- **Split:** stratified 80/20 split — 1,055 training rows, 264 test rows.
- **Results file:** the notebook writes `results_summary.csv` with one row per model (test accuracy, precision, recall, F1, ROC-AUC, CV score). Every number in Section 7 matches that file and the stored notebook outputs exactly.
- **Figures:** the executed notebook stores no image outputs (it uses the non-interactive Agg backend), so the PNGs in `figures/` were rendered by running the notebook's own plotting cells against the same data file, with the same code and the same settings. Re-running the notebook's model cells gives the same metrics (Random Forest 0.9848 test accuracy, 0.9954 ROC-AUC; feature importances Troponin 0.5832, CK-MB 0.2618), confirming the figures match the stored outputs.
