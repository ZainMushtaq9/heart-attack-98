# Heart Attack Prediction — Seven-Model Comparison

Predict whether a patient had a heart attack from eight routine clinical measurements: age, gender, heart rate, systolic and diastolic blood pressure, blood sugar, CK-MB and troponin.

## Result

| Model | Test accuracy | Precision | Recall | F1 | ROC-AUC | 5-fold CV |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.9848** | **0.9840** | **0.9840** | **0.9840** | **0.9954** | **0.9877** |
| AdaBoost | 0.9848 | 0.9840 | 0.9840 | 0.9840 | 0.9850 | — |
| Gradient Boosting | 0.9848 | 0.9840 | 0.9840 | 0.9840 | 0.9853 | — |
| XGBoost | 0.9848 | 0.9840 | 0.9840 | 0.9840 | 0.9832 | — |
| Decision Tree | 0.9811 | 0.9809 | 0.9791 | 0.9800 | 0.9791 | — |
| Logistic Regression | 0.7992 | 0.7895 | 0.7838 | 0.7863 | 0.8885 | — |
| GaussianNB | 0.6970 | 0.7746 | 0.7513 | 0.6956 | 0.8483 | — |

Four models tie at 0.9848 test accuracy. **Random Forest** is the best model: it has the highest ROC-AUC (0.9954) and the only cross-validated score measured (5-fold CV mean 0.9877). Precision, recall and F1 are macro-averaged. Cross-validation was measured only for the best model, so "—" means not measured.

- **Test set:** 264 patients, 260 correct, 4 wrong (2 false positives, 2 false negatives).
- **Majority-class baseline:** 0.6136 — the best model beats it by 0.3712.
- **Train/test gap:** train 1.0000, test 0.9848, gap 0.0152 — fit looks balanced.
- **Final demo:** 3 of 3 held-out test patients predicted correctly.

## What drives the prediction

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

Troponin and CK-MB together account for 0.8450 of the Random Forest importance. A single rule — troponin above 0.4 — already marks 99.09% of those patients as positive, but troponin at or below 0.4 still leaves 53.91% positive, so one threshold is not enough.

## Graphs

![Confusion matrix](figures/fig_confusion_matrix.png)

![ROC curves](figures/fig_roc_curves.png)

![Feature importances](figures/fig_feature_importances.png)

![Feature correlation with target](figures/fig_correlation.png)

![Feature distributions](figures/fig_histograms.png)

![Boxplots by target](figures/fig_boxplots.png)

![Scatterplots](figures/fig_scatter.png)

## Dataset

`Medicaldataset.csv` — 1,319 patients, 9 columns (Age, Gender, Heart rate, Systolic blood pressure, Diastolic blood pressure, Blood sugar, CK-MB, Troponin, Result). Target: positive 810 (61.41%), negative 509 (38.59%). No missing values, no duplicate rows. The notebook loads the file by name; no local copy of the data file is stored in this folder. Honest note: the data contains extreme values the notebook does not remove — heart rate up to 1,111 and CK-MB up to 300.00 — and they stay in both training and test sets.

## Method

Exploratory analysis (distributions, boxplots, correlations, group means, age-band and gender rates, threshold checks) → encode the text target to 1/0 → stratified 80/20 split (`random_state=42`: 1,055 train, 264 test) → train seven classifiers on the same split → compare with the same five metrics → 5-fold stratified cross-validation on the winner → confusion matrix, ROC curves, feature importances, train/test gap check, dummy baseline, and a 3-sample prediction demo.

## Files

- `32-heart-attack-98-github.ipynb` — the full notebook: 34 code cells, 0 markdown cells, 0 comments, 0 error outputs, executed end to end.
- `REPORT.md` — full write-up: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, reproducibility.
- `figures/` — the seven figures from the notebook's plotting cells.

## Reproducibility

Python 3.12 with pandas, NumPy, matplotlib, seaborn, scikit-learn and XGBoost. `random_state=42` is set everywhere a random choice is made, so re-running the notebook on the same data file gives the same numbers. All figures and tables match the stored notebook outputs exactly.
