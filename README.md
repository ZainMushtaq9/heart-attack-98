# Heart Attack Prediction
An ML notebook, with a full 30-cell EDA, model training and validation.
Training and results are identical to the checked baseline (same models, same split, same seed where the baseline sets one). Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed.
- **Dataset:** Medicaldataset.csv — 1319 rows, target `Result`
- **Notebook:** `heart-attack-98.ipynb` (52 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=264)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest Classifier | **0.9811** | 0.9809 | 0.9790 | 0.9799 | 0.9901 |
| Decision Tree Classifier | **0.9773** | 0.9759 | 0.9759 | 0.9759 | 0.9759 |
| Gradiant Boosting Classifier | **0.9773** | 0.9778 | 0.9741 | 0.9759 | 0.9886 |
| Ada Boost Classifier | **0.9735** | 0.9711 | 0.9729 | 0.9720 | 0.9923 |
| Logistic Regression | **0.7992** | 0.7881 | 0.7847 | 0.7863 | 0.8941 |
| Naive Bayes Classifier | **0.7879** | 0.8180 | 0.8263 | 0.7877 | 0.9340 |
## Graphs
![eda05 target balance](outputs/figures/eda05_target_balance.png)
![eda25 feature target corr](outputs/figures/eda25_feature_target_corr.png)
![confusion matrix](outputs/figures/confusion_matrix.png)
![feature importance](outputs/figures/feature_importance.png)
![roc curve](outputs/figures/roc_curve.png)
![learning curve rf](outputs/figures/learning_curve_rf.png)
## What's inside
- `heart-attack-98.ipynb` — clean notebook: 52 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), training and validation
- `data/Medicaldataset.csv` — dataset (1319 rows)
- `outputs/figures/` — 36 PNG charts
- `outputs/tables/` — 30 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 32-heart-attack-98
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
heart-attack-98.ipynb \
--output heart-attack-98.ipynb \
--ExecutePreprocessor.timeout=1800
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.
