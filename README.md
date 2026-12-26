# California House Price – Model Validation, Overfitting Control & Hyperparameter Tuning

**Author:** Jewel Kariya  
AI & ML Internship – Task 3. Builds on Tasks 1 and 2: instead of just comparing models, this project checks whether the
scores can be **trusted**: overfitting detection, cross-validation, systematic tuning with `GridSearchCV`, and a justified final model.

## Key results

| Model | CV RMSE (5-fold) | Test RMSE | Test R² |
|---|---|---|---|
| Linear Regression (Task 2 baseline) | 0.721 ± 0.014 | 0.746 | 0.576 |
| Decision Tree, depth 5 (Task 2) | 0.723 ± 0.010 | 0.724 | 0.600 |
| Decision Tree, tuned | 0.615 ± 0.021 | 0.598 | 0.727 |
| Gradient Boosting, tuned | 0.461 ± 0.012 | 0.449 | 0.846 |
| **Gradient Boosting, tuned + engineered features (final)** | **0.452 ± 0.011** | **0.438** | **0.854** |

RMSE is in units of $100,000. The final model's average error (MAE) is about **$28k**, versus about $53k for the baseline.

![Validation curve](outputs/fig_validation_curve.png)

## What this project shows
1. **Overfitting vs. underfitting** – an un-limited decision tree has train RMSE 0.000 vs. test 0.703; linear models underfit
2. **Validation curve and learning curves** – the bias-variance trade-off made visible
3. **Cross-validation** – 5-fold results with spread, and why a single train/test split can mislead (30 random splits)
4. **GridSearchCV** for Decision Tree (two grids), Ridge and Gradient Boosting, plus early stopping
5. **Nested cross-validation** – tuning did not inflate the score (0.450 vs 0.452)
6. **Final model justification** – why it was chosen, how overfitting was reduced, why CV is trustworthy, trade-offs

## Files
```
├── AI_ML_Task3_Model_Validation_Tuning.ipynb   # main notebook
├── Task3_Report.pdf                            # 3-page report
├── features.py                                 # feature engineering from Task 2 (needed to load the saved model)
├── make_report.py                              # rebuilds the PDF from the notebook results
├── outputs/                                    # best_model.joblib, CSV result tables, figures, results.json
├── data/housing.csv                            # CSV fallback dataset
└── requirements.txt
```
CSV tables in `outputs/`: `cross_validation_results.csv`, `tuning_results.csv`, `tuning_results_decision_tree.csv`, `model_comparison.csv`.

## Run
```bash
pip install -r requirements.txt
jupyter notebook AI_ML_Task3_Model_Validation_Tuning.ipynb     # run all cells (about 3-6 minutes)
python make_report.py                                          # optional: rebuild the PDF
```

Use the saved model (it accepts the 8 raw columns):
```python
import joblib, pandas as pd
model = joblib.load("outputs/best_model.joblib")     # run from the repo folder so features.py can be imported
house = pd.DataFrame([{"MedInc": 5, "HouseAge": 20, "AveRooms": 5.5, "AveBedrms": 1.1,
                       "Population": 1200, "AveOccup": 3, "Latitude": 34.05, "Longitude": -118.25}])
print(model.predict(house)[0] * 100000)
```
