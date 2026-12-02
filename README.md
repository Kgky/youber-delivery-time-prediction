# YOUber: Delivery Time Prediction

An end-to-end machine-learning pipeline that predicts last-mile delivery time (in minutes) for about 43,700 Amazon delivery orders. It also includes a classifier that flags orders likely to be late.

Built as a 7-person group project for **AIT201 Applied Machine Learning** (Xiamen University Malaysia, semester 2026/04).

## Results (held-out 20% test set)

| Model | MAE (min) | RMSE | R² |
|---|---|---|---|
| **HistGradientBoosting** | **17.19** | 22.07 | 0.818 |
| LightGBM | 17.25 | 22.16 | 0.816 |
| Random Forest | 17.37 | 22.61 | 0.809 |
| XGBoost | 18.42 | 23.58 | 0.792 |
| Linear Regression (baseline) | 25.88 | 32.48 | 0.605 |

- 5-fold cross-validation gives the same picture (best CV-MAE 17.22 ± 0.10).
- Tuning, extra features and stacking all land within noise of the baseline, so the limit is the features, not the model.
- The late-delivery classifier (LightGBM, more than 160 min counts as late) reaches ROC-AUC 0.96 with recall 0.81.

## Pipeline

1. **Cleaning.** Fixes inconsistent category labels and drops rows with invalid coordinates, impossible distances or corrupt agent ratings. 91% of rows are kept.
2. **Feature engineering.** Haversine distance, order hour, day of week, weekend flag, and order-to-pickup preparation time (with a fix for orders that cross midnight).
3. **Leakage-free preprocessing.** Imputation, ordinal and one-hot encoding, and scaling all happen inside a scikit-learn `ColumnTransformer` that is fitted on the training split only.
4. **Models.** Linear Regression, Random Forest, HistGradientBoosting, XGBoost and LightGBM, evaluated with MAE, RMSE, MAPE, R², cross-validation, a learning curve and error broken down by segment.
5. **Interpretation.** Random Forest importances, permutation importance and linear coefficients.
6. **Demo.** Predictions for sample orders, plus what-if analysis.

Main drivers: whether the order is **grocery** (about 90 minutes faster than every other category), **traffic**, **weather**, **agent rating** and **distance**. Semi-urban orders are much slower, but only about 150 orders are semi-urban.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook youber_delivery_time.ipynb
```

Data: [Amazon Delivery Dataset (Kaggle)](https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset), included in `data/`.

## Changes since submission

The first commit is the notebook as submitted. Afterwards:

- Fixed the live-demo presets (an invalid weather value `"S"`, a rating typo, and a preset labelled "suburban" that used a metropolitan area).
- Toned down claims the data doesn't support: tuning gains are within cross-validation noise, the semi-urban segment is very small, and the category effect is grocery vs. the rest.
- Re-ran the notebook top to bottom so every output matches the code.
