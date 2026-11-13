# Food Delivery Time Prediction

A regression project that predicts how many minutes a food delivery order will take to arrive.

## Dataset

The Kaggle Food Delivery Dataset with 45,593 orders from 22 Indian cities (February to April 2022). Each order includes the delivery person, locations, order and pickup times, weather, traffic, vehicle and order type.

Target: `Time_taken(min)`

## What the Notebook Covers

1. Data cleaning and audit
2. Feature engineering (distance, time features, city name)
3. Exploratory data analysis
4. Preprocessing pipeline and stratified train/test split
5. Feature selection (variance threshold, mutual information, SFS and SBS)
6. Baseline models
7. Hyperparameter tuning with validation curves and grid search
8. Final evaluation and learning curves

All runs are tracked with MLflow.

## Results

| Model | Test RMSE (min) | Test R2 |
|---|---|---|
| Gradient Boosting | 3.86 | 0.83 |
| Decision Tree | 4.08 | 0.81 |
| KNN | 5.15 | 0.70 |
| Linear Regression | 6.05 | 0.58 |
| Dummy | 9.37 | 0.00 |

The best model is Gradient Boosting with an MAE of 3.07 minutes. It cuts the baseline error by 59%.

## Project Structure

```
data/train.csv                    Dataset
Food_Delivery_Regression.ipynb    Main notebook
mlruns/                           MLflow tracking data
```

## How to Run

Install the requirements:

```
pip install pandas numpy matplotlib seaborn scikit-learn mlxtend mlflow jupyter
```

Open and run the notebook:

```
jupyter notebook Food_Delivery_Regression.ipynb
```

View the MLflow runs:

```
mlflow ui --backend-store-uri ./mlruns
```
