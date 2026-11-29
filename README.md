<p align="center">
  <img src="assets/banner.svg" alt="Food Delivery Time Prediction" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-1B4332?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-ML-2D6A4F?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/MLflow-Tracking-1B4332?style=for-the-badge&logo=mlflow&logoColor=white" alt="MLflow">
  <img src="https://img.shields.io/badge/mlxtend-SFS%20%7C%20SBS-2D6A4F?style=for-the-badge" alt="mlxtend">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F4A261?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/task-regression-1B4332?style=flat-square" alt="task">
  <img src="https://img.shields.io/badge/best%20model-Gradient%20Boosting-2D6A4F?style=flat-square" alt="best model">
  <img src="https://img.shields.io/badge/test%20RMSE-3.86%20min-F4A261?style=flat-square" alt="RMSE">
  <img src="https://img.shields.io/badge/test%20R%C2%B2-0.83-F4A261?style=flat-square" alt="R2">
  <img src="https://img.shields.io/badge/MLflow%20runs-74-1B4332?style=flat-square" alt="MLflow runs">
  <img src="https://img.shields.io/badge/status-complete-40916C?style=flat-square" alt="status">
</p>

<p align="center">
  <b>Predicting how many minutes a food order takes to arrive</b>, from hidden missing values and raw coordinates to a tuned Gradient Boosting model.<br>
  Every experiment, hyperparameter trial and figure is tracked with MLflow.
</p>

---

## Table of Contents

- [Overview](#overview)
- [Highlights](#highlights)
- [The Data](#the-data)
- [Workflow](#workflow)
- [Feature Engineering](#feature-engineering)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Feature Selection](#feature-selection)
- [Modelling](#modelling)
- [Hyperparameter Tuning](#hyperparameter-tuning)
- [Results](#results)
- [Learning Curves](#learning-curves)
- [Key Takeaways](#key-takeaways)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)
- [Team](#team)

---

## Overview

<p align="center">
  <img src="assets/delivery.svg" alt="Restaurant to customer delivery" width="70%">
</p>

Delivery apps show customers an estimated arrival time before the food arrives. A good estimate keeps customers satisfied and helps the company decide which driver takes an order and when extra drivers are needed.

This project builds an end-to-end supervised **regression** pipeline that predicts `Time_taken`, the delivery time in minutes, from the driver, the order, the locations, the time of day, the weather and the traffic.

## Highlights

| | |
|---|---|
| **Hidden problems found** | Missing values were stored as the text `"NaN "`, so pandas reported none. 91 dummy records (age 15 with rating 1, age 50 with rating 6) were also detected. |
| **Features built from raw data** | Haversine distance from 4 coordinate columns, order hour, day, month, pickup wait, meal period and city name. |
| **Stratified regression split** | The target was cut into 10 temporary bins so short, medium and long deliveries keep the same share in the train and test sets. |
| **Missing values as signal** | Orders with a missing `Festival` value all took 10 to 14 minutes, so missing categories get their own `"Missing"` label instead of being filled. |
| **Consensus feature selection** | A feature is removed only if mutual information, SFS and SBS all reject it. |
| **Full experiment tracking** | 74 MLflow runs: feature selection, baselines, 49 grid-search trials, test results and the final model. |

---

## The Data

| Property | Value |
|---|---|
| Source | [Food Delivery Dataset (Kaggle)](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset) |
| Size | 45,593 orders × 20 columns, from 22 Indian cities (February to April 2022) |
| Target | `Time_taken`: 10 to 54 minutes, mean 26.3, slightly right-skewed |
| Candidate features | 17 after feature engineering (8 numeric, 1 ordinal, 8 nominal) |
| Selected features | 15 after feature selection |
| Missing values | 8 columns, all below 5% (highest: driver rating, 4.18%) |

<p align="center">
  <img src="assets/data_preview.png" alt="Raw data sample" width="95%">
</p>

**Data quality issues found and fixed during the audit:**

- Extra spaces, the `conditions ` prefix on every weather value and the `(min) ` prefix on every target value were removed.
- Hidden `"NaN "` text was turned into real missing values, and text columns that hold numbers were converted.
- Dummy ages and ratings were set to missing and imputed.
- Some restaurant coordinates had a wrong minus sign and 3,640 restaurants sat at (0, 0) with the customer shifted the same way. The distance between the two points is still correct.

---

## Workflow

<p align="center">
  <img src="assets/workflow.svg" alt="Project workflow" width="100%">
</p>

---

## Feature Engineering

| New feature | Built from | Why |
|---|---|---|
| `distance_km` | 4 latitude and longitude columns (haversine formula) | Trip length, from 1.5 to 21 km |
| `order_hour` | Order time, with the pickup hour used when the order time is missing | Time of day, with no gaps |
| `order_period` | Order hour, grouped from the hourly plot | Morning, Lunch, Afternoon, Dinner and Night have clearly different delivery times |
| `order_day`, `order_month` | Order date | Day of week and month |
| `pickup_wait_min` | Pickup time minus order time | Waiting time at the restaurant |
| `city_name` | Delivery person ID (for example `INDORES13DEL02` gives INDO) | The city of the order |

---

## Exploratory Data Analysis

<table>
  <tr>
    <td width="50%"><img src="assets/figures/distance_and_multiple_deliveries.png" alt="Distance and multiple deliveries"></td>
    <td width="50%"><img src="assets/figures/traffic_weather_heatmap.png" alt="Traffic and weather heatmap"></td>
  </tr>
  <tr>
    <td><sub><b>Step patterns.</b> Distance increases the time in steps (about 21 minutes up to 4 km, 24 to 25 up to 10 km, about 30 beyond). Carrying 3 other orders raises the median from 22 to 48 minutes.</sub></td>
    <td><sub><b>Interaction.</b> In sunny weather traffic barely matters (20 to 23 minutes), but in cloudy or foggy weather a traffic jam raises the mean to about 37 minutes.</sub></td>
  </tr>
</table>

<p align="center">
  <img src="assets/figures/traffic_weather_festival_city.png" alt="Traffic, weather, festival and city" width="85%">
</p>

Festivals have the largest single effect (45 vs 25 minutes) but cover only 2% of orders. Driver rating and age also work in steps: drivers rated 4.5 or higher take about 24 minutes, and drivers aged 30 to 39 are about 6 minutes slower than those aged 20 to 29. These step patterns and interactions point towards tree-based models.

---

## Feature Selection

| Method | Type | Result |
|---|---|---|
| Variance threshold (0.01) | Filter | Flagged 3 rare categories but removed nothing, since rare categories such as Semi-Urban (median 49 minutes) are highly informative |
| Mutual information | Filter | `order_month` and `pickup_wait_min` score exactly 0 |
| SFS and SBS (Linear Regression, RMSE) | Wrapper | Both reached the same best subset of 13 features |
| **Consensus rule** | Combined | Remove a feature only if all three methods reject it, giving **15 selected features** |

<table>
  <tr>
    <td width="50%"><img src="assets/figures/mutual_information.png" alt="Mutual information"></td>
    <td width="50%"><img src="assets/figures/sfs_vs_sbs.png" alt="SFS vs SBS"></td>
  </tr>
</table>

From 11 to 17 features the SFS curve only moves between 5.962 and 5.965 minutes, far less than the variation across folds (0.021), so the consensus rule keeps every feature that still carries some information.

---

## Modelling

| Model | Family | Idea |
|---|---|---|
| Dummy (mean) | Baseline | Always predicts the average delivery time |
| Linear Regression | Linear | Weighted sum of the features |
| K-Nearest Neighbours | Instance-based | Average time of the most similar orders |
| Decision Tree | Tree | Yes/no splits, mean of each final group |
| Gradient Boosting | Ensemble | Many small trees, each correcting the previous ones |

**Baseline (5-fold CV, default settings):**

| Model | CV RMSE (min) | CV R² | Train RMSE |
|---|:---:|:---:|:---:|
| **Gradient Boosting** | **4.479** | **0.772** | 4.451 |
| KNN | 5.427 | 0.666 | 4.435 |
| Decision Tree | 5.490 | 0.658 | 0.000 |
| Linear Regression | 5.965 | 0.596 | 5.953 |
| Dummy | 9.387 | 0.000 | 9.386 |

Linear Regression underfits (equal but high errors), while the default Decision Tree overfits completely (training error 0).

---

## Hyperparameter Tuning

<p align="center">
  <img src="assets/figures/validation_curves.png" alt="RMSE for different hyperparameter values" width="85%">
</p>

Validation curves show RMSE for different values of each model's main hyperparameter. `GridSearchCV` then tested 49 combinations with 5-fold CV, each logged as a nested MLflow run.

| Model | Grid | Best settings | Default RMSE | Tuned RMSE |
|---|---|---|:---:|:---:|
| **Gradient Boosting** | trees 50/100/150, learning rate 0.05/0.1, depth 6/8/10 | 150 trees, learning rate 0.05, depth 8 | 4.479 | **3.866** |
| Decision Tree | depth 8 to 14, min leaf 10 to 50 | depth 12, min leaf 30 | 5.490 | 4.080 |
| KNN | neighbours 10 to 30, uniform or distance | 15, distance | 5.427 | 5.170 |
| Linear Regression (Ridge) | alpha 0.01 to 100 | alpha 1 | 5.965 | 5.965 |

<p align="center">
  <img src="assets/figures/grid_search_rmse.png" alt="Grid search RMSE" width="85%">
</p>

For Gradient Boosting, depth 8 sits in the middle of the grid: depth 10 overfits and depth 6 is slightly too simple. With learning rate 0.05, 100 and 150 trees give the same RMSE, so more trees would not help.

---

## Results

<p align="center">
  <img src="assets/results.svg" alt="Final results" width="90%">
</p>

**Test set (9,119 unseen orders):**

| Model | RMSE (min) | MAE (min) | R² | CV RMSE |
|---|:---:|:---:|:---:|:---:|
| **Gradient Boosting** | **3.864** | **3.065** | **0.830** | 3.866 |
| Decision Tree | 4.083 | 3.214 | 0.810 | 4.080 |
| KNN | 5.153 | 4.031 | 0.698 | 5.170 |
| Linear Regression | 6.051 | 4.829 | 0.583 | 5.965 |
| Dummy | 9.374 | 7.595 | 0.000 | 9.387 |

> Gradient Boosting cuts the Dummy's error by **59%**, and every test RMSE is very close to its CV RMSE, so the estimates are reliable.

<table>
  <tr>
    <td width="50%"><img src="assets/figures/predicted_vs_actual.png" alt="Predicted vs actual"></td>
    <td width="50%"><img src="assets/figures/residuals.png" alt="Residuals"><br><br><img src="assets/figures/feature_importance.png" alt="Feature importance"></td>
  </tr>
  <tr>
    <td><sub><b>Predicted vs actual.</b> Gradient Boosting and the Decision Tree stay closest to the diagonal. Linear Regression has the widest spread.</sub></td>
    <td><sub><b>Residuals and feature importance.</b> Errors are centred on 0 and 82.3% of orders are predicted within 5 minutes. Rating, weather, traffic, multiple deliveries, distance, age and vehicle condition carry about 94% of the importance.</sub></td>
  </tr>
</table>

---

## Learning Curves

<p align="center">
  <img src="assets/figures/learning_curves.png" alt="Learning curves" width="85%">
</p>

- **Linear Regression:** training and validation errors meet at about 5.96 and stay flat. High bias, so more data will not help.
- **KNN:** validation error keeps falling (5.77 to 5.17), so more data would still help.
- **Decision Tree:** the gap shrinks to 0.21 and the curve is flattening.
- **Gradient Boosting:** validation error falls from 4.30 to 3.87 with a gap of 0.55. Some variance, but the lowest validation error at every training size.

---

## Key Takeaways

- **Gradient Boosting** is the final model: test RMSE **3.86 minutes**, MAE **3.07 minutes**, R² **0.83**, with 82% of orders predicted within 5 minutes.
- It wins because the data is full of **step patterns** and **interactions**. Trees split exactly at the steps and boosting adds many small corrections, lowering bias without the high variance of a single deep tree.
- The **audit mattered**: finding hidden missing values and dummy records, building distance and time features, and keeping missing categories all preserved real signal.
- **Limitations:** some patterns look generated (5-minute steps in delivery times, waiting times of exactly 5, 10 or 15 minutes, traffic set by the time of day), and about 17% of the variation is unexplained. Features such as restaurant preparation time would likely help more than a more complex model.

---

## Project Structure

```text
MachineLearning-RegressionProject-DeliveryTimePrediction/
├── assets/                          # README images (banner, figures, data preview)
├── data/
│   └── train.csv                    # Raw dataset
├── mlruns/                          # MLflow experiment (74 runs)
├── Food_Delivery_Regression.ipynb   # Full pipeline, sections 1 to 10
└── README.md
```

The notebook is organised in 10 sections: setup, dataset audit, feature engineering, EDA, preprocessing, feature selection, baselines, hyperparameter tuning, test evaluation, and learning curves with conclusions.

---

## Getting Started

**1. Clone and install**

```bash
git clone https://github.com/MoheebAbusamra/MachineLearning-RegressionProject-DeliveryTimePrediction.git
cd MachineLearning-RegressionProject-DeliveryTimePrediction
pip install -U scikit-learn mlflow mlxtend pandas numpy matplotlib seaborn jupyter
```

**2. Run the notebook**

Open `Food_Delivery_Regression.ipynb` and run all cells in order (about 25 to 30 minutes, mostly Gradient Boosting tuning). To start the experiment log from scratch, delete the `mlruns/` folder first.

**3. Explore the experiments in MLflow**

```bash
# Windows (PowerShell)
$env:MLFLOW_ALLOW_FILE_STORE="true"
mlflow ui --backend-store-uri file:./mlruns

# macOS / Linux
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri file:./mlruns
```

Then open <http://127.0.0.1:5000>.

---

## Tech Stack

| Area | Tools |
|---|---|
| Data | pandas, NumPy |
| Visualisation | Matplotlib, seaborn |
| Modelling | scikit-learn (Pipeline, ColumnTransformer, GridSearchCV, validation and learning curves) |
| Feature selection | mlxtend (SFS, SBS), scikit-learn (VarianceThreshold, mutual information) |
| Experiment tracking | MLflow |

---

## Team

| | |
|---|---|
| **Moheeb Abusamra** | [![GitHub](https://img.shields.io/badge/GitHub-MoheebAbusamra-1B4332?style=flat-square&logo=github)](https://github.com/MoheebAbusamra) |
| **Judy Tarek** | Teammate |

<sub>Dataset: <a href="https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset">Food Delivery Dataset</a> by Gaurav Malik on Kaggle.</sub>
