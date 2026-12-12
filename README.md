# NYC Taxi Trip Duration Prediction

Predicts how long a New York City taxi trip will take from the pickup and
dropoff coordinates, the pickup time, and the passenger count. The project
covers data cleaning, feature engineering, a comparison of seven regression
models, and a Streamlit app where you pick the route on a map.

**[Live demo](https://nyc-taxi-trip-duration-prediction-mcfyenyegjyzfkskg9ppbw.streamlit.app)**
![App](outputs/app_screenshot.png)

| Best model | R² | MAE | RMSE |
|---|---|---|---|
| XGBoost | 0.803 | 172 s (about 3 min) | 288 s |

<p align="center">
  <img src="outputs/model_comparison.png" alt="Model comparison on the test set" width="100%">
</p>

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Data Cleaning](#data-cleaning)
- [Exploratory Analysis](#exploratory-analysis)
- [Feature Engineering](#feature-engineering)
- [Models and Results](#models-and-results)
- [Prediction Pipeline](#prediction-pipeline)
- [Streamlit App](#streamlit-app)
- [Setup and Usage](#setup-and-usage)
- [Deployment](#deployment)
- [Limitations and Next Steps](#limitations-and-next-steps)
- [Tech Stack](#tech-stack)

## Overview

The project has two parts:

1. **Experimentation** (`notebooks/nyc-taxi.ipynb`): the raw data is explored,
   cleaned, and used to train seven regression models plus a weighted ensemble.
2. **Production** (`src/` and `app/`): XGBoost is trained through a small
   reusable pipeline, saved as a `.pkl` file, and served by the Streamlit app.

## Project Structure

```
NYC-Taxi-Trip-Duration-Prediction/
├── app/
│   └── app.py                  # Streamlit app (map-based UI)
├── src/
│   ├── feature_engineering.py  # Datetime features, haversine distance, log target
│   ├── preprocessing.py        # Encoding and train/test split
│   ├── train.py                # Trains XGBoost and saves the artifacts
│   ├── predict.py              # Loads the model, aligns features, predicts
│   ├── evaluate.py             # MAE, RMSE and R2 helpers
│   ├── utils.py                # Haversine distance
│   └── pipeline_test.py        # Single-trip end-to-end check
├── notebooks/
│   └── nyc-taxi.ipynb          # EDA, cleaning, model comparison
├── models/
│   ├── xgb_model.pkl           # Production model
│   ├── features.pkl            # Feature order used at training time
│   └── *_model.pkl             # Other models from the notebook comparison
├── outputs/                    # Charts used in this README
├── test_src_pipeline.py        # Single-trip end-to-end check (verbose)
├── main.py                     # CLI entry point (work in progress)
├── requirements.txt
└── runtime.txt                 # Python 3.12
```

The dataset is not committed (`*.csv` is in `.gitignore`). Download it and place
it at `datasets/nyc_taxi_trip_duration.csv`.

## Dataset

[NYC Taxi Trip Duration on Kaggle](https://www.kaggle.com/datasets/parisrohan/nyc-taxi-trip-duration):
729,322 rows and 11 columns.

| Column | Description |
|---|---|
| `id` | Trip identifier (dropped) |
| `vendor_id` | Taxi vendor, 1 or 2 |
| `pickup_datetime` | When the trip started |
| `dropoff_datetime` | When the trip ended (dropped, it would leak the target) |
| `passenger_count` | Number of passengers |
| `pickup_longitude`, `pickup_latitude` | Pickup coordinates |
| `dropoff_longitude`, `dropoff_latitude` | Dropoff coordinates |
| `store_and_fwd_flag` | Whether the record was held in the vehicle before sending (Y/N) |
| `trip_duration` | Target, in seconds |

## Data Cleaning

Steps applied in the notebook, in order:

| Step | Rule | Effect |
|---|---|---|
| Geographic filter | Keep pickup and dropoff inside latitude 40.5 to 41.0 and longitude -74.05 to -73.7 | The raw data has points as far as latitude 51 and longitude -121 |
| Duration filter | Keep trips longer than 60 s and shorter than 12,600 s (3.5 h) | Removes 5,223 trips that look like cancellations or errors |
| Passenger filter | Keep 1 to 6 passengers | Removes 10 trips with 0 passengers and 1 trip with 9 |

After cleaning, 721,800 rows remain.

## Exploratory Analysis

**Target distribution.** `trip_duration` ranges from 1 second to 1,939,736
seconds (about 22 days) and is heavily right-skewed. The model is trained on
`log1p(trip_duration)`, and predictions are converted back to seconds with
`expm1`.

<p align="center">
  <img src="outputs/Trip%20duration%20Hist.png" alt="Histogram of log trip duration" width="48%">
  <img src="outputs/trip_duration_log.png" alt="Box plot of log trip duration" width="40%">
</p>

**Vendor and passenger count.** Average duration by vendor and by passenger
count (before the passenger filter, so 0, 7 and 9 passengers still appear).

<p align="center">
  <img src="outputs/vendor_id.png" alt="Average trip duration by vendor" width="40%">
  <img src="outputs/passenger_count.png" alt="Average trip duration by passenger count" width="40%">
</p>

**Correlations.** `distance` is by far the strongest signal (0.77 with trip
duration). The time features have weak individual correlations, but tree models
still pick up signal from them in combination.

<p align="center">
  <img src="outputs/target_correlation_ranking.png" alt="Correlation of each feature with trip duration" width="30%">
  <img src="outputs/geospatial_correlation_matrix.png" alt="Correlation matrix of coordinates" width="32%">
  <img src="outputs/time_vs_duration_corr.png" alt="Correlation matrix of datetime features" width="32%">
</p>

## Feature Engineering

| Feature | Description |
|---|---|
| `vendor_id` | Taxi vendor (1 or 2) |
| `passenger_count` | 1 to 6 |
| `pickup_longitude`, `pickup_latitude` | Pickup coordinates |
| `dropoff_longitude`, `dropoff_latitude` | Dropoff coordinates |
| `store_and_fwd_flag` | Encoded as 0 (N) or 1 (Y) |
| `hour`, `day`, `month`, `weekday` | Extracted from `pickup_datetime` |
| `is_weekend` | 1 for Saturday and Sunday |
| `distance` | Haversine distance in km between pickup and dropoff |

`id`, `pickup_datetime`, `dropoff_datetime`, `trip_duration` and
`trip_duration_log` are not used as inputs.

## Models and Results

Seven models were trained on the log-transformed target with an 80/20
train/test split. Hyperparameters were set by hand, without a search.

| Model | Hyperparameters |
|---|---|
| XGBoost | `n_estimators=2000`, `learning_rate=0.03`, `max_depth=6`, `tree_method="hist"` |
| HistGradientBoosting | `max_iter=2000`, `learning_rate=0.03`, `max_depth=10` |
| CatBoost | `iterations=2000`, `learning_rate=0.03`, `depth=6` |
| LightGBM | `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31` |
| Random Forest | `n_estimators=100`, `max_depth=15` |
| Extra Trees | `n_estimators=300`, `max_depth=15` |
| AdaBoost | `n_estimators=200`, `learning_rate=0.05` |

The ensemble averages the log-space predictions of XGBoost (70%) and
HistGradientBoosting (30%).

All metrics are on the held-out test set, in seconds, after converting back
with `expm1`.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **XGBoost** | **171.54** | **288.35** | **0.8034** |
| Ensemble (70% XGBoost + 30% HistGradientBoosting) | 171.56 | 288.50 | 0.8032 |
| HistGradientBoosting | 174.15 | 291.86 | 0.7985 |
| CatBoost | 180.27 | 300.51 | 0.7864 |
| LightGBM | 187.37 | 310.36 | 0.7722 |
| Random Forest | 191.64 | 314.25 | 0.7665 |
| Extra Trees | 204.63 | 328.70 | 0.7445 |
| AdaBoost | 258.29 | 411.40 | 0.5997 |

An R² of 0.80 means the model explains about 80% of the variance in trip
duration, and an MAE of 172 seconds means predictions are off by under three
minutes on average. XGBoost, HistGradientBoosting and CatBoost lead the
comparison. The ensemble does not beat XGBoost alone, so the production model
is a single XGBoost, which keeps the app simpler and faster.

### Feature importance

The saved production model relies mostly on trip distance.

<p align="center">
  <img src="outputs/feature_importance.png" alt="XGBoost feature importance" width="70%">
</p>

## Prediction Pipeline

```mermaid
flowchart LR
    A[Trip input] --> B[feature_engineering]
    B --> C[encode_categorical]
    C --> D[align_features]
    D --> E[XGBoost]
    E --> F[expm1]
    F --> G[Duration in seconds]
```

- **`feature_engineering`** parses `pickup_datetime`, adds `hour`, `day`,
  `month`, `weekday`, `is_weekend` and `distance`, and adds `trip_duration_log`
  when `trip_duration` is present (training only).
- **`encode_categorical`** drops `id` and `dropoff_datetime` if present and maps
  `store_and_fwd_flag` to 0/1.
- **`prepare_splits`** drops the datetime and target columns and returns an
  80/20 split.
- **`train.py`** trains XGBoost (`n_estimators=300`, `learning_rate=0.05`,
  `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`) and saves
  `models/xgb_model.pkl` and `models/features.pkl`.
- **`align_features`** reorders the input columns to match `features.pkl`,
  filling missing columns with 0.
- **`predict`** runs the model and applies `expm1`.

## Streamlit App

`app/app.py` lets you click a pickup and a dropoff point on a map of New York
and get the predicted duration.

- **Sidebar:** vendor, passenger count (1 to 6), pickup date and time, a mode
  switch for the next map click (pickup or dropoff), and a reset button.
- **Map:** built with Folium and limited to the NYC area. A green marker is the
  pickup, a red marker is the dropoff, and a blue line joins them once both are
  set. Instructions above the map change with each step.
- **Result:** the predicted time in minutes, plus seconds and hours. The app
  uses `store_and_fwd_flag = "N"` for every request.

The pickup point, dropoff point and click mode are kept in `st.session_state`.
The model and feature list are loaded once with `@st.cache_resource`. Each
prediction runs the same `feature_engineering`, `encode_categorical` and
`align_features` steps as training.

## Setup and Usage

Requires Python 3.12.

```bash
git clone https://github.com/muhammed-alaa74/NYC-Taxi-Trip-Duration-Prediction.git
cd NYC-Taxi-Trip-Duration-Prediction
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app/app.py
```

It opens at `http://localhost:8501`.

Retrain the model (needs `datasets/nyc_taxi_trip_duration.csv`):

```bash
python -m src.train
```

Check the pipeline on one sample trip:

```bash
python test_src_pipeline.py
```

Use the saved model in Python:

```python
import joblib
import numpy as np

model = joblib.load("models/xgb_model.pkl")
features = joblib.load("models/features.pkl")

seconds = np.expm1(model.predict(X[features]))
```

## Deployment

Deployed on Streamlit Community Cloud from the `main` branch, with `app/app.py`
as the main file.

`requirements.txt` must include `scikit-learn`: `app.py` does not import it
directly, but `src/preprocessing.py` does, and the build fails without it.

## Limitations and Next Steps

- The model is trained on trips inside the NYC bounding box, so predictions for
  points outside it (other cities, far airports) are unreliable.
- Training trips are capped between 1 minute and 3.5 hours, so unusually long
  trips are likely underestimated.
- The cleaning filters live in the notebook. `src/train.py` does not apply them
  yet, and it trains with a lighter XGBoost configuration than the one reported
  in the results table.
- The app ignores traffic, weather and special events.
- Ideas for improvement:
  - Add weather and traffic data.
  - Use neighborhood or zone features instead of raw coordinates.
  - Tune hyperparameters with a search.
  - Add prediction intervals next to the point estimate.
  - Use the XGBoost and HistGradientBoosting ensemble if the gain justifies the
    extra inference cost.

## Tech Stack

- **Language:** Python
- **Modeling:** scikit-learn, XGBoost, LightGBM, CatBoost
- **Data:** pandas, numpy
- **App:** Streamlit, Folium, streamlit-folium
- **Serialization:** joblib

## Dataset Credit

[NYC Taxi Trip Duration on Kaggle](https://www.kaggle.com/datasets/parisrohan/nyc-taxi-trip-duration)
