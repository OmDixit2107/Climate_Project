# Climate Change Prediction and Analysis Using Machine Learning

An extended implementation study based on:

> Sindhuja, E., Begum, M.S., Shanthi, U., Neha, E., Madhurima, Y. (2025).
> "Climate Change Prediction and Analysis Using Machine Learning."
> Proceedings of ICRDICCT'25, pp. 401-406.

Department of Computer Science and Engineering
Indian Institute of Information Technology Vadodara

## Team

| Name                | Roll Number |
|---------------------|-------------|
| Om Dixit            | 202351094   |
| Sudeep Gupta        | 202352334   |
| Hardik Kannojia     | 202351044   |
| Vaibhav Joshi       | 202351051   |
| Aditya Hingwasiya   | 202351172   |

---

## Overview

This project implements a complete, end-to-end machine learning pipeline for
climate change prediction. It extends the original paper with four key
contributions:

1. **Real observational data** from NASA GISTEMP, NOAA Mauna Loa CO2 records,
   OWID sea-level series, and Open-Meteo reanalysis -- replacing synthetic generation.
2. **Data leakage prevention** -- 20 contemporaneous target-derived features
   (rolling statistics, climate indices, interaction terms computed from the
   current-step target) are removed before training.
3. **1-step-ahead causal forecasting** -- the target is shifted forward by one
   month so features at time t predict temperature at t+1 only.
4. **Upgraded Hybrid AI-Physics model** -- the physics component uses the full
   Stefan-Boltzmann energy-balance equation with CO2-modulated effective
   emissivity rather than a simplified log-forcing proxy.

---

## Dataset

| Field               | Source                                      | Notes                                                  |
|---------------------|---------------------------------------------|--------------------------------------------------------|
| temperature         | NASA GISS GISTEMP v4 (GLB.Ts+dSST.csv)     | Global land-ocean anomaly + 14 C baseline offset       |
| co2                 | NOAA GML Mauna Loa (co2_mm_mlo.csv)         | Atmospheric CO2 in ppm (Keeling Curve)                 |
| sea_level_mm        | Our World in Data sea-level rise CSV        | Global mean sea level in mm, resampled monthly         |
| precipitation       | Open-Meteo Historical API (ERA5 reanalysis) | Monthly precipitation totals at a single grid point    |
| relative_humidity   | Open-Meteo Historical API                   | Monthly mean relative humidity at 2 m                  |
| tmax / tmin         | Derived (placeholder offsets)               | +/- 3 C offsets for schema compatibility               |

- **Total records:** 720 monthly observations (January 1961 to December 2020)
- **Raw columns:** 12
- **Engineered features:** 76 total, 52 retained after leakage removal
- **Train split:** 565 samples (November 1961 to November 2008)
- **Test split:** 142 samples (December 2008 to September 2020)

No API keys are required for the default real-data sources.

---

## Models

| Model              | Category         | Key Configuration                                          |
|--------------------|------------------|------------------------------------------------------------|
| Linear Regression  | Baseline         | OLS on 52 causal features; no regularisation               |
| Random Forest      | Baseline         | 200 estimators, GridSearchCV depth                         |
| KNN                | Baseline         | GridSearchCV over k in {3, 5, 7, 10, 15}; best k=7        |
| Decision Tree      | Baseline         | GridSearchCV over depths {3, 5, 7, 10, None}               |
| CatBoost           | Gradient Boosted | 1000 iterations, lr=0.05, depth=8, early stopping          |
| XGBoost            | Gradient Boosted | 500 estimators, lr=0.05, max_depth=6                       |
| Gradient Boosting  | Gradient Boosted | 300 estimators, lr=0.05                                    |
| LSTM (Vanilla)     | Deep Learning    | 64 units, dropout=0.3, seq_length=24, 144,193 params       |
| 1D-CNN             | Deep Learning    | Conv1D(64)+Conv1D(128)+GAP+Dense, 43,073 params            |
| Voting Ensemble    | Ensemble         | Weighted average of RF + CatBoost + XGBoost                |
| Hybrid AI-Physics  | Hybrid           | Stefan-Boltzmann energy balance + CatBoost residual        |

---

## Results

All metrics are computed on Z-normalised temperature targets using a strict
temporal (chronological) 80/20 split with no shuffling.

| Model              | MSE    | MAE    | RMSE   | R2      |
|--------------------|--------|--------|--------|---------|
| LinearRegression   | 0.0047 | 0.0543 | 0.0685 |  0.9785 |
| HybridAIPhysics    | 0.0816 | 0.2314 | 0.2857 |  0.6257 |
| RandomForest       | 0.4351 | 0.5262 | 0.6596 | -0.9949 |
| CNN_1D             | 0.4363 | 0.5201 | 0.6606 | -0.9750 |
| LSTM_vanilla       | 0.4426 | 0.5265 | 0.6653 | -1.0035 |
| DecisionTree       | 0.4591 | 0.5490 | 0.6776 | -1.1048 |
| GradientBoosting   | 0.5063 | 0.5680 | 0.7116 | -1.3214 |
| VotingEnsemble     | 0.5195 | 0.5768 | 0.7208 | -1.3819 |
| KNN                | 0.5800 | 0.6304 | 0.7616 | -1.6591 |
| XGBoost            | 0.7753 | 0.7380 | 0.8805 | -2.5545 |
| CatBoost           | 1.2970 | 0.9189 | 1.1388 | -4.9463 |

**Best model:** Linear Regression (RMSE = 0.0685, R2 = 0.978)

The dominant AR(1) structure of monthly global mean temperature means that
the lag-1 temperature feature alone explains most of next month's value.
Linear Regression exploits this directly; nonlinear models with higher
capacity overfit the training distribution and fail to generalise.

The Hybrid AI-Physics model ranks second (RMSE = 0.286, R2 = 0.626),
validating the physics-informed residual correction paradigm.

---

## Pipeline Architecture

```
Real Data Sources
(NASA / NOAA / OWID / Open-Meteo)
          |
          v
  Data Collection (720 samples, 12 columns)
          |
          v
  Preprocessing
  - Temporal interpolation for missing values
  - 12-month rolling mean noise removal
  - Raw column preservation (_raw suffix, then dropped)
          |
          v
  Feature Engineering (14 -> 76 columns)
  - Temporal cyclical encoding (month sin/cos, quarter, decade)
  - Lag features: t-1, t-3, t-6, t-12 for temp, CO2, precipitation
  - Rolling statistics: mean, std, min, max over 3, 6, 12 months
  - Climate indices: ENSO proxy, PDSI proxy, 30-yr anomaly
  - Interaction features: CO2*temp, aridity proxy, cumulative CO2
          |
          v
  Leakage Removal (76 -> 52 causal features)
  - Removes tmax, tmin, enso_proxy, pdsi_proxy, temp_anomaly_30yr,
    temp_rate_of_change, co2_temp_interaction, aridity_proxy,
    and all same-step rolling statistics of temperature
          |
          v
  1-Step-Ahead Target Alignment
  y[t] = temperature[t+1]
          |
          v
  Z-Normalisation (fit on training partition only)
          |
          v
  Temporal 80/20 Split (no shuffling)
  - Train: Nov 1961 - Nov 2008 (565 samples)
  - Test:  Dec 2008 - Sep 2020 (142 samples)
          |
          v
  Model Training (11 models)
          |
          v
  Evaluation (MSE, MAE, RMSE, R2, MAPE)
          |
          v
  Visualization (19 publication-quality plots at 300 dpi)
          |
          v
  Artifacts saved to data/processed/ and reports/figures/
```

---

## Project Structure

```
Climate_Project/
  main.tex                              LaTeX source for the full report
  Climate_Report.pdf                    Compiled project report
  climate-term-paper.pdf                Reference paper (Sindhuja et al.)
  approach.md                           Detailed implementation specification
  climate_ml/
    config.yaml                         All hyperparameters and settings
    requirements.txt                    Python dependencies
    pipeline.log                        Last pipeline execution log
    src/
      data_collection.py                Real data fetching + synthetic fallback
      real_data_sources.py              NASA / NOAA / OWID / Open-Meteo clients
      preprocessing.py                  Z-normalisation, split, sequences
      feature_engineering.py            Temporal, lag, climate indices
      evaluation.py                     Metrics, comparison, residual analysis
      visualization.py                  All publication-quality plots
      pipeline.py                       End-to-end orchestrator (8 steps)
      models/
        baseline_models.py              Linear Regression, RF, KNN, Decision Tree
        catboost_model.py               CatBoost with Optuna hyperparameter tuning
        lstm_model.py                   Vanilla LSTM (TensorFlow/Keras)
        cnn_model.py                    1D-CNN
        ensemble_model.py               Voting Ensemble, XGBoost, Gradient Boosting
        hybrid_ai_physics.py            Stefan-Boltzmann EBM + CatBoost residual
    dashboard/
      app.py                            Streamlit interactive dashboard
      gis_mapping.py                    Folium GIS maps
    tests/
      test_preprocessing.py
      test_models.py
      test_pipeline.py
    data/
      raw/                              Downloaded raw CSVs
      processed/                        Normalised data and saved models
    reports/
      figures/                          19 generated plots (300 dpi PNG)
```

---

## Installation and Usage

### Requirements

Python 3.9 or later is recommended.

```bash
cd climate_ml
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
python src/pipeline.py --config config.yaml
```

The default `config.yaml` has `data.use_real_api: true`. The first run
downloads data from NASA, NOAA, OWID, and Open-Meteo (no API keys required)
and may take several minutes. If any download fails, the pipeline raises
`RealDataFetchError` and stops -- there is no silent fallback to synthetic data.

For offline runs or unit tests, set `use_real_api: false` in `config.yaml`.

### Run the Dashboard

```bash
streamlit run dashboard/app.py
```

Requires the pipeline to have been run at least once so that trained models and
processed data exist in `data/processed/`.

### Run Tests

```bash
pytest tests/ -v
```

---

## Configuration

Key settings in `config.yaml`:

```yaml
data:
  use_real_api: true          # false for offline / synthetic mode
  target_variable: temperature
  sequence_length: 24         # LSTM/CNN sliding window length
  forecast_horizon: 1         # 1-step-ahead prediction

preprocessing:
  train_ratio: 0.80
  missing_strategy: interpolate
  noise_removal: rolling_mean
  noise_window: 12

models:
  run_baseline: true
  run_catboost: true
  run_lstm: true
  run_cnn: true
  run_ensemble: true
  run_hybrid: true
```

---

## Generated Outputs

After a successful pipeline run the following are produced.

**Figures** (in `reports/figures/`, 300 dpi PNG):

- time_series.png               -- Multi-variable climate time series with trend lines
- box_plots.png                 -- Monthly temperature and precipitation distributions
- scatter_co2_vs_temperature.png -- CO2 vs temperature with regression line
- correlation_heatmap.png       -- Feature correlation matrix
- climate_anomalies.png         -- Annual temperature anomaly bar chart (NASA style)
- model_comparison_rmse.png     -- RMSE bar chart across all 11 models
- pred_vs_actual_*.png          -- Predicted vs actual for each tabular model (9 files)
- residuals_linearregression.png -- Residual diagnostics for best model
- feature_importance_catboost.png -- Top-20 CatBoost feature importances
- training_history_lstm_vanilla.png -- LSTM training/validation loss curves
- training_history_cnn_1d.png   -- 1D-CNN training/validation loss curves

**Reports:**

- reports/evaluation_report.html        -- Full HTML evaluation report
- data/processed/model_comparison.csv   -- Metrics table for all models
- data/processed/scaler_params.json     -- Z-normalisation parameters

**Models** (in `data/processed/models/`):

- linearregression.joblib
- randomforest.joblib
- knn.joblib
- decisiontree.joblib
- catboost.cbm
- lstm_vanilla.keras

---

## Hybrid AI-Physics Model

The physics component solves the Stefan-Boltzmann energy balance:

```
T_eq = [ S * (1 - alpha) / (4 * epsilon(CO2) * sigma) ] ^ (1/4)

epsilon(CO2) = epsilon_0 - beta * ln(CO2 / CO2_ref)

Parameters:
  S          = 1361    W/m^2      Solar constant
  alpha      = 0.30              Planetary albedo
  sigma      = 5.67e-8 W/m^2/K^4 Stefan-Boltzmann constant
  epsilon_0  = 0.612             Base effective emissivity
  beta       = 0.015             CO2 sensitivity
  CO2_ref    = 280     ppm       Pre-industrial CO2
```

A CatBoost regressor (500 iterations, lr=0.05, depth=6) is trained on the
residuals between physics predictions and observed temperatures. The final
prediction is the sum of the physics baseline and the ML correction.

---

## Paper Compliance

- Z-normalisation applied as required by paper Figure 1
- 80/20 temporal train-test split, no shuffling, as required by paper Figure 1
- MSE, MAE, RMSE, and R2 all reported as required by paper Section 2.1.4
- Box plots generated as required by paper Figure 1
- Scatter plots generated as required by paper Figure 1
- CatBoost identified as best model per paper; on the leakage-free real-data
  benchmark, Linear Regression achieves the lowest RMSE due to the dominant
  AR(1) structure of global monthly temperature

---

## References

Sindhuja, E., Begum, M.S., Shanthi, U., Neha, E., Madhurima, Y. (2025).
"Climate Change Prediction and Analysis Using Machine Learning."
Proceedings of ICRDICCT'25, pp. 401-406.

NASA GISS. "GISS Surface Temperature Analysis (GISTEMP v4)."
https://data.giss.nasa.gov/gistemp/

NOAA GML. "Trends in Atmospheric Carbon Dioxide -- Mauna Loa."
https://gml.noaa.gov/ccgg/trends/

Prokhorenkova, L. et al. "CatBoost: unbiased boosting with categorical features."
NeurIPS 2018.

Chen, T. and Guestrin, C. "XGBoost: A scalable tree boosting system."
KDD 2016.

Hochreiter, S. and Schmidhuber, J. "Long short-term memory."
Neural Computation, 9(8), 1997.

Reichstein, M. et al. "Deep learning and process understanding for data-driven
Earth system science." Nature, 566, 2019.
