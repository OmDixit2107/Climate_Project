# Climate Change Prediction and Analysis System

Machine Learning-based Climate Prediction
Based on: "Climate Change Prediction and Analysis Using Machine Learning" — Sindhuja et al., ICRDICCT'25, 2025

---

## Architecture

```
Real Climate Data
(NASA GISTEMP / NOAA CO2 / OWID Sea Level / Open-Meteo)
          |
          v
  Preprocessing
  (interpolation, rolling-mean noise removal, Z-normalisation)
          |
          v
  Feature Engineering (14 -> 76 columns)
  (temporal, lag/rolling, climate indices, interactions)
          |
          v
  Leakage Removal (76 -> 52 causal features)
          |
          v
  1-Step-Ahead Target Shift  [y_t = T_{t+1}]
          |
          v
  80/20 Temporal Train-Test Split
          |
          v
  +------------------------------+
  |   Model Training (11 models) |
  |------------------------------|
  | Linear Regression  [BEST]    |
  | Random Forest                |
  | K-Nearest Neighbours         |
  | Decision Tree                |
  | CatBoost                     |
  | XGBoost                      |
  | Gradient Boosting            |
  | LSTM (Vanilla)               |
  | 1D-CNN                       |
  | Voting Ensemble              |
  | Hybrid AI-Physics  [2nd]     |
  +------------------------------+
          |
          v
  Evaluation (MSE, MAE, RMSE, R2, MAPE)
          |
          v
  Visualization (19 plots, 300 dpi)
          |
          v
  Best Model: Linear Regression
  (RMSE = 0.0685, R2 = 0.978)
```

---

## Quick Start

### Installation

```bash
cd climate_ml
pip install -r requirements.txt
```

### Run Full Pipeline

```bash
python src/pipeline.py --config config.yaml
```

With `data.use_real_api: true` (default in `config.yaml`), step 1 downloads
public climate datasets over the internet. The first run may take several
minutes (Open-Meteo is queried in multi-year chunks). If any required download
fails, the process stops with `RealDataFetchError` — there is no silent
fallback to synthetic data. For offline runs or unit tests, set
`use_real_api: false`.

### Run Dashboard (after pipeline)

```bash
streamlit run dashboard/app.py
```

### Run Tests

```bash
pytest tests/ -v
```

---

## Real-World Data Sources (no API keys required for defaults)

| Field              | Source                          | Notes                                                      |
|--------------------|---------------------------------|------------------------------------------------------------|
| temperature        | NASA GISS GISTEMP v4            | Global land-ocean anomaly + 14 C baseline offset           |
| co2                | NOAA GML Mauna Loa              | Atmospheric CO2 in ppm (Keeling Curve)                     |
| sea_level_mm       | Our World in Data               | Global mean sea level (mm), resampled monthly              |
| precipitation      | Open-Meteo Historical API       | Monthly totals (mm), ERA5 reanalysis at one grid point     |
| relative_humidity  | Open-Meteo Historical API       | Monthly mean at 2 m, same grid point                       |
| tmax / tmin        | Derived (placeholder offsets)   | +/- 3 C from temperature; for schema compatibility only    |

Optional `noaa_api_token` in `config.yaml` is reserved for future NOAA CDO
integration; the default real-data path does not require it.

After the full pipeline completes, engineered data are written to
`data/processed/processed_data.csv`.

---

## Project Structure

```
climate_ml/
├── config.yaml                   # All hyperparameters and settings
├── requirements.txt              # Python dependencies
├── pipeline.log                  # Last pipeline execution log
├── src/
│   ├── data_collection.py        # Real data fetching + synthetic fallback
│   ├── real_data_sources.py      # NASA / NOAA / OWID / Open-Meteo clients
│   ├── preprocessing.py          # Z-normalisation, split, sequences
│   ├── feature_engineering.py    # Temporal, lag, climate indices
│   ├── evaluation.py             # MSE/MAE/RMSE/R2, comparison, HTML report
│   ├── visualization.py          # Publication-quality plots (300 dpi)
│   ├── pipeline.py               # End-to-end orchestrator (8 steps)
│   └── models/
│       ├── baseline_models.py    # Linear Regression, RF, KNN, Decision Tree
│       ├── catboost_model.py     # CatBoost with Optuna hyperparameter tuning
│       ├── lstm_model.py         # Vanilla LSTM (TensorFlow/Keras)
│       ├── cnn_model.py          # 1D-CNN
│       ├── ensemble_model.py     # Voting Ensemble, XGBoost, Gradient Boosting
│       └── hybrid_ai_physics.py  # Stefan-Boltzmann EBM + CatBoost residual
├── dashboard/
│   ├── app.py                    # Streamlit interactive dashboard
│   └── gis_mapping.py            # Folium GIS maps
├── tests/
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_pipeline.py
├── data/
│   ├── raw/                      # Downloaded raw CSVs
│   └── processed/                # Cleaned data and saved models
└── reports/
    └── figures/                  # 19 generated plots (300 dpi PNG)
```

---

## Models

| Model              | Category         | Key Configuration                                       |
|--------------------|------------------|---------------------------------------------------------|
| Linear Regression  | Baseline         | OLS; dominant AR(1) lag-1 feature gives RMSE = 0.0685  |
| Random Forest      | Baseline         | 200 estimators, GridSearchCV depth                      |
| KNN                | Baseline         | GridSearchCV over k in {3,5,7,10,15}; best k=7         |
| Decision Tree      | Baseline         | GridSearchCV over depths {3,5,7,10,None}                |
| CatBoost           | Gradient Boosted | 1000 iterations, lr=0.05, depth=8, early stopping       |
| XGBoost            | Gradient Boosted | 500 estimators, lr=0.05, max_depth=6                    |
| Gradient Boosting  | Gradient Boosted | 300 estimators, lr=0.05                                 |
| LSTM (Vanilla)     | Deep Learning    | 64 units, dropout=0.3, seq_length=24, 13 epochs         |
| 1D-CNN             | Deep Learning    | Conv1D(64+128) + GAP + Dense, 43,073 params             |
| Voting Ensemble    | Ensemble         | Weighted average of RF + CatBoost + XGBoost             |
| Hybrid AI-Physics  | Hybrid           | Stefan-Boltzmann EBM + CatBoost residual; R2 = 0.626   |

---

## Paper Compliance

- Z-normalisation applied (paper Figure 1)
- 80/20 temporal train-test split, no shuffling (paper Figure 1)
- MSE, MAE, RMSE, R2 all reported (paper Section 2.1.4)
- Box plots generated (paper Figure 1)
- Scatter plots generated (paper Figure 1)
- CatBoost identified as best model per paper; on the leakage-free real-data
  benchmark, Linear Regression achieves the lowest RMSE due to the dominant
  AR(1) structure of monthly global mean temperature

---

## References

Sindhuja, E., Begum, M.S., Shanthi, U., Neha, E., Madhurima, Y. (2025).
"Climate Change Prediction and Analysis Using Machine Learning."
Proceedings of ICRDICCT'25, pp. 401-406.
