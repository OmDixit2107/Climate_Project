=======================================================================
MASTER IMPLEMENTATION PROMPT
Climate Change Prediction & Analysis System
Based on: "Climate Change Prediction and Analysis Using Machine Learning"
(Sindhuja et al., ICRDICCT'25, 2025)
=======================================================================

You are a senior ML engineer. Your task is to implement a complete,
production-quality Climate Change Prediction and Analysis System exactly
as described in the research paper above. Follow every section below
precisely and in order.

=======================================================================
SECTION 1 — PROJECT STRUCTURE
=======================================================================

Create the following directory and file layout:

climate_ml/
├── data/
│   ├── raw/                    # Downloaded/raw CSVs from sources
│   ├── processed/              # Cleaned, normalized datasets
│   └── sample/                 # Sample data for testing if no API access
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_evaluation.ipynb
│   └── 05_visualization.ipynb
├── src/
│   ├── __init__.py
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline_models.py      # Linear, KNN, Decision Tree, RF
│   │   ├── catboost_model.py       # Best model per paper
│   │   ├── lstm_model.py           # Deep Learning - time series
│   │   ├── cnn_model.py            # Spatial climate pattern analysis
│   │   ├── ensemble_model.py       # XGBoost + RF + Gradient Boosting
│   │   └── hybrid_ai_physics.py    # AI + physics-based hybrid
│   ├── evaluation.py
│   ├── visualization.py
│   └── pipeline.py                 # End-to-end pipeline runner
├── dashboard/
│   ├── app.py                      # Streamlit or Dash interactive dashboard
│   └── gis_mapping.py              # Folium/Plotly GIS maps
├── tests/
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_pipeline.py
├── requirements.txt
├── config.yaml                     # All hyperparameters and settings
└── README.md


=======================================================================
SECTION 2 — DEPENDENCIES (requirements.txt)
=======================================================================

Generate a complete requirements.txt including at minimum:
pandas, numpy, scikit-learn, catboost, xgboost, lightgbm,
tensorflow>=2.12, keras, torch, torchvision,
matplotlib, seaborn, plotly, folium, streamlit,
requests, netCDF4, cdsapi, xarray, geopandas,
pyyaml, joblib, tqdm, pytest


=======================================================================
SECTION 3 — DATA COLLECTION (src/data_collection.py)
=======================================================================

Implement a DataCollector class with the following methods:

3.1 fetch_noaa_data(start_year, end_year, variables)
    - Variables: temperature (TMAX, TMIN, TAVG), precipitation (PRCP)
    - Source: NOAA Global Historical Climatology Network (GHCN)
    - Use NOAA CDO API: https://www.ncdc.noaa.gov/cdo-web/api/v2/
    - Return: pandas DataFrame with datetime index

3.2 fetch_nasa_data(dataset_name)
    - Support: GISS Surface Temperature (GISTEMP), NASA POWER API
    - NASA POWER endpoint: https://power.larc.nasa.gov/api/temporal/
    - Return: pandas DataFrame

3.3 fetch_co2_data()
    - Source: NOAA Mauna Loa CO2 monthly data (Keeling Curve)
    - URL: https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv
    - Columns: year, month, decimal_date, average_co2, trend
    - Return: pandas DataFrame

3.4 fetch_sea_level_data()
    - Source: CSIRO / NASA satellite altimetry
    - Return: time series of global mean sea level (mm)

3.5 generate_sample_data(n_years=50, seed=42)
    - IMPORTANT: If API keys are not available, generate realistic
      synthetic climate data with the following properties:
      * Temperature: sinusoidal seasonal cycle + linear warming trend
        (+0.02°C/year) + Gaussian noise (σ=0.5°C)
      * Precipitation: log-normal distribution, seasonal variation
      * CO2: exponential growth from 315 ppm (1960) to 420 ppm (2023)
      * Sea level: linear rise + acceleration term + noise
      * Extreme events: Poisson-distributed occurrences
    - Return: dict of DataFrames keyed by variable name

3.6 load_or_generate(use_real_data=False)
    - Master method: attempts real API calls, falls back to synthetic
    - Saves to data/raw/ as CSV files
    - Returns unified DataFrame with all variables


=======================================================================
SECTION 4 — DATA PREPROCESSING (src/preprocessing.py)
=======================================================================

Implement a ClimatePreprocessor class exactly following the paper's
pipeline (Figure 1):

4.1 handle_missing_values(df, strategy='interpolate')
    - Strategies: 'interpolate' (time-based), 'forward_fill', 'mean'
    - Flag columns with >20% missing as unreliable
    - Return: cleaned DataFrame + missing_report dict

4.2 remove_noise(df, method='rolling_mean', window=12)
    - Methods: rolling mean, Savitzky-Golay filter, wavelet denoising
    - Apply to temperature and precipitation columns
    - Preserve original columns as {col}_raw

4.3 z_normalize(df, columns=None)
    - Apply Z-score normalization: z = (x - μ) / σ
    - This is EXPLICITLY specified in the paper (Figure 1)
    - Save scaler parameters to data/processed/scaler_params.json
    - Return: normalized DataFrame, fitted StandardScaler object

4.4 apply_pca(df, n_components=0.95, method='pca')
    - Methods: 'pca' (PCA), 'autoencoder' (as mentioned in paper)
    - For autoencoder: build simple encoder-decoder with bottleneck
    - Retain components explaining 95% of variance
    - Return: reduced DataFrame, explained_variance_ratio

4.5 train_test_split_temporal(df, train_ratio=0.80)
    - IMPORTANT: Use temporal split (not random) for time series
    - Paper specifies 80% train / 20% (shown as 28% in diagram — use 20%)
    - No data leakage: test set is always chronologically after train
    - Return: X_train, X_test, y_train, y_test

4.6 create_sequences(df, target_col, sequence_length=12, horizon=1)
    - For LSTM/RNN models: create sliding window sequences
    - sequence_length=12 → use 12 months to predict next horizon months
    - Return: numpy arrays X (n_samples, seq_len, n_features), y


=======================================================================
SECTION 5 — FEATURE ENGINEERING (src/feature_engineering.py)
=======================================================================

Implement ClimateFeatureEngineer with:

5.1 add_temporal_features(df)
    - Month, quarter, year, day_of_year, is_summer, is_winter
    - Cyclical encoding: sin/cos of month (to capture seasonality)
    - Decade indicator for trend analysis

5.2 add_lag_features(df, target_col, lags=[1,3,6,12])
    - Lagged values of temperature, precipitation, CO2
    - Rolling statistics: mean, std, min, max over windows [3,6,12]

5.3 add_climate_indices(df)
    - El Niño–Southern Oscillation (ENSO) index proxy
    - Palmer Drought Severity Index (PDSI) approximation
    - Anomaly calculation: deviation from 30-year climatological mean

5.4 add_interaction_features(df)
    - CO2 × temperature interaction
    - Precipitation / temperature ratio (aridity proxy)
    - Cumulative CO2 emissions column


=======================================================================
SECTION 6 — MODEL IMPLEMENTATIONS
=======================================================================

--- 6.1 src/models/baseline_models.py ---

Implement a BaselineModels class wrapping scikit-learn:

Models to implement (all from Figure 1 of the paper):
  a) LinearRegressionClimate
     - sklearn LinearRegression
     - Add polynomial features (degree=2) as option

  b) RandomForestClimate
     - n_estimators=200, max_depth=None, min_samples_split=5
     - Feature importance extraction method: get_feature_importance()

  c) KNNClimate (K-Nearest Regressor)
     - GridSearchCV over k in [3,5,7,10,15]
     - Distance metric: minkowski (default)

  d) DecisionTreeClimate
     - max_depth GridSearch over [3,5,7,10,None]
     - Plot tree visualization method

Each model class must implement:
  - fit(X_train, y_train)
  - predict(X_test)
  - evaluate(X_test, y_test) → returns dict with MSE, MAE, RMSE, R²
  - save_model(path) / load_model(path) using joblib


--- 6.2 src/models/catboost_model.py ---

Implement CatBoostClimate — THE BEST MODEL per the paper:

  - Base: catboost.CatBoostRegressor
  - Default hyperparameters:
      iterations=1000, learning_rate=0.05, depth=8,
      loss_function='RMSE', eval_metric='RMSE',
      early_stopping_rounds=50, verbose=100
  - Method: tune_hyperparameters(X_train, y_train, n_trials=50)
    * Use Optuna for Bayesian hyperparameter optimization
    * Search space: learning_rate [0.01-0.3], depth [4-12],
      l2_leaf_reg [1-10], iterations [500-2000]
  - Method: plot_feature_importance() using shap library
  - Method: cross_validate(X, y, n_splits=5, time_series=True)
    * Use TimeSeriesSplit for CV (no data leakage)
  - Save best model + params to data/processed/catboost_best.cbm


--- 6.3 src/models/lstm_model.py ---

Implement LSTMClimate using TensorFlow/Keras:

Architecture (implement all 3 variants):

  a) Vanilla LSTM:
     Input(shape=(sequence_length, n_features))
     → LSTM(128, return_sequences=True)
     → Dropout(0.2)
     → LSTM(64, return_sequences=False)
     → Dropout(0.2)
     → Dense(32, activation='relu')
     → Dense(forecast_horizon)

  b) Bidirectional LSTM:
     Bidirectional(LSTM(64)) wrapper
     Same structure as above

  c) Stacked LSTM with Attention:
     Add a custom Attention layer after the second LSTM
     Attention computes: softmax(Q·Kᵀ/√d) · V

  Training config:
  - optimizer: Adam(lr=0.001)
  - loss: 'mse'
  - callbacks: EarlyStopping(patience=20), ReduceLROnPlateau,
    ModelCheckpoint('best_lstm.h5')
  - batch_size=32, epochs=200
  - Plot training/validation loss curves


--- 6.4 src/models/cnn_model.py ---

Implement CNNClimate for spatial pattern analysis:

  a) 1D CNN for time-series:
     Input → Conv1D(64, kernel_size=3, activation='relu')
     → MaxPooling1D(2)
     → Conv1D(128, kernel_size=3, activation='relu')
     → GlobalAveragePooling1D()
     → Dense(64, activation='relu')
     → Dense(forecast_horizon)

  b) CNN-LSTM Hybrid:
     TimeDistributed(Conv1D) → LSTM → Dense
     For capturing both local patterns and long-range dependencies


--- 6.5 src/models/ensemble_model.py ---

Implement EnsembleClimate:

  a) VotingEnsemble: average predictions from RF + CatBoost + XGBoost
  b) StackingEnsemble:
     Base models: [RandomForest, XGBoost, LightGBM, CatBoost]
     Meta-learner: Ridge Regression
     Use TimeSeriesSplit for out-of-fold predictions
  c) GradientBoosting: sklearn GradientBoostingRegressor
  d) XGBoost wrapper with early stopping


--- 6.6 src/models/hybrid_ai_physics.py ---

Implement HybridAIPhysicsModel:

Physics component:
  - Simple energy balance model: dT/dt = (S(1-α)/4 - εσT⁴) / C
    Where: S=solar constant, α=albedo, ε=emissivity, σ=Stefan-Boltzmann
  - Implement as physics_predict(co2_ppm, solar_forcing) → delta_T

ML residual correction:
  - Train ML model (CatBoost) on residuals:
    residuals = observed_T - physics_T
  - Final prediction: physics_T + ml_correction

  Method: fit(X_train, y_train, co2_col='co2', temp_col='temperature')
  Method: predict(X_test) → physics_component + ml_residual
  Method: plot_decomposition() → show physics vs ML contribution


=======================================================================
SECTION 7 — EVALUATION (src/evaluation.py)
=======================================================================

Implement ModelEvaluator class:

7.1 compute_metrics(y_true, y_pred) → dict
    Compute ALL of the following (paper specifies MSE, MAE, RMSE, R²):
    - MSE:  mean_squared_error(y_true, y_pred)
    - MAE:  mean_absolute_error(y_true, y_pred)
    - RMSE: sqrt(MSE)
    - R²:   r2_score(y_true, y_pred)
    - MAPE: mean_absolute_percentage_error
    - Skill Score vs climatological baseline

7.2 compare_all_models(models_dict, X_test, y_test)
    - Input: {'LinearRegression': model1, 'CatBoost': model2, ...}
    - Output: pandas DataFrame sorted by RMSE ascending
    - Print formatted comparison table
    - Identify and announce best model (should be CatBoost per paper)

7.3 residual_analysis(y_true, y_pred, model_name)
    - Plot: residuals vs fitted, Q-Q plot, residual histogram
    - Test: Ljung-Box test for autocorrelation in residuals
    - Report: heteroscedasticity check (Breusch-Pagan)

7.4 cross_validation_report(model, X, y, n_splits=5)
    - TimeSeriesSplit cross-validation
    - Report mean ± std for all metrics
    - Plot CV fold performance

7.5 generate_evaluation_report(output_path='reports/evaluation.html')
    - Generate full HTML report with all metrics, plots, comparisons
    - Include model descriptions and hyperparameters


=======================================================================
SECTION 8 — VISUALIZATION (src/visualization.py)
=======================================================================

Implement ClimateVisualizer class with:

8.1 plot_time_series(df, columns, title)
    - Multi-line plot with confidence intervals
    - Highlight extreme events as red markers
    - Add trend line (linear regression overlay)

8.2 plot_box_plots(df, variables)
    - EXPLICITLY required by paper (Figure 1)
    - Monthly/seasonal box plots for temperature and precipitation
    - Add jitter points, color by decade

8.3 plot_scatter_plots(df, x_col, y_col, color_col=None)
    - EXPLICITLY required by paper (Figure 1)
    - Add regression line with 95% CI band
    - Color points by year or climate zone

8.4 plot_correlation_heatmap(df)
    - Full correlation matrix with significance masking
    - Annotated with Pearson r values

8.5 plot_feature_importance(model, feature_names)
    - Horizontal bar chart of top-20 features
    - SHAP summary plot for CatBoost model

8.6 plot_predictions_vs_actual(y_true, y_pred, dates, model_name)
    - Overlay actual vs predicted time series
    - Shade error region
    - Include metric annotations on plot

8.7 plot_climate_anomalies(df, baseline_period=(1951, 1980))
    - Temperature anomaly bar chart (red/blue NASA style)
    - Compute anomaly relative to baseline climatological mean

8.8 All plots must:
    - Be saved as high-res PNG (300 dpi) to reports/figures/
    - Use consistent color scheme: blues for temperature,
      greens for precipitation, reds for anomalies
    - Be publication-quality (proper axis labels, titles, legends)


=======================================================================
SECTION 9 — PIPELINE RUNNER (src/pipeline.py)
=======================================================================

Implement an end-to-end ClimatePipeline class:

9.1 run_full_pipeline(config_path='config.yaml')
    Step 1: Data Collection → load_or_generate()
    Step 2: Preprocessing → handle_missing → remove_noise →
            z_normalize → pca → train_test_split
    Step 3: Feature Engineering → all feature methods
    Step 4: Model Training → train all 6 model types
    Step 5: Evaluation → compare_all_models → generate_report
    Step 6: Visualization → generate all plots
    Step 7: Save final artifacts to data/processed/

9.2 config.yaml structure:
    data:
      use_real_api: false
      n_years_synthetic: 60
      target_variable: "temperature"
      sequence_length: 24
    preprocessing:
      normalize_method: "z_score"
      train_ratio: 0.80
      pca_components: 0.95
    models:
      run_baseline: true
      run_catboost: true
      run_lstm: true
      run_cnn: true
      run_ensemble: true
      run_hybrid: true
    evaluation:
      metrics: [mse, mae, rmse, r2]
      cv_splits: 5
    output:
      figures_dir: "reports/figures"
      models_dir: "data/processed/models"


=======================================================================
SECTION 10 — INTERACTIVE DASHBOARD (dashboard/app.py)
=======================================================================

Build a Streamlit dashboard with these pages/tabs:

Tab 1: "Climate Overview"
  - World map (Folium) showing temperature anomalies by region
  - Time series selector: choose variable, date range
  - Summary statistics cards: current temp, CO2 ppm, sea level

Tab 2: "Model Predictions"
  - Dropdown to select model (Linear/RF/CatBoost/LSTM/Ensemble)
  - Date range slider for forecast horizon
  - Plot: actual vs predicted with confidence intervals
  - Metrics table for selected model

Tab 3: "Model Comparison"
  - Side-by-side metrics table for all models
  - Bar chart: RMSE comparison across models
  - Best model highlight (CatBoost per paper)

Tab 4: "Extreme Event Detection"
  - Anomaly detection plot using Isolation Forest
  - Threshold slider for sensitivity
  - List of detected extreme events with dates

Tab 5: "Feature Analysis"
  - SHAP feature importance (CatBoost)
  - Correlation heatmap
  - PCA explained variance plot

Tab 6: "Data Explorer"
  - Upload custom CSV for prediction
  - Raw data table with search/filter
  - Download predictions as CSV


=======================================================================
SECTION 11 — GIS MAPPING (dashboard/gis_mapping.py)
=======================================================================

Implement GISClimateMapper:

11.1 create_temperature_map(df_with_coords)
     - Folium choropleth map of temperature anomalies
     - Color scale: blue (cold) → red (hot)
     - Popup: show station name, anomaly value, trend

11.2 create_precipitation_map(df_with_coords)
     - Circle markers sized by precipitation amount
     - Color by deficit/surplus vs climatological mean

11.3 create_extreme_events_map(events_df)
     - Plot hurricane/flood/drought locations
     - Marker icons by event type
     - Time slider to animate events over years


=======================================================================
SECTION 12 — TESTING (tests/)
=======================================================================

Write pytest unit tests:

12.1 test_preprocessing.py
     - test_z_normalize_mean_zero()
     - test_z_normalize_std_one()
     - test_no_data_leakage_in_split()
     - test_sequence_creation_shape()
     - test_missing_value_handling()

12.2 test_models.py
     - test_all_models_fit_predict()
     - test_catboost_beats_linear_rmse()
     - test_lstm_output_shape()
     - test_metrics_computation()

12.3 test_pipeline.py
     - test_full_pipeline_runs_without_error()
     - test_pipeline_saves_artifacts()


=======================================================================
SECTION 13 — README.md
=======================================================================

Write a comprehensive README with:
- Project overview referencing the paper
- Architecture diagram (ASCII or Mermaid)
- Installation instructions
- Quick start: python src/pipeline.py --config config.yaml
- Dashboard: streamlit run dashboard/app.py
- Description of each model and why CatBoost is the best
- Results table with expected RMSE values
- References section citing the paper


=======================================================================
SECTION 14 — IMPLEMENTATION NOTES & CONSTRAINTS
=======================================================================

14.1 Code Quality:
     - All functions must have Google-style docstrings
     - Type hints on all function signatures
     - No hardcoded paths — use config.yaml for everything
     - Logging with Python logging module (not print statements)

14.2 Reproducibility:
     - Set random seeds everywhere: np.random.seed(42),
       tf.random.set_seed(42), torch.manual_seed(42)
     - Log all hyperparameters used during training

14.3 Error Handling:
     - Graceful fallback to synthetic data if APIs fail
     - Validate input DataFrame schema before processing
     - Meaningful error messages with suggested fixes

14.4 Performance:
     - Use joblib Parallel for training multiple models simultaneously
     - Cache preprocessed data to avoid recomputation
     - Profile memory usage for large datasets

14.5 Paper Fidelity:
     - CatBoost MUST be the final recommended model (per paper)
     - Z-normalization MUST be applied (per Figure 1)
     - 80/20 train-test split MUST be respected (per Figure 1)
     - MSE, MAE, RMSE MUST all be reported (per paper Section 2.1.4)
     - Box plots and scatter plots MUST be generated (per Figure 1)

=======================================================================
BEGIN IMPLEMENTATION. Start with requirements.txt and config.yaml,
then implement each section in order. After each file, confirm
it is complete before moving to the next.
=======================================================================