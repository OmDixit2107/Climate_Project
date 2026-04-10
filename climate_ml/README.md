# 🌍 Climate Change Prediction & Analysis System

**Machine Learning-based Climate Prediction**  
Based on: *"Climate Change Prediction and Analysis Using Machine Learning"* — Sindhuja et al., ICRDICCT'25, 2025

---

## Architecture

```
Climate Dataset → Preprocessing → Z-Normalization → 80/20 Temporal Split
                                       ↓
                            ┌──────────────────────┐
                            │   Building Models     │
                            ├──────────────────────┤
                            │ • Linear Regression   │
                            │ • Random Forest       │
                            │ • K-Nearest Neighbors  │
                            │ • Decision Tree       │
                            │ • CatBoost (Best ★)   │
                            │ • LSTM (Deep Learning) │
                            │ • CNN (Spatial)        │
                            │ • Ensemble (Stacking)  │
                            │ • Hybrid AI-Physics    │
                            └──────────┬───────────┘
                                       ↓
                            Model Evaluation (MSE, MAE, RMSE, R²)
                                       ↓
                            Visualization (Box Plots, Scatter Plots)
                                       ↓
                            Best Model: CatBoost Regressor ★
```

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

### Run Dashboard (after pipeline)

```bash
streamlit run dashboard/app.py
```

### Run Tests

```bash
pytest tests/ -v
```

## Project Structure

```
climate_ml/
├── config.yaml                  # All hyperparameters and settings
├── requirements.txt             # Dependencies
├── src/
│   ├── data_collection.py       # Synthetic + API data collection
│   ├── preprocessing.py         # Z-normalization, PCA, temporal split
│   ├── feature_engineering.py   # Temporal, lag, climate indices
│   ├── evaluation.py            # MSE/MAE/RMSE/R², comparison, reports
│   ├── visualization.py         # Publication-quality plots
│   ├── pipeline.py              # End-to-end orchestrator
│   └── models/
│       ├── baseline_models.py   # Linear, RF, KNN, Decision Tree
│       ├── catboost_model.py    # CatBoost (best model per paper)
│       ├── lstm_model.py        # Vanilla/Bidirectional/Attention LSTM
│       ├── cnn_model.py         # 1D CNN + CNN-LSTM hybrid
│       ├── ensemble_model.py    # Voting, Stacking, XGBoost, GB
│       └── hybrid_ai_physics.py # Energy balance + ML residual
├── dashboard/
│   ├── app.py                   # Streamlit interactive dashboard
│   └── gis_mapping.py           # Folium GIS maps
├── tests/
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_pipeline.py
├── data/raw/                    # Generated/downloaded raw data
├── data/processed/              # Cleaned data + saved models
└── reports/figures/             # All generated plots (300 dpi PNG)
```

## Models

| Model | Type | Key Feature |
|-------|------|-------------|
| Linear Regression | Baseline | Polynomial features option |
| Random Forest | Baseline | Feature importance extraction |
| KNN | Baseline | GridSearchCV over k values |
| Decision Tree | Baseline | Depth optimization |
| **CatBoost** ★ | **Best** | **Optuna tuning, SHAP importance** |
| LSTM | Deep Learning | Vanilla/Bidirectional/Attention |
| CNN | Deep Learning | 1D temporal + CNN-LSTM hybrid |
| Ensemble | Advanced | Voting + Stacking + XGBoost |
| Hybrid AI-Physics | Advanced | Energy balance + ML correction |

## Paper Fidelity

✅ Z-normalization applied (Figure 1)  
✅ 80/20 temporal train-test split (Figure 1)  
✅ MSE, MAE, RMSE reported (Section 2.1.4)  
✅ Box plots generated (Figure 1)  
✅ Scatter plots generated (Figure 1)  
✅ CatBoost identified as best model  

## References

Sindhuja, E., Begum, M.S., Shanthi, U., Neha, E., Madhurima, Y. (2025).
*"Climate Change Prediction and Analysis Using Machine Learning."*
Proceedings of ICRDICCT'25, pp. 401-406. DOI: 10.5220/0013899100004919
