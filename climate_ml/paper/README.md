# IEEE Paper: Climate Change Prediction Using ML

## Structure

```
paper/
├── main.tex                    # Complete IEEE-format LaTeX paper
├── generate_arch_diagram.py    # Script to regenerate architecture figure
├── README.md                   # This file
└── figures/                    # All figures (auto-copied from reports/)
    ├── pipeline_arch.png       # System architecture diagram
    ├── time_series.png         # Climate time series plot
    ├── correlation_heatmap.png # Feature correlation matrix
    ├── model_comparison_rmse.png
    ├── feature_importance_catboost.png
    ├── climate_anomalies.png
    ├── pred_vs_actual_*.png    # Prediction plots (3 models)
    ├── training_history_*.png  # DL training curves (2 models)
    ├── box_plots.png
    ├── residuals_linearregression.png
    └── scatter_co2_vs_temperature.png
```

## How to Compile

### Option 1: Overleaf (Easiest)
1. Go to [overleaf.com](https://www.overleaf.com)
2. Create a **New Project** → **Upload Project**
3. Zip the entire `paper/` folder and upload it
4. Click **Recompile** — the PDF will be generated

### Option 2: Local (MiKTeX on Windows)
1. Install MiKTeX from [miktex.org](https://miktex.org/download)
2. Open PowerShell in this directory and run:
```powershell
cd paper
pdflatex main.tex
pdflatex main.tex  # Run twice for references
```

### Option 3: Local (TeX Live)
```bash
cd paper
latexmk -pdf main.tex
```

## Regenerate Architecture Diagram

```bash
python generate_arch_diagram.py
```

## Paper Contents

| Section | Description |
|---------|-------------|
| I. Introduction | Problem statement, contributions |
| II. Related Work | ML for climate, gradient boosting, LSTM, physics-informed ML |
| III. Methodology | Data pipeline, preprocessing, 72 features, 11 models |
| IV. Results | Performance table, model comparisons, feature importance |
| V. Discussion | Physics-ML advantages, ensemble limitations, DL data needs |
| VI. Conclusion | Summary, future work directions |

## Figures Included

- **Fig. 1**: Pipeline architecture (auto-generated)
- **Fig. 2**: Climate time series (1964–2023)
- **Fig. 3**: Feature correlation heatmap
- **Fig. 4**: RMSE model comparison bar chart
- **Fig. 5**: LSTM training/validation loss curves
- **Fig. 6**: Hybrid AI-Physics predictions vs actual
- **Fig. 7**: CatBoost feature importance (top 20)
- **Fig. 8**: Temperature anomaly bar chart
- **Fig. 9**: Monthly box plots (seasonal distribution)
