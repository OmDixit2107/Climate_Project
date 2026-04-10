"""
Climate Change Prediction & Analysis Dashboard
================================================
Interactive Streamlit dashboard for model comparison, data exploration,
and climate prediction visualization.

Based on: Sindhuja et al., ICRDICCT'25, 2025

Usage:
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ──────────────────────────────────────────────────────────
#  PAGE CONFIG
# ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Climate ML Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────
#  CUSTOM CSS
# ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark premium theme overrides */
    .main { background-color: #0e1117; }
    
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px;
        margin: 8px 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .metric-value {
        font-size: 32px;
        font-weight: 700;
        color: #00d4ff;
    }
    .metric-label {
        font-size: 14px;
        color: #a0aec0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .best-badge {
        background: linear-gradient(135deg, #00b894 0%, #00cec9 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 16px;
    }
    h1 { color: #e2e8f0 !important; }
    h2 { color: #cbd5e0 !important; }
    h3 { color: #a0aec0 !important; }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #0d1b2a 100%);
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────
#  DATA LOADING
# ──────────────────────────────────────────────────────────
@st.cache_data
def load_raw_data():
    """Load raw climate data."""
    path = Path("data/raw/climate_unified.csv")
    if path.exists():
        df = pd.read_csv(path, parse_dates=["date"], index_col="date")
        return df
    return None


@st.cache_data
def load_comparison():
    """Load model comparison results."""
    path = Path("data/processed/model_comparison.csv")
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_processed_data():
    """Load processed (feature-engineered) data."""
    path = Path("data/processed/processed_data.csv")
    if path.exists():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df
    return None


# ──────────────────────────────────────────────────────────
#  SIDEBAR
# ──────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/earth-planet.png", width=80)
    st.title("Climate ML")
    st.caption("Prediction & Analysis System")
    st.divider()

    page = st.radio(
        "Navigation",
        ["📊 Overview", "📈 Data Explorer", "🤖 Model Comparison",
         "🔬 Predictions", "🌡️ Anomalies", "🗺️ GIS Map", "📄 About"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**Paper Reference:**")
    st.markdown("*Sindhuja et al., ICRDICCT'25, 2025*")
    st.markdown("---")
    st.caption("v1.0 | Climate ML System")


# ──────────────────────────────────────────────────────────
#  HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────
def metric_card(label, value, delta=None, color="#00d4ff"):
    """Render a custom metric card."""
    delta_html = ""
    if delta is not None:
        arrow = "↑" if delta > 0 else "↓"
        delta_color = "#48bb78" if delta > 0 else "#fc8181"
        delta_html = f'<div style="color:{delta_color};font-size:14px;">{arrow} {abs(delta):.4f}</div>'
    
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value" style="color:{color};">{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────
#  PAGE: OVERVIEW
# ──────────────────────────────────────────────────────────
if page == "📊 Overview":
    st.title("🌍 Climate Change Prediction Dashboard")
    st.markdown("*Machine Learning-based Climate Analysis — Sindhuja et al., ICRDICCT'25*")
    
    raw_df = load_raw_data()
    comparison_df = load_comparison()

    if raw_df is not None:
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            metric_card("Data Points", f"{len(raw_df):,}")
        with col2:
            metric_card("Features", f"{raw_df.shape[1]}", color="#48bb78")
        with col3:
            years = raw_df.index.year.nunique()
            metric_card("Years Coverage", f"{years}", color="#ed8936")
        with col4:
            if comparison_df is not None:
                metric_card("Models Trained", f"{len(comparison_df)}", color="#9f7aea")

        st.markdown("---")

        # Quick overview charts
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Temperature Trend")
            fig = px.line(
                raw_df.reset_index(), x="date", y="temperature",
                color_discrete_sequence=["#00d4ff"],
                template="plotly_dark",
            )
            fig.update_layout(
                height=350,
                margin=dict(l=20, r=20, t=30, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="", yaxis_title="Temperature (C)",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            st.subheader("CO2 Concentration")
            fig = px.line(
                raw_df.reset_index(), x="date", y="co2",
                color_discrete_sequence=["#ff6b6b"],
                template="plotly_dark",
            )
            fig.update_layout(
                height=350,
                margin=dict(l=20, r=20, t=30, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="", yaxis_title="CO2 (ppm)",
            )
            st.plotly_chart(fig, use_container_width=True)

        # Model leaderboard
        if comparison_df is not None:
            st.subheader("Model Leaderboard")
            # Style the dataframe
            styled_df = comparison_df[["model", "RMSE", "MAE", "R2"]].copy()
            styled_df = styled_df.dropna(subset=["RMSE"])
            styled_df = styled_df.round(4)
            
            best_model = styled_df.iloc[0]["model"]
            
            st.dataframe(
                styled_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "model": st.column_config.TextColumn("Model", width="medium"),
                    "RMSE": st.column_config.NumberColumn("RMSE", format="%.4f"),
                    "MAE": st.column_config.NumberColumn("MAE", format="%.4f"),
                    "R2": st.column_config.NumberColumn("R2", format="%.4f"),
                },
            )
            st.success(f"Best model: **{best_model}**")

    else:
        st.warning("No data found. Run the pipeline first: `python src/pipeline.py`")


# ──────────────────────────────────────────────────────────
#  PAGE: DATA EXPLORER
# ──────────────────────────────────────────────────────────
elif page == "📈 Data Explorer":
    st.title("📈 Climate Data Explorer")

    raw_df = load_raw_data()

    if raw_df is not None:
        tab1, tab2, tab3, tab4 = st.tabs(["Time Series", "Box Plots", "Scatter", "Correlations"])

        with tab1:
            st.subheader("Multi-Variable Time Series")
            numeric_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
            selected = st.multiselect(
                "Select variables:", numeric_cols,
                default=[c for c in ["temperature", "co2", "precipitation"] if c in numeric_cols],
            )
            if selected:
                fig = go.Figure()
                colors = px.colors.qualitative.Set2
                for i, col in enumerate(selected):
                    fig.add_trace(go.Scatter(
                        x=raw_df.index, y=raw_df[col],
                        name=col, mode="lines",
                        line=dict(color=colors[i % len(colors)], width=1.5),
                    ))
                fig.update_layout(
                    template="plotly_dark", height=500,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.subheader("Monthly Box Plots (Paper Requirement)")
            var_choice = st.selectbox(
                "Variable:", ["temperature", "precipitation", "co2"],
            )
            if var_choice in raw_df.columns:
                df_box = raw_df.copy()
                df_box["month"] = df_box.index.month
                month_names = {i: m for i, m in enumerate(
                    ["Jan","Feb","Mar","Apr","May","Jun",
                     "Jul","Aug","Sep","Oct","Nov","Dec"], 1
                )}
                df_box["month_name"] = df_box["month"].map(month_names)
                fig = px.box(
                    df_box, x="month_name", y=var_choice,
                    color="month_name",
                    color_discrete_sequence=px.colors.sequential.RdBu,
                    template="plotly_dark",
                )
                fig.update_layout(
                    height=500, showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(categoryorder="array", 
                               categoryarray=list(month_names.values())),
                )
                st.plotly_chart(fig, use_container_width=True)

        with tab3:
            st.subheader("Scatter Plot with Regression (Paper Requirement)")
            col_a, col_b = st.columns(2)
            with col_a:
                x_var = st.selectbox("X-axis:", numeric_cols, 
                                     index=numeric_cols.index("co2") if "co2" in numeric_cols else 0)
            with col_b:
                y_var = st.selectbox("Y-axis:", numeric_cols,
                                     index=numeric_cols.index("temperature") if "temperature" in numeric_cols else 0)
            
            df_scatter = raw_df.copy()
            df_scatter["year"] = df_scatter.index.year
            fig = px.scatter(
                df_scatter, x=x_var, y=y_var, color="year",
                color_continuous_scale="Viridis",
                trendline="ols",
                template="plotly_dark",
                opacity=0.6,
            )
            fig.update_layout(
                height=600,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab4:
            st.subheader("Correlation Heatmap")
            corr = raw_df.select_dtypes(include=[np.number]).corr()
            fig = px.imshow(
                corr, text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                template="plotly_dark",
            )
            fig.update_layout(
                height=600,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("No data found. Run the pipeline first.")


# ──────────────────────────────────────────────────────────
#  PAGE: MODEL COMPARISON
# ──────────────────────────────────────────────────────────
elif page == "🤖 Model Comparison":
    st.title("🤖 Model Performance Comparison")

    comparison_df = load_comparison()

    if comparison_df is not None:
        # Metric selector
        metric_options = [c for c in ["RMSE", "MAE", "MSE", "R2", "MAPE"] if c in comparison_df.columns]
        selected_metric = st.selectbox("Sort by metric:", metric_options)

        df_viz = comparison_df.dropna(subset=[selected_metric]).sort_values(
            selected_metric, ascending=(selected_metric != "R2")
        )

        # Bar chart
        colors = ["#00b894" if i == 0 else "#74b9ff" for i in range(len(df_viz))]
        fig = go.Figure(go.Bar(
            x=df_viz["model"], y=df_viz[selected_metric],
            marker_color=colors,
            text=df_viz[selected_metric].round(4),
            textposition="outside",
        ))
        fig.update_layout(
            template="plotly_dark", height=500,
            title=f"Model Comparison: {selected_metric}",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_title=selected_metric,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Radar chart
        st.subheader("Multi-Metric Radar Chart")
        radar_metrics = [c for c in ["RMSE", "MAE", "R2"] if c in comparison_df.columns]
        if len(radar_metrics) >= 2:
            top_models = df_viz.head(5)
            fig = go.Figure()
            for _, row in top_models.iterrows():
                values = [row.get(m, 0) for m in radar_metrics]
                # Normalize for radar
                fig.add_trace(go.Scatterpolar(
                    r=values + [values[0]],
                    theta=radar_metrics + [radar_metrics[0]],
                    name=row["model"],
                    fill="toself",
                    opacity=0.6,
                ))
            fig.update_layout(
                template="plotly_dark", height=500,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                polar=dict(bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Full table
        st.subheader("Full Results Table")
        st.dataframe(comparison_df.round(6), use_container_width=True, hide_index=True)

        # Saved figure gallery
        st.subheader("Generated Figures")
        figures_dir = Path("reports/figures")
        if figures_dir.exists():
            fig_files = sorted(figures_dir.glob("*.png"))
            if fig_files:
                cols = st.columns(3)
                for i, fig_path in enumerate(fig_files):
                    with cols[i % 3]:
                        st.image(str(fig_path), caption=fig_path.stem.replace("_", " ").title(),
                                 use_container_width=True)
    else:
        st.warning("No comparison results found. Run the pipeline first.")


# ──────────────────────────────────────────────────────────
#  PAGE: PREDICTIONS
# ──────────────────────────────────────────────────────────
elif page == "🔬 Predictions":
    st.title("🔬 Prediction Analysis")
    
    figures_dir = Path("reports/figures")
    
    if figures_dir.exists():
        # Prediction plots
        pred_files = sorted(figures_dir.glob("pred_vs_actual_*.png"))
        if pred_files:
            model_names = [f.stem.replace("pred_vs_actual_", "").replace("_", " ").title() 
                          for f in pred_files]
            selected_model = st.selectbox("Select Model:", model_names)
            
            idx = model_names.index(selected_model)
            st.image(str(pred_files[idx]), use_container_width=True)

        # Training history
        st.subheader("Deep Learning Training History")
        history_files = sorted(figures_dir.glob("training_history_*.png"))
        if history_files:
            cols = st.columns(len(history_files))
            for i, hf in enumerate(history_files):
                with cols[i]:
                    st.image(str(hf), caption=hf.stem.replace("_", " ").title(),
                             use_container_width=True)

        # Residual analysis
        st.subheader("Residual Analysis")
        residual_files = sorted(figures_dir.glob("residuals_*.png"))
        if residual_files:
            for rf in residual_files:
                st.image(str(rf), use_container_width=True)

        # Feature importance
        st.subheader("Feature Importance")
        importance_files = sorted(figures_dir.glob("feature_importance_*.png"))
        if importance_files:
            for imp_f in importance_files:
                st.image(str(imp_f), use_container_width=True)
    else:
        st.warning("No figures found. Run the pipeline first.")


# ──────────────────────────────────────────────────────────
#  PAGE: ANOMALIES
# ──────────────────────────────────────────────────────────
elif page == "🌡️ Anomalies":
    st.title("🌡️ Climate Anomaly Analysis")

    raw_df = load_raw_data()

    if raw_df is not None and "temperature" in raw_df.columns:
        # Baseline period selection
        col1, col2 = st.columns(2)
        with col1:
            bl_start = st.number_input("Baseline Start Year", 
                                       min_value=int(raw_df.index.year.min()),
                                       max_value=int(raw_df.index.year.max()),
                                       value=1964)
        with col2:
            bl_end = st.number_input("Baseline End Year",
                                     min_value=int(raw_df.index.year.min()),
                                     max_value=int(raw_df.index.year.max()),
                                     value=1993)

        # Compute anomalies
        df_anom = raw_df.copy()
        df_anom["year"] = df_anom.index.year
        annual = df_anom.groupby("year")["temperature"].mean()

        baseline = annual[(annual.index >= bl_start) & (annual.index <= bl_end)]
        baseline_mean = baseline.mean()
        anomalies = annual - baseline_mean

        # Interactive anomaly chart (NASA style)
        colors = ["#e53935" if v > 0 else "#1565c0" for v in anomalies.values]
        fig = go.Figure(go.Bar(
            x=anomalies.index, y=anomalies.values,
            marker_color=colors,
            hovertemplate="Year: %{x}<br>Anomaly: %{y:.2f} C<extra></extra>",
        ))
        fig.add_hline(y=0, line_color="white", line_width=1)
        fig.update_layout(
            template="plotly_dark", height=500,
            title=f"Temperature Anomalies (baseline: {bl_start}-{bl_end})",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_title="Anomaly (C)",
            xaxis_title="Year",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Stats
        col1, col2, col3 = st.columns(3)
        with col1:
            metric_card("Baseline Mean", f"{baseline_mean:.2f} C")
        with col2:
            metric_card("Max Warming", f"+{anomalies.max():.2f} C", color="#e53935")
        with col3:
            recent = anomalies.tail(5).mean()
            metric_card("Recent Trend (5yr)", f"{recent:+.2f} C", 
                        color="#e53935" if recent > 0 else "#1565c0")

        # Warming stripes
        st.subheader("Warming Stripes")
        fig_stripes = go.Figure(go.Heatmap(
            z=[anomalies.values],
            x=anomalies.index,
            colorscale=[[0, "#1565c0"], [0.5, "#ffffff"], [1, "#e53935"]],
            showscale=True,
            colorbar=dict(title="Anomaly (C)"),
        ))
        fig_stripes.update_layout(
            template="plotly_dark", height=200,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(visible=False),
            margin=dict(l=20, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_stripes, use_container_width=True)

    else:
        st.warning("No temperature data found. Run the pipeline first.")


# ──────────────────────────────────────────────────────────
#  PAGE: GIS MAP
# ──────────────────────────────────────────────────────────
elif page == "🗺️ GIS Map":
    st.title("🗺️ Climate GIS Mapping")

    try:
        import folium
        from streamlit_folium import st_folium

        st.markdown("**Global Temperature Anomaly Stations** (synthetic demo)")

        # Generate synthetic station data
        np.random.seed(42)
        n_stations = 50
        stations = pd.DataFrame({
            "lat": np.random.uniform(-60, 70, n_stations),
            "lon": np.random.uniform(-180, 180, n_stations),
            "temp_anomaly": np.random.normal(0.8, 0.5, n_stations),
            "station_name": [f"Station_{i+1}" for i in range(n_stations)],
        })

        # Create map
        m = folium.Map(location=[20, 0], zoom_start=2,
                       tiles="CartoDB dark_matter")

        for _, row in stations.iterrows():
            color = "red" if row["temp_anomaly"] > 0 else "blue"
            radius = abs(row["temp_anomaly"]) * 8

            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=max(3, radius),
                color=color,
                fill=True,
                fill_opacity=0.6,
                popup=f"{row['station_name']}<br>Anomaly: {row['temp_anomaly']:.2f} C",
                tooltip=row["station_name"],
            ).add_to(m)

        st_data = st_folium(m, width=None, height=600)

        # Legend
        st.markdown("""
        **Legend:** 🔴 Warming anomaly | 🔵 Cooling anomaly  
        *Circle size proportional to anomaly magnitude*
        """)

    except ImportError:
        st.error("Install folium: `pip install folium streamlit-folium`")


# ──────────────────────────────────────────────────────────
#  PAGE: ABOUT
# ──────────────────────────────────────────────────────────
elif page == "📄 About":
    st.title("📄 About This System")

    st.markdown("""
    ## Climate Change Prediction & Analysis System

    This system implements the methodology described in:

    > **Sindhuja, E., Begum, M.S., Shanthi, U., Neha, E., Madhurima, Y. (2025).**  
    > *"Climate Change Prediction and Analysis Using Machine Learning."*  
    > Proceedings of ICRDICCT'25, pp. 401-406.

    ### Architecture

    ```
    Data Collection -> Preprocessing -> Feature Engineering -> Model Training
          |                |                    |                    |
          v                v                    v                    v
     Synthetic/API    Z-Normalize          Temporal Lags        11 Models
        Data          + PCA              Climate Indices     (Baseline + DL
                    80/20 Split         Interactions          + Ensemble
                                                             + Hybrid)
                                                                 |
                                                                 v
                                                           Evaluation
                                                           (MSE, MAE,
                                                            RMSE, R2)
    ```

    ### Models Implemented

    | Model | Type | Description |
    |-------|------|-------------|
    | Linear Regression | Baseline | With polynomial features |
    | Random Forest | Baseline | 500 trees, feature importance |
    | KNN | Baseline | GridSearchCV over k values |
    | Decision Tree | Baseline | Depth optimization |
    | **CatBoost** | **Best (Paper)** | **Optuna tuning, SHAP** |
    | LSTM | Deep Learning | Vanilla/Bidirectional/Attention |
    | CNN | Deep Learning | 1D temporal + CNN-LSTM |
    | Ensemble | Advanced | Voting + Stacking |
    | XGBoost | Advanced | Gradient boosted trees |
    | GradientBoosting | Advanced | sklearn GBR |
    | Hybrid AI-Physics | Advanced | Energy balance + ML |

    ### Key Features

    - **Synthetic Data Generation**: Full 60-year climate dataset
    - **Z-Normalization**: Paper requirement (Figure 1)
    - **80/20 Temporal Split**: No data leakage
    - **SHAP Feature Importance**: CatBoost interpretability
    - **Publication-Quality Plots**: 300 DPI, styled outputs
    - **Interactive Dashboard**: This Streamlit app
    - **GIS Mapping**: Folium-based climate maps
    """)

    # System info
    st.subheader("System Information")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"- **Python**: {sys.version.split()[0]}")
        st.markdown(f"- **Streamlit**: {st.__version__}")
        st.markdown(f"- **NumPy**: {np.__version__}")
        st.markdown(f"- **Pandas**: {pd.__version__}")
    with col2:
        try:
            import tensorflow as tf
            st.markdown(f"- **TensorFlow**: {tf.__version__}")
        except ImportError:
            pass
        try:
            import catboost
            st.markdown(f"- **CatBoost**: {catboost.__version__}")
        except ImportError:
            pass
        try:
            import xgboost
            st.markdown(f"- **XGBoost**: {xgboost.__version__}")
        except ImportError:
            pass
