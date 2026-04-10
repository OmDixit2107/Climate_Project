"""Visualization module for climate change analysis.

Generates publication-quality plots as specified in the paper:
- Time series with trend lines
- Box plots (Figure 1 requirement)
- Scatter plots (Figure 1 requirement)
- Correlation heatmaps
- Feature importance
- Predictions vs actual
- Climate anomaly charts (NASA red/blue style)

Reference: Sindhuja et al., ICRDICCT'25, 2025 — Visualization component
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Consistent color scheme per approach.md
COLORS = {
    "temperature": "#2196F3",    # Blue
    "precipitation": "#4CAF50",  # Green
    "anomaly_warm": "#E53935",   # Red
    "anomaly_cool": "#1565C0",   # Blue
    "co2": "#FF9800",            # Orange
    "sea_level": "#00BCD4",      # Cyan
    "prediction": "#9C27B0",     # Purple
    "actual": "#455A64",         # Dark gray
}

# Publication-quality defaults
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.figsize": (12, 6),
    "figure.facecolor": "white",
})


class ClimateVisualizer:
    """Generates all climate analysis visualizations.

    All plots are saved as high-res PNG (300 dpi) to the figures directory.
    """

    def __init__(self, output_dir: str = "reports/figures"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _save(self, fig: plt.Figure, filename: str) -> str:
        path = self.output_dir / filename
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        logger.info(f"Saved plot: {path}")
        return str(path)

    def plot_time_series(
        self,
        df: pd.DataFrame,
        columns: List[str],
        title: str = "Climate Time Series",
        highlight_extremes: bool = True,
    ) -> str:
        """Multi-line time series with trend lines.

        Args:
            df: DataFrame with datetime index.
            columns: Columns to plot.
            title: Plot title.
            highlight_extremes: Mark extreme values as red dots.

        Returns:
            Path to saved figure.
        """
        fig, ax = plt.subplots(figsize=(14, 6))

        color_list = list(COLORS.values())
        for i, col in enumerate(columns):
            if col not in df.columns:
                continue
            color = color_list[i % len(color_list)]
            ax.plot(df.index, df[col], label=col, color=color, alpha=0.8, linewidth=1)

            # Add trend line
            x_numeric = np.arange(len(df))
            mask = ~np.isnan(df[col].values)
            if mask.sum() > 2:
                z = np.polyfit(x_numeric[mask], df[col].values[mask], 1)
                trend = np.poly1d(z)(x_numeric)
                ax.plot(df.index, trend, "--", color=color, alpha=0.5, linewidth=1.5,
                        label=f"{col} trend")

            # Highlight extremes (>2σ)
            if highlight_extremes:
                mean, std = df[col].mean(), df[col].std()
                extreme_mask = np.abs(df[col] - mean) > 2 * std
                if extreme_mask.sum() > 0:
                    ax.scatter(
                        df.index[extreme_mask], df[col][extreme_mask],
                        color="red", s=20, zorder=5, alpha=0.7, label=f"{col} extremes"
                    )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Date")
        ax.legend(loc="upper left", fontsize=9, ncol=2)
        ax.grid(True, alpha=0.3)
        return self._save(fig, "time_series.png")

    def plot_box_plots(
        self,
        df: pd.DataFrame,
        variables: Optional[List[str]] = None,
    ) -> str:
        """Monthly/seasonal box plots — PAPER REQUIREMENT (Figure 1).

        Args:
            df: DataFrame with 'month' column.
            variables: Variables to plot. Defaults to temperature, precipitation.

        Returns:
            Path to saved figure.
        """
        if variables is None:
            variables = [c for c in ["temperature", "precipitation"] if c in df.columns]

        n_vars = len(variables)
        fig, axes = plt.subplots(1, n_vars, figsize=(7 * n_vars, 6))
        if n_vars == 1:
            axes = [axes]

        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

        for ax, var in zip(axes, variables):
            if "month" not in df.columns:
                df = df.copy()
                df["month"] = df.index.month

            # Color by decade if available
            if "decade" in df.columns:
                palette = sns.color_palette("viridis", n_colors=df["decade"].nunique())
                sns.boxplot(data=df, x="month", y=var, ax=ax, palette="coolwarm",
                            fliersize=2, linewidth=0.8)
            else:
                sns.boxplot(data=df, x="month", y=var, ax=ax, palette="coolwarm",
                            fliersize=2, linewidth=0.8)

            ax.set_xticklabels(month_names, rotation=45)
            ax.set_title(f"Monthly Distribution: {var.title()}", fontweight="bold")
            ax.set_xlabel("Month")
            ax.set_ylabel(var.title())
            ax.grid(True, alpha=0.3, axis="y")

        fig.suptitle("Seasonal Box Plots", fontsize=16, fontweight="bold", y=1.02)
        plt.tight_layout()
        return self._save(fig, "box_plots.png")

    def plot_scatter_plots(
        self,
        df: pd.DataFrame,
        x_col: str = "co2",
        y_col: str = "temperature",
        color_col: Optional[str] = "year",
    ) -> str:
        """Scatter plot with regression line — PAPER REQUIREMENT (Figure 1).

        Args:
            df: Input DataFrame.
            x_col: X-axis variable.
            y_col: Y-axis variable.
            color_col: Column to use for point coloring.

        Returns:
            Path to saved figure.
        """
        fig, ax = plt.subplots(figsize=(10, 7))

        if color_col and color_col in df.columns:
            scatter = ax.scatter(
                df[x_col], df[y_col],
                c=df[color_col], cmap="viridis", alpha=0.6, s=15, edgecolor="white", linewidth=0.3
            )
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label(color_col.title())
        else:
            ax.scatter(df[x_col], df[y_col], alpha=0.5, s=15, color=COLORS["temperature"])

        # Regression line + 95% CI
        mask = ~(np.isnan(df[x_col]) | np.isnan(df[y_col]))
        x_vals = df[x_col].values[mask]
        y_vals = df[y_col].values[mask]

        if len(x_vals) > 2:
            z = np.polyfit(x_vals, y_vals, 1)
            p = np.poly1d(z)
            x_line = np.linspace(x_vals.min(), x_vals.max(), 200)
            y_line = p(x_line)
            ax.plot(x_line, y_line, "r-", linewidth=2, label=f"Trend: y={z[0]:.4f}x + {z[1]:.2f}")

            # 95% CI band
            y_pred = p(x_vals)
            residuals = y_vals - y_pred
            se = np.std(residuals)
            ax.fill_between(x_line, y_line - 1.96 * se, y_line + 1.96 * se,
                            alpha=0.15, color="red", label="95% CI")

        ax.set_xlabel(x_col.title())
        ax.set_ylabel(y_col.title())
        ax.set_title(f"{y_col.title()} vs {x_col.title()}", fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        return self._save(fig, f"scatter_{x_col}_vs_{y_col}.png")

    def plot_correlation_heatmap(self, df: pd.DataFrame) -> str:
        """Correlation heatmap with Pearson r values.

        Args:
            df: DataFrame with numeric columns.

        Returns:
            Path to saved figure.
        """
        numeric_df = df.select_dtypes(include=[np.number])
        # Limit to 20 most important columns to keep readable
        if numeric_df.shape[1] > 20:
            numeric_df = numeric_df.iloc[:, :20]

        corr = numeric_df.corr()
        fig, ax = plt.subplots(figsize=(14, 12))

        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, ax=ax, square=True,
            linewidths=0.5, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 8},
        )
        ax.set_title("Feature Correlation Matrix", fontweight="bold", fontsize=14)
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        return self._save(fig, "correlation_heatmap.png")

    def plot_feature_importance(
        self,
        importances: pd.DataFrame,
        top_n: int = 20,
        model_name: str = "CatBoost",
    ) -> str:
        """Horizontal bar chart of top feature importances.

        Args:
            importances: DataFrame with 'feature' and 'importance' columns.
            top_n: Number of top features to show.
            model_name: Model name for title.

        Returns:
            Path to saved figure.
        """
        top = importances.head(top_n).sort_values("importance", ascending=True)

        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.35)))
        bars = ax.barh(top["feature"], top["importance"], color="#3498db", edgecolor="white")

        ax.set_xlabel("Importance")
        ax.set_title(f"Top {top_n} Feature Importances ({model_name})", fontweight="bold")
        ax.grid(True, alpha=0.3, axis="x")
        plt.tight_layout()
        return self._save(fig, f"feature_importance_{model_name.lower()}.png")

    def plot_predictions_vs_actual(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        dates: Optional[pd.DatetimeIndex] = None,
        model_name: str = "Model",
        metrics: Optional[Dict[str, float]] = None,
    ) -> str:
        """Overlay actual vs predicted time series.

        Args:
            y_true: Actual values.
            y_pred: Predicted values.
            dates: Date index for x-axis.
            model_name: Model name for title.
            metrics: Optional metrics dict to annotate.

        Returns:
            Path to saved figure.
        """
        fig, ax = plt.subplots(figsize=(14, 6))

        x = dates if dates is not None else np.arange(len(y_true))

        ax.plot(x, y_true, label="Actual", color=COLORS["actual"], linewidth=1.5, alpha=0.9)
        ax.plot(x, y_pred, label="Predicted", color=COLORS["prediction"], linewidth=1.5, alpha=0.8)

        # Shade error region
        ax.fill_between(
            x, y_true, y_pred, alpha=0.15, color="red", label="Error"
        )

        # Annotate metrics
        if metrics:
            text = "\n".join([f"{k}: {v:.4f}" for k, v in metrics.items()
                              if k not in ("model",)])
            ax.text(0.02, 0.98, text, transform=ax.transAxes,
                    fontsize=9, verticalalignment="top",
                    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

        ax.set_title(f"{model_name}: Predictions vs Actual", fontweight="bold")
        ax.set_xlabel("Date" if dates is not None else "Sample")
        ax.set_ylabel("Temperature")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
        return self._save(fig, f"pred_vs_actual_{model_name.lower().replace(' ', '_')}.png")

    def plot_climate_anomalies(
        self,
        df: pd.DataFrame,
        temp_col: str = "temperature",
        baseline_period: Tuple[int, int] = (1964, 1993),
    ) -> str:
        """Temperature anomaly bar chart (NASA red/blue style).

        Args:
            df: DataFrame with datetime index and temperature column.
            temp_col: Temperature column name.
            baseline_period: Years for baseline climatological mean.

        Returns:
            Path to saved figure.
        """
        if "year" not in df.columns:
            df = df.copy()
            df["year"] = df.index.year

        # Compute annual means
        annual = df.groupby("year")[temp_col].mean()

        # Baseline mean
        baseline_mask = (annual.index >= baseline_period[0]) & (annual.index <= baseline_period[1])
        baseline_mean = annual[baseline_mask].mean()
        anomalies = annual - baseline_mean

        fig, ax = plt.subplots(figsize=(14, 6))

        colors = [COLORS["anomaly_warm"] if a > 0 else COLORS["anomaly_cool"] for a in anomalies]
        ax.bar(anomalies.index, anomalies.values, color=colors, width=0.8, edgecolor="none")

        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.set_title(
            f"Temperature Anomalies (baseline: {baseline_period[0]}-{baseline_period[1]})",
            fontweight="bold",
        )
        ax.set_xlabel("Year")
        ax.set_ylabel("Temperature Anomaly (°C)")
        ax.grid(True, alpha=0.3, axis="y")
        return self._save(fig, "climate_anomalies.png")

    def plot_model_comparison_bar(
        self,
        comparison_df: pd.DataFrame,
        metric: str = "RMSE",
    ) -> str:
        """Bar chart comparing model performance.

        Args:
            comparison_df: DataFrame from ModelEvaluator.compare_all_models.
            metric: Metric to compare.

        Returns:
            Path to saved figure.
        """
        df = comparison_df.dropna(subset=[metric]).sort_values(metric, ascending=True)

        fig, ax = plt.subplots(figsize=(12, 6))

        colors = ["#27ae60" if i == 0 else "#3498db" for i in range(len(df))]
        bars = ax.bar(df["model"], df[metric], color=colors, edgecolor="white")

        # Add value labels
        for bar, val in zip(bars, df[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=9)

        ax.set_title(f"Model Comparison: {metric}", fontweight="bold")
        ax.set_ylabel(metric)
        ax.set_xlabel("Model")
        plt.xticks(rotation=45, ha="right")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        return self._save(fig, f"model_comparison_{metric.lower()}.png")

    def plot_training_history(
        self,
        history: Dict[str, List[float]],
        model_name: str = "LSTM",
    ) -> str:
        """Plot training/validation loss curves for DL models.

        Args:
            history: Keras history.history dict.
            model_name: Model name for title.

        Returns:
            Path to saved figure.
        """
        fig, ax = plt.subplots(figsize=(10, 5))

        ax.plot(history["loss"], label="Training Loss", color=COLORS["temperature"])
        if "val_loss" in history:
            ax.plot(history["val_loss"], label="Validation Loss", color=COLORS["anomaly_warm"])

        ax.set_title(f"{model_name}: Training & Validation Loss", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        return self._save(fig, f"training_history_{model_name.lower()}.png")

    def generate_all_plots(
        self,
        df: pd.DataFrame,
        comparison_df: Optional[pd.DataFrame] = None,
        predictions: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> List[str]:
        """Generate all standard plots.

        Args:
            df: Full climate dataset.
            comparison_df: Model comparison results.
            predictions: Dict of model_name → (y_true, y_pred).

        Returns:
            List of saved figure paths.
        """
        paths = []

        # Core plots
        ts_cols = [c for c in ["temperature", "co2", "precipitation"] if c in df.columns]
        if ts_cols:
            paths.append(self.plot_time_series(df, ts_cols))

        paths.append(self.plot_box_plots(df))

        if "co2" in df.columns and "temperature" in df.columns:
            paths.append(self.plot_scatter_plots(df, "co2", "temperature"))

        paths.append(self.plot_correlation_heatmap(df))

        if "temperature" in df.columns:
            paths.append(self.plot_climate_anomalies(df))

        if comparison_df is not None:
            paths.append(self.plot_model_comparison_bar(comparison_df))

        if predictions:
            for name, (y_true, y_pred) in predictions.items():
                paths.append(self.plot_predictions_vs_actual(y_true, y_pred, model_name=name))

        logger.info(f"Generated {len(paths)} plots → {self.output_dir}")
        return paths
