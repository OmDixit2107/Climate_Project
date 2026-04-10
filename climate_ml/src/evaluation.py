"""Model evaluation module for climate change prediction.

Computes MSE, MAE, RMSE, R², MAPE, and skill scores.
Provides comparison tables, residual analysis, and CV reports.

Reference: Sindhuja et al., ICRDICCT'25, 2025 — Section 2.1.4
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluates and compares climate prediction models.

    Provides:
    - Standard metrics (MSE, MAE, RMSE, R², MAPE)
    - Cross-model comparison tables
    - Residual analysis
    - TimeSeriesSplit cross-validation
    - HTML evaluation report generation
    """

    def __init__(self, output_dir: str = "reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        baseline_pred: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute all evaluation metrics.

        Paper specifies: MSE, MAE, RMSE, R².
        We also add MAPE and Skill Score.

        Args:
            y_true: Ground truth values.
            y_pred: Predicted values.
            baseline_pred: Optional climatological baseline for skill score.

        Returns:
            Dictionary of metric values.
        """
        y_true = np.asarray(y_true).flatten()
        y_pred = np.asarray(y_pred).flatten()

        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)

        # MAPE
        mask = y_true != 0
        if mask.sum() > 0:
            mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        else:
            mape = float("inf")

        metrics = {
            "MSE": round(mse, 6),
            "MAE": round(mae, 6),
            "RMSE": round(rmse, 6),
            "R2": round(r2, 6),
            "MAPE": round(mape, 4),
        }

        # Skill Score vs climatological baseline
        if baseline_pred is not None:
            mse_baseline = mean_squared_error(y_true, baseline_pred)
            skill = 1 - mse / mse_baseline if mse_baseline > 0 else 0.0
            metrics["SkillScore"] = round(skill, 4)

        return metrics

    def compare_all_models(
        self,
        models_dict: Dict[str, Any],
        X_test: pd.DataFrame,
        y_test: pd.Series,
        is_sequence_model: Optional[Dict[str, bool]] = None,
        X_test_seq: Optional[np.ndarray] = None,
        y_test_seq: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Compare all models side-by-side.

        Args:
            models_dict: Dict of model_name → model instance.
            X_test: Tabular test features.
            y_test: Test target.
            is_sequence_model: Dict marking which models need sequence input.
            X_test_seq: Sequence test features for LSTM/CNN.
            y_test_seq: Sequence test targets for LSTM/CNN.

        Returns:
            DataFrame sorted by RMSE ascending (best first).
        """
        if is_sequence_model is None:
            is_sequence_model = {}

        results = []
        for name, model in models_dict.items():
            try:
                if is_sequence_model.get(name, False) and X_test_seq is not None:
                    metrics = model.evaluate(X_test_seq, y_test_seq)
                else:
                    metrics = model.evaluate(X_test, y_test)
                metrics["model"] = name
                results.append(metrics)
            except Exception as e:
                logger.error(f"Failed to evaluate {name}: {e}")
                results.append({"model": name, "MSE": None, "RMSE": None,
                                "MAE": None, "R2": None, "error": str(e)})

        df = pd.DataFrame(results)
        if "RMSE" in df.columns:
            df = df.sort_values("RMSE", ascending=True, na_position="last")

        # Identify best model
        best = df.iloc[0]
        logger.info(f"\n{'='*60}")
        logger.info(f"MODEL COMPARISON (sorted by RMSE):")
        logger.info(f"{'='*60}")
        logger.info(f"\n{df.to_string(index=False)}")
        logger.info(f"\n🏆 Best model: {best['model']} (RMSE={best.get('RMSE', 'N/A')})")

        return df.reset_index(drop=True)

    def residual_analysis(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        save_plots: bool = True,
    ) -> Dict[str, Any]:
        """Perform residual analysis.

        Generates residual plots and statistical tests.

        Args:
            y_true: True values.
            y_pred: Predicted values.
            model_name: Name of the model.
            save_plots: Whether to save residual plots.

        Returns:
            Dict with residual statistics and test results.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy import stats

        residuals = np.asarray(y_true).flatten() - np.asarray(y_pred).flatten()

        analysis = {
            "mean_residual": float(np.mean(residuals)),
            "std_residual": float(np.std(residuals)),
            "skewness": float(stats.skew(residuals)),
            "kurtosis": float(stats.kurtosis(residuals)),
        }

        # Normality test
        if len(residuals) >= 8:
            stat, p_val = stats.shapiro(residuals[:5000])  # Shapiro max 5000
            analysis["shapiro_stat"] = float(stat)
            analysis["shapiro_p"] = float(p_val)

        if save_plots:
            fig_dir = self.output_dir / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)

            fig, axes = plt.subplots(1, 3, figsize=(18, 5))

            # 1. Residuals vs fitted
            axes[0].scatter(y_pred, residuals, alpha=0.5, s=10, color="steelblue")
            axes[0].axhline(y=0, color="red", linestyle="--")
            axes[0].set_xlabel("Fitted Values")
            axes[0].set_ylabel("Residuals")
            axes[0].set_title(f"{model_name}: Residuals vs Fitted")

            # 2. Histogram
            axes[1].hist(residuals, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
            axes[1].axvline(x=0, color="red", linestyle="--")
            axes[1].set_xlabel("Residual Value")
            axes[1].set_ylabel("Frequency")
            axes[1].set_title(f"{model_name}: Residual Distribution")

            # 3. Q-Q plot
            stats.probplot(residuals, dist="norm", plot=axes[2])
            axes[2].set_title(f"{model_name}: Q-Q Plot")

            plt.tight_layout()
            path = fig_dir / f"residuals_{model_name.lower().replace(' ', '_')}.png"
            plt.savefig(path, dpi=300, bbox_inches="tight")
            plt.close()
            logger.info(f"Residual plots saved to {path}")

        return analysis

    def cross_validation_report(
        self,
        model_class: Any,
        model_kwargs: Dict,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int = 5,
    ) -> Dict[str, float]:
        """TimeSeriesSplit cross-validation report.

        Args:
            model_class: Model class to instantiate per fold.
            model_kwargs: Kwargs for model constructor.
            X: Full feature set.
            y: Full target.
            n_splits: Number of CV folds.

        Returns:
            Dict with mean ± std for each metric.
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_metrics = []

        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

            model = model_class(**model_kwargs)
            model.fit(X_tr, y_tr)
            metrics = model.evaluate(X_te, y_te)
            metrics["fold"] = fold + 1
            fold_metrics.append(metrics)

        df_cv = pd.DataFrame(fold_metrics)
        result = {}
        for col in ["MSE", "MAE", "RMSE", "R2"]:
            if col in df_cv.columns:
                result[f"{col}_mean"] = round(df_cv[col].mean(), 6)
                result[f"{col}_std"] = round(df_cv[col].std(), 6)

        logger.info(f"CV Report ({n_splits} folds): RMSE={result.get('RMSE_mean', 'N/A')}±{result.get('RMSE_std', 'N/A')}")
        return result

    def generate_evaluation_report(
        self,
        comparison_df: pd.DataFrame,
        output_path: Optional[str] = None,
    ) -> str:
        """Generate HTML evaluation report.

        Args:
            comparison_df: Model comparison DataFrame.
            output_path: Output HTML file path.

        Returns:
            Path to generated report.
        """
        if output_path is None:
            output_path = str(self.output_dir / "evaluation_report.html")

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        best_model = comparison_df.iloc[0]["model"] if len(comparison_df) > 0 else "N/A"

        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Climate ML Evaluation Report</title>
    <style>
        body {{ font-family: 'Segoe UI', sans-serif; margin: 40px; background: #f7f7f7; }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; background: white;
                 box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
        th {{ background: #3498db; color: white; padding: 12px; text-align: left; }}
        td {{ padding: 10px; border-bottom: 1px solid #eee; }}
        tr:hover {{ background: #f5f5f5; }}
        .best {{ background: #d5f5e3 !important; font-weight: bold; }}
        .metric-card {{ display: inline-block; background: white; padding: 20px;
                       margin: 10px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                       min-width: 150px; text-align: center; }}
        .metric-value {{ font-size: 24px; font-weight: bold; color: #2c3e50; }}
        .metric-label {{ color: #7f8c8d; margin-top: 5px; }}
        .badge {{ background: #27ae60; color: white; padding: 4px 12px;
                  border-radius: 12px; font-size: 14px; }}
    </style>
</head>
<body>
    <h1>🌍 Climate Change Prediction — Model Evaluation Report</h1>
    <p><em>Based on: Sindhuja et al., ICRDICCT'25, 2025</em></p>

    <h2>🏆 Best Model: <span class="badge">{best_model}</span></h2>

    <h2>Model Comparison</h2>
    {comparison_df.to_html(index=False, classes='comparison', float_format='%.6f')}

    <h2>Methodology</h2>
    <ul>
        <li><strong>Preprocessing:</strong> Z-normalization (paper requirement)</li>
        <li><strong>Split:</strong> 80/20 temporal (no data leakage)</li>
        <li><strong>Metrics:</strong> MSE, MAE, RMSE, R² (paper Section 2.1.4)</li>
    </ul>

    <h2>Reference</h2>
    <p>Sindhuja, E., Begum, M.S., Shanthi, U., Neha, E., Madhurima, Y. (2025).
    "Climate Change Prediction and Analysis Using Machine Learning."
    ICRDICCT'25.</p>
</body>
</html>"""

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)

        logger.info(f"Evaluation report saved to {output_path}")
        return output_path
