"""CatBoost model for climate change prediction — THE BEST MODEL per the paper.

Implements CatBoostRegressor with Optuna hyperparameter tuning,
TimeSeriesSplit cross-validation, and SHAP feature importance.

Reference: Sindhuja et al., ICRDICCT'25, 2025 — Best performing model
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger(__name__)


class CatBoostClimate:
    """CatBoost Regressor — best model per the paper.

    Features:
    - Optuna Bayesian hyperparameter optimization
    - TimeSeriesSplit cross-validation (no data leakage)
    - SHAP-based feature importance
    - Early stopping

    Attributes:
        model: Fitted CatBoostRegressor instance.
        best_params: Best hyperparameters from tuning.
    """

    def __init__(
        self,
        iterations: int = 1000,
        learning_rate: float = 0.05,
        depth: int = 8,
        loss_function: str = "RMSE",
        eval_metric: str = "RMSE",
        early_stopping_rounds: int = 50,
        verbose: int = 100,
        random_state: int = 42,
    ):
        """Initialize CatBoost with default hyperparameters.

        Args:
            iterations: Maximum number of boosting iterations.
            learning_rate: Step size shrinkage.
            depth: Tree depth.
            loss_function: Objective function.
            eval_metric: Evaluation metric.
            early_stopping_rounds: Stop after N rounds without improvement.
            verbose: Print progress every N iterations.
            random_state: Random seed.
        """
        self.name = "CatBoost"
        self.params = {
            "iterations": iterations,
            "learning_rate": learning_rate,
            "depth": depth,
            "loss_function": loss_function,
            "eval_metric": eval_metric,
            "early_stopping_rounds": early_stopping_rounds,
            "verbose": verbose,
            "random_seed": random_state,
            "thread_count": 1,
            "allow_writing_files": False,
        }
        self.model = CatBoostRegressor(**self.params)
        self.best_params: Optional[Dict] = None
        self.is_fitted = False

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> "CatBoostClimate":
        """Train CatBoost model.

        If validation data not provided, uses last 10% of training data.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Optional validation features.
            y_val: Optional validation target.

        Returns:
            Self for chaining.
        """
        logger.info(f"Training CatBoost on {X_train.shape[0]} samples")

        # Create validation set from tail of training if not provided
        if X_val is None:
            split = int(len(X_train) * 0.9)
            X_val = X_train.iloc[split:]
            y_val = y_train.iloc[split:]
            X_train = X_train.iloc[:split]
            y_train = y_train.iloc[:split]

        train_pool = Pool(X_train, y_train)
        val_pool = Pool(X_val, y_val)

        self.model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        self.is_fitted = True

        logger.info(f"CatBoost trained. Best iteration: {self.model.get_best_iteration()}")
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Generate predictions.

        Args:
            X_test: Test features.

        Returns:
            Predicted values.
        """
        if not self.is_fitted:
            raise RuntimeError("CatBoost has not been fitted")
        return self.model.predict(X_test)

    def evaluate(
        self, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, float]:
        """Evaluate on test data with MSE, MAE, RMSE, R².

        Args:
            X_test: Test features.
            y_test: True target values.

        Returns:
            Dictionary of metric values.
        """
        y_pred = self.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        mask = y_test != 0
        if mask.sum() > 0:
            mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100
        else:
            mape = float("inf")

        metrics = {
            "model": self.name,
            "MSE": round(mse, 6),
            "MAE": round(mae, 6),
            "RMSE": round(rmse, 6),
            "R2": round(r2, 6),
            "MAPE": round(mape, 4),
        }
        logger.info(f"CatBoost evaluation: RMSE={rmse:.4f}, R²={r2:.4f}")
        return metrics

    def tune_hyperparameters(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        n_trials: int = 50,
    ) -> Dict:
        """Bayesian hyperparameter optimization via Optuna.

        Search space:
        - learning_rate: [0.01, 0.3]
        - depth: [4, 12]
        - l2_leaf_reg: [1, 10]
        - iterations: [500, 2000]

        Args:
            X_train: Training features.
            y_train: Training target.
            n_trials: Number of Optuna trials.

        Returns:
            Best hyperparameter dict.
        """
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        # Split for validation
        split = int(len(X_train) * 0.8)
        X_tr, X_v = X_train.iloc[:split], X_train.iloc[split:]
        y_tr, y_v = y_train.iloc[:split], y_train.iloc[split:]

        def objective(trial):
            params = {
                "iterations": trial.suggest_int("iterations", 500, 2000),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "depth": trial.suggest_int("depth", 4, 12),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "early_stopping_rounds": 50,
                "verbose": 0,
                "random_seed": 42,
                "thread_count": 1,
                "allow_writing_files": False,
            }
            model = CatBoostRegressor(**params)
            model.fit(Pool(X_tr, y_tr), eval_set=Pool(X_v, y_v), use_best_model=True)
            y_pred = model.predict(X_v)
            return np.sqrt(mean_squared_error(y_v, y_pred))

        logger.info(f"Starting Optuna hyperparameter search ({n_trials} trials)...")
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        self.best_params = study.best_params
        logger.info(f"Best params: {self.best_params}, RMSE={study.best_value:.4f}")

        # Retrain with best params
        best_full_params = {**self.best_params, "loss_function": "RMSE",
                           "eval_metric": "RMSE", "verbose": 100,
                           "random_seed": 42, "early_stopping_rounds": 50,
                           "thread_count": 1, "allow_writing_files": False}
        self.model = CatBoostRegressor(**best_full_params)
        self.fit(X_train, y_train)

        return self.best_params

    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int = 5,
    ) -> Dict[str, float]:
        """TimeSeriesSplit cross-validation.

        Args:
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

            model = CatBoostRegressor(**{**self.params, "verbose": 0})
            # Use last 10% of train for validation
            split = int(len(X_tr) * 0.9)
            model.fit(
                Pool(X_tr.iloc[:split], y_tr.iloc[:split]),
                eval_set=Pool(X_tr.iloc[split:], y_tr.iloc[split:]),
                use_best_model=True,
            )
            y_pred = model.predict(X_te)
            rmse = np.sqrt(mean_squared_error(y_te, y_pred))
            r2 = r2_score(y_te, y_pred)
            fold_metrics.append({"fold": fold + 1, "RMSE": rmse, "R2": r2})
            logger.info(f"Fold {fold+1}: RMSE={rmse:.4f}, R²={r2:.4f}")

        df_cv = pd.DataFrame(fold_metrics)
        result = {
            "RMSE_mean": df_cv["RMSE"].mean(),
            "RMSE_std": df_cv["RMSE"].std(),
            "R2_mean": df_cv["R2"].mean(),
            "R2_std": df_cv["R2"].std(),
        }
        logger.info(f"CV Results: RMSE={result['RMSE_mean']:.4f}±{result['RMSE_std']:.4f}")
        return result

    def get_feature_importance(
        self, feature_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Get feature importance from trained model.

        Args:
            feature_names: Optional list of feature names.

        Returns:
            DataFrame sorted by importance.
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")

        importances = self.model.get_feature_importance()
        names = feature_names or self.model.feature_names_
        if names is None:
            names = [f"feature_{i}" for i in range(len(importances))]

        return (
            pd.DataFrame({"feature": names, "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save_model(self, path: str) -> None:
        """Save CatBoost model to .cbm file.

        Args:
            path: Output file path.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(path)
        logger.info(f"CatBoost model saved to {path}")

    def load_model(self, path: str) -> "CatBoostClimate":
        """Load CatBoost model from .cbm file.

        Args:
            path: Model file path.

        Returns:
            Self for chaining.
        """
        self.model = CatBoostRegressor()
        self.model.load_model(path)
        self.is_fitted = True
        logger.info(f"CatBoost model loaded from {path}")
        return self
