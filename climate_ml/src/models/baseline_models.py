"""Baseline ML models for climate change prediction.

Implements the 4 baseline regressors from Figure 1 of the paper:
- Linear Regression (with polynomial features option)
- Random Forest Regressor
- K-Nearest Neighbors Regressor
- Decision Tree Regressor

Reference: Sindhuja et al., ICRDICCT'25, 2025 — Figure 1
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


class BaseClimateModel:
    """Base class for all climate ML models.

    Provides common fit/predict/evaluate/save/load interface.
    """

    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.is_fitted = False

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BaseClimateModel":
        """Train the model.

        Args:
            X_train: Training features.
            y_train: Training target.

        Returns:
            Self for chaining.
        """
        logger.info(f"Training {self.name} on {X_train.shape[0]} samples, {X_train.shape[1]} features")
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        logger.info(f"{self.name} training complete")
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Generate predictions.

        Args:
            X_test: Test features.

        Returns:
            Predicted values array.
        """
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} has not been fitted yet")
        return self.model.predict(X_test)

    def evaluate(
        self, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, float]:
        """Evaluate model on test data.

        Computes MSE, MAE, RMSE, R² as specified in the paper.

        Args:
            X_test: Test features.
            y_test: True target values.

        Returns:
            Dictionary with metric name → value.
        """
        y_pred = self.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        # MAPE (handle zero values)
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
        logger.info(f"{self.name} evaluation: RMSE={rmse:.4f}, R²={r2:.4f}")
        return metrics

    def save_model(self, path: str) -> None:
        """Save model to disk.

        Args:
            path: File path (-  .joblib extension).
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info(f"{self.name} saved to {path}")

    def load_model(self, path: str) -> "BaseClimateModel":
        """Load model from disk.

        Args:
            path: File path to saved model.

        Returns:
            Self for chaining.
        """
        self.model = joblib.load(path)
        self.is_fitted = True
        logger.info(f"{self.name} loaded from {path}")
        return self


class LinearRegressionClimate(BaseClimateModel):
    """Linear Regression model with optional polynomial features.

    Per paper Figure 1: Linear Regression as baseline.
    """

    def __init__(self, polynomial_degree: int = 1):
        """Initialize Linear Regression.

        Args:
            polynomial_degree: Degree of polynomial features (1=linear, 2=quadratic).
        """
        super().__init__(name="LinearRegression")
        if polynomial_degree > 1:
            self.model = Pipeline([
                ("poly", PolynomialFeatures(degree=polynomial_degree, include_bias=False)),
                ("lr", LinearRegression()),
            ])
            self.name = f"LinearRegression(poly={polynomial_degree})"
        else:
            self.model = LinearRegression()


class RandomForestClimate(BaseClimateModel):
    """Random Forest Regressor.

    Per paper Figure 1: Random Regressor.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: Optional[int] = None,
        min_samples_split: int = 5,
        random_state: int = 42,
        n_jobs: int = 1,
    ):
        super().__init__(name="RandomForest")
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def get_feature_importance(
        self, feature_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Extract feature importances.

        Args:
            feature_names: List of feature names.

        Returns:
            DataFrame sorted by importance descending.
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")

        importances = self.model.feature_importances_
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importances))]

        return (
            pd.DataFrame({"feature": feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )


class KNNClimate(BaseClimateModel):
    """K-Nearest Neighbors Regressor with GridSearchCV.

    Per paper Figure 1: K-Nearest Regressor.
    """

    def __init__(self, k_values: Optional[List[int]] = None):
        """Initialize KNN with grid search.

        Args:
            k_values: List of k values to try via GridSearchCV.
        """
        super().__init__(name="KNN")
        self.k_values = k_values or [3, 5, 7, 10, 15]
        self.model = KNeighborsRegressor()  # Placeholder
        self.best_k = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "KNNClimate":
        """Fit KNN with GridSearchCV over k values.

        Args:
            X_train: Training features.
            y_train: Training target.

        Returns:
            Self for chaining.
        """
        n_splits = 3
        min_train_size = len(X_train) // (n_splits + 1)
        valid_k_values = [k for k in self.k_values if k <= max(1, min_train_size)]
        if not valid_k_values:
            valid_k_values = [1]

        logger.info(f"Training KNN with GridSearchCV over k={valid_k_values}")
        grid = GridSearchCV(
            KNeighborsRegressor(),
            param_grid={"n_neighbors": valid_k_values},
            cv=TimeSeriesSplit(n_splits=n_splits),
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        grid.fit(X_train, y_train)
        self.model = grid.best_estimator_
        self.best_k = grid.best_params_["n_neighbors"]
        self.is_fitted = True
        logger.info(f"KNN best k={self.best_k}, CV RMSE={-grid.best_score_:.4f}")
        return self


class DecisionTreeClimate(BaseClimateModel):
    """Decision Tree Regressor with GridSearchCV.

    Per paper Figure 1: Decision Tree Regressor.
    """

    def __init__(
        self,
        max_depths: Optional[List[Optional[int]]] = None,
        random_state: int = 42,
    ):
        """Initialize Decision Tree with grid search over max_depth.

        Args:
            max_depths: List of max_depth values to search.
            random_state: Random seed.
        """
        super().__init__(name="DecisionTree")
        self.max_depths = max_depths or [3, 5, 7, 10, None]
        self.random_state = random_state
        self.model = DecisionTreeRegressor(random_state=random_state)
        self.best_depth = None

    def fit(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> "DecisionTreeClimate":
        """Fit Decision Tree with GridSearchCV over max_depth.

        Args:
            X_train: Training features.
            y_train: Training target.

        Returns:
            Self for chaining.
        """
        logger.info(f"Training DecisionTree with GridSearchCV over depths={self.max_depths}")
        grid = GridSearchCV(
            DecisionTreeRegressor(random_state=self.random_state),
            param_grid={"max_depth": self.max_depths},
            cv=TimeSeriesSplit(n_splits=3),
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        grid.fit(X_train, y_train)
        self.model = grid.best_estimator_
        self.best_depth = grid.best_params_["max_depth"]
        self.is_fitted = True
        logger.info(f"DecisionTree best depth={self.best_depth}, CV RMSE={-grid.best_score_:.4f}")
        return self


# -----------------------------------------------------------------
# Convenience: get all baseline models
# -----------------------------------------------------------------
def get_all_baseline_models(config: Optional[dict] = None) -> Dict[str, BaseClimateModel]:
    """Create instances of all 4 baseline models.

    Args:
        config: Optional config dict with model parameters.

    Returns:
        Dict mapping model name to model instance.
    """
    config = config or {}

    return {
        "LinearRegression": LinearRegressionClimate(polynomial_degree=1),
        "RandomForest": RandomForestClimate(
            n_estimators=config.get("rf_n_estimators", 200),
        ),
        "KNN": KNNClimate(k_values=config.get("knn_k_values", [3, 5, 7, 10, 15])),
        "DecisionTree": DecisionTreeClimate(
            max_depths=config.get("dt_max_depths", [3, 5, 7, 10, None]),
        ),
    }
