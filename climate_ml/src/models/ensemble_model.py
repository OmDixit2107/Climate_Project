"""Ensemble models for climate change prediction.

Implements:
- VotingEnsemble: Average of RF + CatBoost + XGBoost
- StackingEnsemble: Base models + Ridge meta-learner
- GradientBoosting and XGBoost wrappers

Reference: Sindhuja et al., ICRDICCT'25, 2025 — Ensemble Learning
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger(__name__)


class VotingEnsemble:
    """Simple averaging ensemble of RF + CatBoost + XGBoost."""

    def __init__(self, random_state: int = 42):
        from sklearn.ensemble import RandomForestRegressor
        from catboost import CatBoostRegressor
        from xgboost import XGBRegressor

        self.name = "VotingEnsemble"
        self.models = {
            "RF": RandomForestRegressor(
                n_estimators=200, random_state=random_state, n_jobs=1
            ),
            "CatBoost": CatBoostRegressor(
                iterations=500, learning_rate=0.05, depth=6,
                verbose=0, random_seed=random_state, thread_count=1,
                allow_writing_files=False,
            ),
            "XGBoost": XGBRegressor(
                n_estimators=500, learning_rate=0.05, max_depth=6,
                random_state=random_state, verbosity=0, n_jobs=1,
            ),
        }
        self.is_fitted = False

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "VotingEnsemble":
        logger.info(f"Training VotingEnsemble ({list(self.models.keys())})")
        for name, model in self.models.items():
            logger.info(f"  Training {name}...")
            model.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        predictions = np.column_stack([
            m.predict(X_test) for m in self.models.values()
        ])
        return predictions.mean(axis=1)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        y_pred = self.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        return {
            "model": self.name,
            "MSE": round(mse, 6),
            "MAE": round(mean_absolute_error(y_test, y_pred), 6),
            "RMSE": round(np.sqrt(mse), 6),
            "R2": round(r2_score(y_test, y_pred), 6),
        }

    def save_model(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, path)

    def load_model(self, path: str) -> "VotingEnsemble":
        self.models = joblib.load(path)
        self.is_fitted = True
        return self


class StackingEnsemble:
    """Stacking ensemble with Ridge meta-learner.

    Base models: [RandomForest, XGBoost, LightGBM, CatBoost]
    Meta-learner: Ridge Regression on out-of-fold predictions.
    """

    def __init__(self, n_splits: int = 5, random_state: int = 42):
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import Ridge
        from catboost import CatBoostRegressor
        from xgboost import XGBRegressor
        from lightgbm import LGBMRegressor

        self.name = "StackingEnsemble"
        self.n_splits = n_splits
        self.base_models = {
            "RF": RandomForestRegressor(
                n_estimators=200, random_state=random_state, n_jobs=1
            ),
            "XGBoost": XGBRegressor(
                n_estimators=500, learning_rate=0.05, max_depth=6,
                random_state=random_state, verbosity=0, n_jobs=1,
            ),
            "LightGBM": LGBMRegressor(
                n_estimators=500, learning_rate=0.05, max_depth=6,
                random_state=random_state, verbose=-1, n_jobs=1,
            ),
            "CatBoost": CatBoostRegressor(
                iterations=500, learning_rate=0.05, depth=6,
                verbose=0, random_seed=random_state, thread_count=1,
                allow_writing_files=False,
            ),
        }
        self.meta_learner = Ridge(alpha=1.0)
        self.fitted_base_models = {}
        self.is_fitted = False

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "StackingEnsemble":
        """Fit stacking ensemble using TimeSeriesSplit for OOF predictions."""
        logger.info("Training StackingEnsemble...")
        tscv = TimeSeriesSplit(n_splits=self.n_splits)

        # Generate out-of-fold predictions for meta-learner training
        oof_preds = np.zeros((len(X_train), len(self.base_models)))

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr = y_train.iloc[train_idx]

            for i, (name, model) in enumerate(self.base_models.items()):
                import copy
                fold_model = copy.deepcopy(model)
                fold_model.fit(X_tr, y_tr)
                oof_preds[val_idx, i] = fold_model.predict(X_val)

        # Train base models on full training data
        for name, model in self.base_models.items():
            logger.info(f"  Training base: {name}")
            model.fit(X_train, y_train)
            self.fitted_base_models[name] = model

        # Train meta-learner on OOF predictions (non-zero rows only)
        mask = np.any(oof_preds != 0, axis=1)
        self.meta_learner.fit(oof_preds[mask], y_train.values[mask])

        self.is_fitted = True
        logger.info("StackingEnsemble training complete")
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        base_preds = np.column_stack([
            m.predict(X_test) for m in self.fitted_base_models.values()
        ])
        return self.meta_learner.predict(base_preds)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        y_pred = self.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        return {
            "model": self.name,
            "MSE": round(mse, 6),
            "MAE": round(mean_absolute_error(y_test, y_pred), 6),
            "RMSE": round(np.sqrt(mse), 6),
            "R2": round(r2_score(y_test, y_pred), 6),
        }

    def save_model(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"base": self.fitted_base_models, "meta": self.meta_learner}, path)

    def load_model(self, path: str) -> "StackingEnsemble":
        data = joblib.load(path)
        self.fitted_base_models = data["base"]
        self.meta_learner = data["meta"]
        self.is_fitted = True
        return self


class XGBoostClimate:
    """XGBoost regressor with early stopping."""

    def __init__(self, random_state: int = 42):
        from xgboost import XGBRegressor

        self.name = "XGBoost"
        self.model = XGBRegressor(
            n_estimators=1000, learning_rate=0.05, max_depth=6,
            early_stopping_rounds=50, random_state=random_state,
            verbosity=0, n_jobs=1,
        )
        self.is_fitted = False

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "XGBoostClimate":
        split = int(len(X_train) * 0.9)
        X_tr, X_val = X_train.iloc[:split], X_train.iloc[split:]
        y_tr, y_val = y_train.iloc[:split], y_train.iloc[split:]

        self.model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X_test)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        y_pred = self.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        return {
            "model": self.name,
            "MSE": round(mse, 6),
            "MAE": round(mean_absolute_error(y_test, y_pred), 6),
            "RMSE": round(np.sqrt(mse), 6),
            "R2": round(r2_score(y_test, y_pred), 6),
        }

    def save_model(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    def load_model(self, path: str) -> "XGBoostClimate":
        self.model = joblib.load(path)
        self.is_fitted = True
        return self


class GradientBoostingClimate:
    """Scikit-learn GradientBoostingRegressor wrapper."""

    def __init__(self, random_state: int = 42):
        from sklearn.ensemble import GradientBoostingRegressor

        self.name = "GradientBoosting"
        self.model = GradientBoostingRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=5,
            random_state=random_state,
        )
        self.is_fitted = False

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "GradientBoostingClimate":
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X_test)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        y_pred = self.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        return {
            "model": self.name,
            "MSE": round(mse, 6),
            "MAE": round(mean_absolute_error(y_test, y_pred), 6),
            "RMSE": round(np.sqrt(mse), 6),
            "R2": round(r2_score(y_test, y_pred), 6),
        }

    def save_model(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    def load_model(self, path: str) -> "GradientBoostingClimate":
        self.model = joblib.load(path)
        self.is_fitted = True
        return self
