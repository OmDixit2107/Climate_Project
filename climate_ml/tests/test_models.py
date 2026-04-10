"""Tests for ML models."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_collection import DataCollector
from src.preprocessing import ClimatePreprocessor
from src.feature_engineering import ClimateFeatureEngineer


@pytest.fixture
def prepared_data():
    """Prepare train/test data for model testing."""
    collector = DataCollector(seed=42, data_dir="data/raw")
    df = collector.load_or_generate(n_years=10)

    fe = ClimateFeatureEngineer()
    df = fe.engineer_all_features(df, target_col="temperature")

    pp = ClimatePreprocessor(output_dir="data/processed")
    # Drop non-numeric
    df = df.select_dtypes(include=[np.number])
    df_norm, _ = pp.z_normalize(df)

    X_train, X_test, y_train, y_test = pp.train_test_split_temporal(
        df_norm, target_col="temperature"
    )
    return X_train, X_test, y_train, y_test


def test_all_baseline_models_fit_predict(prepared_data):
    """All 4 baseline models should fit and predict."""
    X_train, X_test, y_train, y_test = prepared_data
    from src.models.baseline_models import get_all_baseline_models

    models = get_all_baseline_models()
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        assert len(y_pred) == len(y_test), f"{name}: prediction length mismatch"
        assert not np.any(np.isnan(y_pred)), f"{name}: NaN in predictions"


def test_catboost_beats_linear_rmse(prepared_data):
    """CatBoost should achieve lower RMSE than Linear Regression."""
    X_train, X_test, y_train, y_test = prepared_data

    from src.models.baseline_models import LinearRegressionClimate
    from src.models.catboost_model import CatBoostClimate

    lr = LinearRegressionClimate()
    lr.fit(X_train, y_train)
    lr_metrics = lr.evaluate(X_test, y_test)

    cb = CatBoostClimate(iterations=200, verbose=0)
    cb.fit(X_train, y_train)
    cb_metrics = cb.evaluate(X_test, y_test)

    assert cb_metrics["RMSE"] <= lr_metrics["RMSE"], (
        f"CatBoost RMSE ({cb_metrics['RMSE']}) should beat Linear ({lr_metrics['RMSE']})"
    )


def test_metrics_computation():
    """Metrics computation should return correct values."""
    from src.evaluation import ModelEvaluator

    evaluator = ModelEvaluator(output_dir="reports")
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.0, 2.9, 4.1, 5.0])

    metrics = evaluator.compute_metrics(y_true, y_pred)
    assert "MSE" in metrics
    assert "MAE" in metrics
    assert "RMSE" in metrics
    assert "R2" in metrics
    assert metrics["R2"] > 0.95, "R² should be high for near-perfect predictions"
