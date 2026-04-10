"""Tests for preprocessing module."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import ClimatePreprocessor
from src.data_collection import DataCollector


@pytest.fixture
def sample_data():
    collector = DataCollector(seed=42, data_dir="data/raw")
    return collector.load_or_generate(n_years=10)


@pytest.fixture
def preprocessor(tmp_path):
    return ClimatePreprocessor(output_dir=str(tmp_path / "processed"))


def test_z_normalize_mean_zero(sample_data, preprocessor):
    """Z-normalized data should have approximately zero mean."""
    df_norm, _ = preprocessor.z_normalize(sample_data)
    numeric = df_norm.select_dtypes(include=[np.number])
    means = numeric.mean().abs()
    assert (means < 1e-6).all(), f"Means not near zero: {means[means >= 1e-6]}"


def test_z_normalize_std_one(sample_data, preprocessor):
    """Z-normalized data should have approximately unit std."""
    df_norm, _ = preprocessor.z_normalize(sample_data)
    numeric = df_norm.select_dtypes(include=[np.number])
    stds = numeric.std()
    assert ((stds - 1.0).abs() < 1e-6).all(), f"Stds not near 1: {stds}"


def test_no_data_leakage_in_split(sample_data, preprocessor):
    """Test set dates must be after all train set dates."""
    X_train, X_test, y_train, y_test = preprocessor.train_test_split_temporal(
        sample_data, target_col="temperature"
    )
    assert X_train.index[-1] < X_test.index[0], "Data leakage: test before train end"


def test_sequence_creation_shape(sample_data, preprocessor):
    """Verify sequence array shapes are correct."""
    seq_len = 12
    X, y = preprocessor.create_sequences(sample_data, sequence_length=seq_len)
    n_features = len([c for c in sample_data.columns if c != "temperature"])
    assert X.shape[1] == seq_len, f"X seq_len should be {seq_len}, got {X.shape[1]}"
    assert X.shape[2] == n_features, f"X features should be {n_features}, got {X.shape[2]}"
    assert len(X) == len(y), "X and y must have same number of samples"


def test_missing_value_handling(preprocessor):
    """Missing values should be filled after handling."""
    dates = pd.date_range("2020-01-01", periods=24, freq="MS")
    df = pd.DataFrame({
        "temperature": np.random.randn(24),
        "co2": np.random.randn(24),
    }, index=dates)
    # Introduce missing values
    df.loc[df.index[5], "temperature"] = np.nan
    df.loc[df.index[10], "co2"] = np.nan

    df_clean, report = preprocessor.handle_missing_values(df)
    assert df_clean.isna().sum().sum() == 0, "Missing values remain after handling"
