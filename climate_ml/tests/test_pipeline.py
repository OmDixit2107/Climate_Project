"""Tests for the full pipeline."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_full_pipeline_runs_without_error(tmp_path):
    """Full pipeline should complete without errors using minimal config."""
    from src.pipeline import ClimatePipeline

    config = {
        "data": {
            "use_real_api": False,
            "n_years_synthetic": 10,
            "target_variable": "temperature",
            "sequence_length": 12,
            "seed": 42,
        },
        "preprocessing": {
            "missing_strategy": "interpolate",
            "noise_removal": "rolling_mean",
            "noise_window": 6,
            "normalize_method": "z_score",
            "train_ratio": 0.80,
        },
        "feature_engineering": {
            "add_temporal": True,
            "add_lags": True,
            "add_climate_indices": True,
            "add_interactions": True,
            "lags": [1, 3, 6],
            "rolling_windows": [3, 6],
        },
        "models": {
            "run_baseline": True,
            "run_catboost": True,
            "run_lstm": False,    # Skip DL for speed in tests
            "run_cnn": False,
            "run_ensemble": False,
            "run_hybrid": True,
            "catboost": {
                "iterations": 100,
                "learning_rate": 0.1,
                "depth": 4,
                "verbose": 0,
            },
        },
        "evaluation": {"metrics": ["mse", "mae", "rmse", "r2"], "cv_splits": 3},
        "output": {
            "figures_dir": str(tmp_path / "figures"),
            "models_dir": str(tmp_path / "models"),
            "reports_dir": str(tmp_path / "reports"),
            "data_raw_dir": str(tmp_path / "raw"),
            "data_processed_dir": str(tmp_path / "processed"),
        },
    }

    pipeline = ClimatePipeline(config)
    results = pipeline.run_full_pipeline()

    assert results is not None, "Pipeline should return results"
    assert len(results) > 0, "Should have at least one model result"
    assert "RMSE" in results.columns, "Results should have RMSE column"


def test_pipeline_saves_artifacts(tmp_path):
    """Pipeline should save model files and results."""
    from src.pipeline import ClimatePipeline

    config = {
        "data": {"use_real_api": False, "n_years_synthetic": 5,
                 "target_variable": "temperature", "sequence_length": 6, "seed": 42},
        "preprocessing": {"missing_strategy": "interpolate", "noise_removal": "rolling_mean",
                           "noise_window": 3, "train_ratio": 0.80},
        "feature_engineering": {"add_temporal": True, "add_lags": True,
                                 "add_climate_indices": False, "add_interactions": False,
                                 "lags": [1, 3], "rolling_windows": [3]},
        "models": {"run_baseline": True, "run_catboost": True, "run_lstm": False,
                   "run_cnn": False, "run_ensemble": False, "run_hybrid": False,
                   "catboost": {"iterations": 50, "verbose": 0, "depth": 3, "learning_rate": 0.1}},
        "evaluation": {"metrics": ["rmse"], "cv_splits": 2},
        "output": {
            "figures_dir": str(tmp_path / "figures"),
            "models_dir": str(tmp_path / "models"),
            "reports_dir": str(tmp_path / "reports"),
            "data_raw_dir": str(tmp_path / "raw"),
            "data_processed_dir": str(tmp_path / "processed"),
        },
    }

    pipeline = ClimatePipeline(config)
    pipeline.run_full_pipeline()

    # Check artifacts exist
    assert (tmp_path / "processed" / "model_comparison.csv").exists(), "Results CSV missing"
    assert (tmp_path / "models").exists(), "Models directory missing"
