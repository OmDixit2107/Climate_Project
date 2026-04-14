"""End-to-end pipeline runner for climate change prediction system.

Orchestrates: Data Collection → Preprocessing → Feature Engineering →
Model Training → Evaluation → Visualization → Save Artifacts.

Usage:
    python src/pipeline.py --config config.yaml
    python src/pipeline.py  # uses default config

Reference: Sindhuja et al., ICRDICCT'25, 2025
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import yaml

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_collection import DataCollector
from src.real_data_sources import RealDataFetchError
from src.preprocessing import ClimatePreprocessor
from src.feature_engineering import ClimateFeatureEngineer
from src.evaluation import ModelEvaluator
from src.visualization import ClimateVisualizer

logger = logging.getLogger(__name__)


class ClimatePipeline:
    """End-to-end climate change prediction pipeline.

    Steps:
    1. Data Collection (synthetic or API)
    2. Preprocessing (missing values, noise, Z-normalize, PCA)
    3. Feature Engineering (temporal, lag, climate indices, interactions)
    4. Model Training (baselines, CatBoost, LSTM, CNN, ensemble, hybrid)
    5. Evaluation (compare all models, residual analysis, CV)
    6. Visualization (all plots from the paper)
    7. Save artifacts
    """

    def __init__(self, config: Dict):
        """Initialize pipeline with configuration.

        Args:
            config: Configuration dictionary (from config.yaml).
        """
        self.config = config
        self.data_config = config.get("data", {})
        self.preproc_config = config.get("preprocessing", {})
        self.feat_config = config.get("feature_engineering", {})
        self.model_config = config.get("models", {})
        self.eval_config = config.get("evaluation", {})
        self.output_config = config.get("output", {})

        # Set random seeds for reproducibility
        seed = self.data_config.get("seed", 42)
        np.random.seed(seed)
        try:
            import tensorflow as tf
            tf.random.set_seed(seed)
        except ImportError:
            pass

        # Components
        self.collector = DataCollector(
            seed=seed,
            data_dir=self.output_config.get("data_raw_dir", "data/raw"),
        )
        self.preprocessor = ClimatePreprocessor(
            output_dir=self.output_config.get("data_processed_dir", "data/processed"),
        )
        self.feature_engineer = ClimateFeatureEngineer()
        self.evaluator = ModelEvaluator(
            output_dir=self.output_config.get("reports_dir", "reports"),
        )
        self.visualizer = ClimateVisualizer(
            output_dir=self.output_config.get("figures_dir", "reports/figures"),
        )

        # Storage
        self.raw_data: Optional[pd.DataFrame] = None
        self.processed_data: Optional[pd.DataFrame] = None
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self.models: Dict[str, Any] = {}
        self.results: Optional[pd.DataFrame] = None

    def _drop_contemporaneous_target_features(
        self,
        df: pd.DataFrame,
        target: str,
    ) -> pd.DataFrame:
        """Remove same-timestep features that directly encode the target.

        For forward forecasting we keep lagged target features, but drop
        contemporaneous variables and engineered columns that are direct
        functions of the current target value.
        """
        drop_cols = set()

        # Generic target-derived columns: keep explicit lag features only.
        for col in df.columns:
            if col.startswith(f"{target}_") and "_lag" not in col:
                drop_cols.add(col)

        if target == "temperature":
            drop_cols.update(
                {
                    "tmax",
                    "tmin",
                    "enso_proxy",
                    "pdsi_proxy",
                    "temp_anomaly_30yr",
                    "temp_rate_of_change",
                    "co2_temp_interaction",
                    "aridity_proxy",
                }
            )

        drop_cols = [col for col in drop_cols if col in df.columns and col != target]
        if drop_cols:
            logger.info(
                "Dropping contemporaneous target-derived features: %s",
                sorted(drop_cols),
            )
            df = df.drop(columns=sorted(drop_cols))

        return df

    def step1_collect_data(self) -> pd.DataFrame:
        """Step 1: Data Collection."""
        logger.info("=" * 60)
        logger.info("STEP 1: DATA COLLECTION")
        logger.info("=" * 60)

        self.raw_data = self.collector.load_or_generate(
            use_real_data=self.data_config.get("use_real_api", False),
            n_years=self.data_config.get("n_years_synthetic", 60),
            real_data_config=self.data_config.get("real_data"),
        )
        logger.info(f"Collected data: {self.raw_data.shape}")
        return self.raw_data

    def step2_preprocess(self) -> pd.DataFrame:
        """Step 2: Preprocessing — paper pipeline."""
        logger.info("=" * 60)
        logger.info("STEP 2: PREPROCESSING")
        logger.info("=" * 60)

        df = self.raw_data.copy()

        # Handle missing values
        df, missing_report = self.preprocessor.handle_missing_values(
            df, strategy=self.preproc_config.get("missing_strategy", "interpolate")
        )

        # Remove noise
        df = self.preprocessor.remove_noise(
            df,
            method=self.preproc_config.get("noise_removal", "rolling_mean"),
            window=self.preproc_config.get("noise_window", 12),
        )

        self.processed_data = df
        logger.info(f"Preprocessed data: {df.shape}")
        return df

    def step3_feature_engineering(self) -> pd.DataFrame:
        """Step 3: Feature Engineering."""
        logger.info("=" * 60)
        logger.info("STEP 3: FEATURE ENGINEERING")
        logger.info("=" * 60)

        target = self.data_config.get("target_variable", "temperature")
        df = self.feature_engineer.engineer_all_features(
            self.processed_data,
            target_col=target,
            config=self.feat_config,
        )
        self.processed_data = df
        logger.info(f"Engineered features: {df.shape}")
        return df

    def step4_split_and_normalize(self):
        """Step 4: Z-normalize and temporal split."""
        logger.info("=" * 60)
        logger.info("STEP 4: NORMALIZE & SPLIT")
        logger.info("=" * 60)

        target = self.data_config.get("target_variable", "temperature")
        forecast_horizon = int(self.data_config.get("forecast_horizon", 1))

        # Separate target before normalization to avoid leakage
        df = self.processed_data.copy()

        # Remove non-numeric columns that can't be normalized
        non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            logger.info(f"Dropping non-numeric columns: {non_numeric}")
            df = df.drop(columns=non_numeric)

        # Drop raw columns that leak target info (created by noise removal)
        leak_cols = [c for c in df.columns if c.endswith("_raw")]
        if leak_cols:
            logger.info(f"Dropping raw columns to prevent leakage: {leak_cols}")
            df = df.drop(columns=leak_cols)

        # Drop columns that are all NaN or constant (can't normalize)
        df = df.dropna(axis=1, how="all")
        constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
        if constant_cols:
            logger.info(f"Dropping constant columns: {constant_cols}")
            df = df.drop(columns=constant_cols)

        df = self._drop_contemporaneous_target_features(df, target)

        # Align labels for forward forecasting so features at time t only predict
        # the target at time t + horizon, avoiding same-timestep target leakage.
        if forecast_horizon < 1:
            raise ValueError(f"forecast_horizon must be >= 1, got {forecast_horizon}")
        if forecast_horizon > 1:
            logger.info(f"Aligning target for {forecast_horizon}-step-ahead forecast")
        else:
            logger.info("Aligning target for 1-step-ahead forecast")
        df[target] = df[target].shift(-forecast_horizon)
        df = df.dropna(subset=[target])

        # Fill any remaining NaN values before normalization
        df = df.ffill().bfill().fillna(0)

        # Z-normalize (paper requirement)
        df_norm, scaler = self.preprocessor.z_normalize(df)

        # Fill any NaN introduced by normalization (e.g., zero-variance columns)
        df_norm = df_norm.fillna(0)

        # Temporal split (80/20, paper requirement)
        train_ratio = self.preproc_config.get("train_ratio", 0.80)
        self.X_train, self.X_test, self.y_train, self.y_test = (
            self.preprocessor.train_test_split_temporal(
                df_norm, target_col=target, train_ratio=train_ratio
            )
        )

        # Final NaN safety check
        self.X_train = self.X_train.fillna(0)
        self.X_test = self.X_test.fillna(0)

        logger.info(f"Train: {self.X_train.shape}, Test: {self.X_test.shape}")

    def step5_train_models(self):
        """Step 5: Train all model types."""
        logger.info("=" * 60)
        logger.info("STEP 5: MODEL TRAINING")
        logger.info("=" * 60)

        # --- 5a. Baseline models ---
        if self.model_config.get("run_baseline", True):
            logger.info("\n--- Training Baseline Models ---")
            from src.models.baseline_models import get_all_baseline_models
            baselines = get_all_baseline_models(self.model_config)
            for name, model in baselines.items():
                logger.info(f"Training {name}...")
                model.fit(self.X_train, self.y_train)
                self.models[name] = model

        # --- 5b. CatBoost (best model per paper) ---
        if self.model_config.get("run_catboost", True):
            logger.info("\n--- Training CatBoost (Best Model) ---")
            from src.models.catboost_model import CatBoostClimate
            cb_config = self.model_config.get("catboost", {})
            catboost = CatBoostClimate(
                iterations=cb_config.get("iterations", 1000),
                learning_rate=cb_config.get("learning_rate", 0.05),
                depth=cb_config.get("depth", 8),
                verbose=cb_config.get("verbose", 100),
            )
            catboost.fit(self.X_train, self.y_train)
            self.models["CatBoost"] = catboost

        # --- 5c. Ensemble models ---
        if self.model_config.get("run_ensemble", True):
            logger.info("\n--- Training Ensemble Models ---")
            from src.models.ensemble_model import (
                VotingEnsemble, XGBoostClimate, GradientBoostingClimate,
            )
            for cls in [VotingEnsemble, XGBoostClimate, GradientBoostingClimate]:
                model = cls()
                logger.info(f"Training {model.name}...")
                model.fit(self.X_train, self.y_train)
                self.models[model.name] = model

        # --- 5d. Hybrid AI-Physics ---
        if self.model_config.get("run_hybrid", True):
            logger.info("\n--- Training Hybrid AI-Physics Model ---")
            try:
                from src.models.hybrid_ai_physics import HybridAIPhysicsModel
                hybrid = HybridAIPhysicsModel()
                hybrid.fit(self.X_train, self.y_train)
                self.models["HybridAIPhysics"] = hybrid
            except Exception as e:
                logger.error(f"Hybrid AI-Physics training failed: {e}")

        # --- 5e. LSTM (deep learning) ---
        if self.model_config.get("run_lstm", True):
            logger.info("\n--- Training LSTM ---")
            try:
                from src.models.lstm_model import LSTMClimate
                seq_len = self.data_config.get("sequence_length", 24)
                n_features = self.X_train.shape[1]

                # Create sequences from training data
                train_df = self.X_train.copy()
                train_df[self.data_config.get("target_variable", "temperature")] = self.y_train

                X_seq, y_seq = self.preprocessor.create_sequences(
                    train_df,
                    target_col=self.data_config.get("target_variable", "temperature"),
                    sequence_length=seq_len,
                )

                if len(X_seq) > 10:
                    lstm = LSTMClimate(
                        sequence_length=seq_len,
                        n_features=X_seq.shape[2],
                        variant="vanilla",
                    )
                    lstm.fit(X_seq, y_seq, epochs=50, patience=10)
                    self.models["LSTM_vanilla"] = lstm
                else:
                    logger.warning("Not enough sequences for LSTM training, skipping")
            except Exception as e:
                logger.error(f"LSTM training failed: {e}")

        # --- 5f. CNN ---
        if self.model_config.get("run_cnn", True):
            logger.info("\n--- Training CNN ---")
            try:
                from src.models.cnn_model import CNNClimate
                seq_len = self.data_config.get("sequence_length", 24)

                train_df = self.X_train.copy()
                train_df[self.data_config.get("target_variable", "temperature")] = self.y_train

                X_seq, y_seq = self.preprocessor.create_sequences(
                    train_df,
                    target_col=self.data_config.get("target_variable", "temperature"),
                    sequence_length=seq_len,
                )

                if len(X_seq) > 10:
                    cnn = CNNClimate(
                        sequence_length=seq_len,
                        n_features=X_seq.shape[2],
                    )
                    cnn.fit(X_seq, y_seq, epochs=50, patience=10)
                    self.models["CNN_1D"] = cnn
                else:
                    logger.warning("Not enough sequences for CNN training, skipping")
            except Exception as e:
                logger.error(f"CNN training failed: {e}")

        logger.info(f"\nTrained {len(self.models)} models: {list(self.models.keys())}")

    def step6_evaluate(self):
        """Step 6: Evaluate and compare all models."""
        logger.info("=" * 60)
        logger.info("STEP 6: EVALUATION")
        logger.info("=" * 60)

        # Determine which models need sequence input
        seq_models = {"LSTM_vanilla", "LSTM_bidirectional", "LSTM_attention",
                      "CNN_1D", "CNN_LSTM"}
        is_seq = {name: name in seq_models for name in self.models}

        # Create test sequences for DL models
        X_test_seq, y_test_seq = None, None
        if any(is_seq.get(n, False) for n in self.models):
            seq_len = self.data_config.get("sequence_length", 24)
            test_df = self.X_test.copy()
            test_df[self.data_config.get("target_variable", "temperature")] = self.y_test
            X_test_seq, y_test_seq = self.preprocessor.create_sequences(
                test_df,
                target_col=self.data_config.get("target_variable", "temperature"),
                sequence_length=seq_len,
            )

        # Compare all models
        self.results = self.evaluator.compare_all_models(
            self.models,
            self.X_test,
            self.y_test,
            is_sequence_model=is_seq,
            X_test_seq=X_test_seq,
            y_test_seq=y_test_seq,
        )

        # Residual analysis for best model
        if len(self.results) > 0:
            best_name = self.results.iloc[0]["model"]
            best_model = self.models.get(best_name)
            if best_model and best_name not in seq_models:
                y_pred = best_model.predict(self.X_test)
                self.evaluator.residual_analysis(
                    self.y_test.values, y_pred, best_name
                )

        # Generate HTML report
        self.evaluator.generate_evaluation_report(self.results)

    def step7_visualize(self):
        """Step 7: Generate all visualizations."""
        logger.info("=" * 60)
        logger.info("STEP 7: VISUALIZATION")
        logger.info("=" * 60)

        # Generate core data plots using raw data (not normalized)
        self.visualizer.generate_all_plots(
            self.raw_data,
            comparison_df=self.results,
        )

        # Predictions vs actual for tabular models
        seq_models = {"LSTM_vanilla", "LSTM_bidirectional", "LSTM_attention",
                      "CNN_1D", "CNN_LSTM"}
        for name, model in self.models.items():
            if name in seq_models:
                continue
            try:
                y_pred = model.predict(self.X_test)
                metrics = model.evaluate(self.X_test, self.y_test)
                self.visualizer.plot_predictions_vs_actual(
                    self.y_test.values, y_pred,
                    dates=self.y_test.index,
                    model_name=name,
                    metrics=metrics,
                )
            except Exception as e:
                logger.error(f"Visualization for {name} failed: {e}")

        # Feature importance for CatBoost
        if "CatBoost" in self.models:
            try:
                feat_imp = self.models["CatBoost"].get_feature_importance(
                    feature_names=list(self.X_train.columns)
                )
                self.visualizer.plot_feature_importance(feat_imp, model_name="CatBoost")
            except Exception as e:
                logger.error(f"Feature importance plot failed: {e}")

        # Training history for DL models
        for name in ["LSTM_vanilla", "CNN_1D"]:
            if name in self.models and hasattr(self.models[name], "history"):
                h = self.models[name].history
                if h is not None:
                    self.visualizer.plot_training_history(h.history, model_name=name)

    def step8_save_artifacts(self):
        """Step 8: Save all artifacts."""
        logger.info("=" * 60)
        logger.info("STEP 8: SAVE ARTIFACTS")
        logger.info("=" * 60)

        models_dir = Path(self.output_config.get("models_dir", "data/processed/models"))
        models_dir.mkdir(parents=True, exist_ok=True)

        for name, model in self.models.items():
            try:
                safe_name = name.lower().replace(" ", "_")
                if name == "CatBoost":
                    model.save_model(str(models_dir / f"{safe_name}.cbm"))
                elif hasattr(model, "save_model"):
                    ext = ".keras" if "LSTM" in name or "CNN" in name else ".joblib"
                    model.save_model(str(models_dir / f"{safe_name}{ext}"))
            except Exception as e:
                logger.error(f"Failed to save {name}: {e}")

        # Save results
        if self.results is not None:
            results_path = Path(self.output_config.get("data_processed_dir", "data/processed"))
            self.results.to_csv(results_path / "model_comparison.csv", index=False)
            logger.info(f"Results saved to {results_path / 'model_comparison.csv'}")

        # Save processed data
        processed_path = Path(self.output_config.get("data_processed_dir", "data/processed"))
        if self.processed_data is not None:
            self.processed_data.to_csv(processed_path / "processed_data.csv")

        logger.info("All artifacts saved.")

    def run_full_pipeline(self) -> pd.DataFrame:
        """Execute the complete pipeline end-to-end.

        Returns:
            Model comparison DataFrame.
        """
        start = time.time()
        logger.info("Climate Change Prediction Pipeline -- Starting")
        logger.info("Paper: Sindhuja et al., ICRDICCT'25, 2025\n")

        self.step1_collect_data()
        self.step2_preprocess()
        self.step3_feature_engineering()
        self.step4_split_and_normalize()
        self.step5_train_models()
        self.step6_evaluate()
        self.step7_visualize()
        self.step8_save_artifacts()

        elapsed = time.time() - start
        logger.info(f"\n{'='*60}")
        logger.info(f"DONE - Pipeline complete in {elapsed:.1f}s")
        logger.info(f"{'='*60}")

        if self.results is not None and len(self.results) > 0:
            best = self.results.iloc[0]
            logger.info(f"BEST MODEL: {best['model']} (RMSE={best.get('RMSE', 'N/A')})")

        return self.results


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config.yaml.

    Returns:
        Configuration dictionary.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# -----------------------------------------------------------------
# CLI entry point
# -----------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Climate Change Prediction Pipeline")
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to config.yaml",
    )
    args = parser.parse_args()

    # Setup logging
    import io
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(stream=io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')),
            logging.FileHandler("pipeline.log", mode="w", encoding="utf-8"),
        ],
    )

    # Load config and run
    config = load_config(args.config)
    pipeline = ClimatePipeline(config)
    try:
        results = pipeline.run_full_pipeline()
    except RealDataFetchError as e:
        logging.getLogger(__name__).error("%s", e)
        print("\nREAL DATA FETCH FAILED:\n", e, file=sys.stderr)
        sys.exit(1)

    print("\n\nFinal Results:")
    print(results.to_string(index=False))
