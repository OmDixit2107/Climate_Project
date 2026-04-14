"""Hybrid AI-Physics model for climate prediction.

Combines a physics-based energy balance model with ML residual
correction to leverage domain knowledge + data-driven learning.

Physics: dT/dt = (S(1-α)/4 - εσT⁴) / C
ML correction: CatBoost trained on physics residuals

Reference: Sindhuja et al., ICRDICCT'25, 2025 — Hybrid AI-Physics Models
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logger = logging.getLogger(__name__)

# Physical constants
STEFAN_BOLTZMANN = 5.67e-8   # W/m²/K⁴
SOLAR_CONSTANT = 1361.0      # W/m² (Total Solar Irradiance)
EARTH_ALBEDO = 0.30          # Average planetary albedo
EMISSIVITY = 0.612           # Effective emissivity (accounts for greenhouse)
HEAT_CAPACITY = 4.2e8        # J/m²/K (ocean mixed layer ~100m)


class EnergyBalanceModel:
    """Simple energy balance climate model.

    dT/dt = (S(1-α)/4 - εσT⁴) / C

    The CO2 effect is modeled as a perturbation to emissivity:
    ε(CO2) = ε₀ - β·ln(CO2/CO2_ref)
    """

    def __init__(
        self,
        solar_constant: float = SOLAR_CONSTANT,
        albedo: float = EARTH_ALBEDO,
        base_emissivity: float = EMISSIVITY,
        heat_capacity: float = HEAT_CAPACITY,
        co2_reference: float = 280.0,
        co2_sensitivity: float = 0.015,
    ):
        self.S = solar_constant
        self.alpha = albedo
        self.epsilon_0 = base_emissivity
        self.C = heat_capacity
        self.co2_ref = co2_reference
        self.beta = co2_sensitivity

    def effective_emissivity(self, co2_ppm: float) -> float:
        """Calculate effective emissivity adjusted for CO2.

        Args:
            co2_ppm: CO2 concentration in ppm.

        Returns:
            Adjusted emissivity.
        """
        return self.epsilon_0 - self.beta * np.log(co2_ppm / self.co2_ref)

    def equilibrium_temperature(self, co2_ppm: float) -> float:
        """Calculate equilibrium temperature for given CO2.

        From: S(1-α)/4 = εσT⁴  →  T = (S(1-α)/(4εσ))^(1/4)

        Args:
            co2_ppm: CO2 concentration.

        Returns:
            Equilibrium temperature in °C.
        """
        eps = self.effective_emissivity(co2_ppm)
        T_kelvin = (self.S * (1 - self.alpha) / (4 * eps * STEFAN_BOLTZMANN)) ** 0.25
        return T_kelvin - 273.15  # Convert to Celsius

    def predict(
        self,
        co2_series: np.ndarray,
        solar_forcing: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict temperature from CO2 (and optional solar forcing).

        Args:
            co2_series: Array of CO2 concentrations (ppm).
            solar_forcing: Optional array of solar irradiance variations.

        Returns:
            Predicted temperature array (°C).
        """
        temps = np.zeros(len(co2_series))
        for i, co2 in enumerate(co2_series):
            S_eff = self.S
            if solar_forcing is not None:
                S_eff += solar_forcing[i]
            eps = self.effective_emissivity(co2)
            T_k = (S_eff * (1 - self.alpha) / (4 * eps * STEFAN_BOLTZMANN)) ** 0.25
            temps[i] = T_k - 273.15
        return temps


class HybridAIPhysicsModel:
    """Hybrid model combining physics-based predictions + ML correction.

    Final prediction = physics_temperature + ml_residual_correction

    The physics model provides domain-constrained baseline predictions,
    while the ML model (CatBoost) learns to correct systematic biases.
    """

    def __init__(self, random_state: int = 42):
        self.name = "HybridAIPhysics"
        self.physics_model = EnergyBalanceModel()
        self.ml_model = None
        self.is_fitted = False
        self.random_state = random_state

        # Store for decomposition analysis
        self._physics_preds = None
        self._ml_corrections = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        co2_col: str = "co2",
        temp_col: str = "temperature",
    ) -> "HybridAIPhysicsModel":
        """Fit the hybrid model.

        1. Generate physics-based predictions from CO2
        2. Compute residuals = observed - physics
        3. Train CatBoost on residuals

        Args:
            X_train: Training features (must include co2_col).
            y_train: True temperature values.
            co2_col: Name of CO2 column.
            temp_col: Name of temperature target (unused, target is y_train).

        Returns:
            Self for chaining.
        """
        from catboost import CatBoostRegressor

        logger.info("Training Hybrid AI-Physics model...")

        # Step 1: Physics predictions
        if co2_col in X_train.columns:
            co2_values = X_train[co2_col].values
        else:
            logger.warning(f"Column '{co2_col}' not found, using default CO2=400 ppm")
            co2_values = np.full(len(X_train), 400.0)

        # Detect if data is Z-normalized (values near 0 with std~1)
        # If so, use a linear physics proxy instead of energy balance
        is_normalized = np.abs(co2_values.mean()) < 2.0 and np.abs(co2_values.std() - 1.0) < 1.0

        if is_normalized:
            # Linear physics proxy: in normalized space, temp ~ co2 linearly
            # This approximates the log-relationship after normalization
            from sklearn.linear_model import LinearRegression
            self._physics_is_linear = True
            self._physics_lr = LinearRegression()
            self._physics_lr.fit(co2_values.reshape(-1, 1), y_train.values)
            physics_preds = self._physics_lr.predict(co2_values.reshape(-1, 1))
            logger.info("Using linear physics proxy for normalized data")
        else:
            self._physics_is_linear = False
            # Clip CO2 to positive values for energy balance
            co2_safe = np.clip(co2_values, 200, 1000)
            physics_preds = self.physics_model.predict(co2_safe)

        # Step 2: Residuals
        residuals = y_train.values - physics_preds

        # Replace any NaN residuals with 0
        residuals = np.nan_to_num(residuals, nan=0.0)

        # Step 3: Train ML model on residuals
        self.ml_model = CatBoostRegressor(
            iterations=500, learning_rate=0.05, depth=6,
            verbose=0, random_seed=self.random_state,
            early_stopping_rounds=30, thread_count=1,
            allow_writing_files=False,
        )

        # Use last 10% as validation
        split = int(len(X_train) * 0.9)
        self.ml_model.fit(
            X_train.iloc[:split], residuals[:split],
            eval_set=(X_train.iloc[split:], residuals[split:]),
            use_best_model=True,
        )

        self.is_fitted = True
        logger.info("Hybrid model fitted: physics baseline + ML residual correction")
        return self

    def predict(
        self,
        X_test: pd.DataFrame,
        co2_col: str = "co2",
    ) -> np.ndarray:
        """Generate hybrid predictions.

        Args:
            X_test: Test features.
            co2_col: CO2 column name.

        Returns:
            Hybrid predictions = physics + ML correction.
        """
        if not self.is_fitted:
            raise RuntimeError("Hybrid model not fitted")

        # Physics component
        if co2_col in X_test.columns:
            co2_values = X_test[co2_col].values
        else:
            co2_values = np.full(len(X_test), 400.0)

        if getattr(self, "_physics_is_linear", False):
            self._physics_preds = self._physics_lr.predict(co2_values.reshape(-1, 1))
        else:
            co2_safe = np.clip(co2_values, 200, 1000)
            self._physics_preds = self.physics_model.predict(co2_safe)

        # ML residual correction
        self._ml_corrections = self.ml_model.predict(X_test)

        return self._physics_preds + self._ml_corrections

    def evaluate(
        self, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, float]:
        """Evaluate hybrid model.

        Args:
            X_test: Test features.
            y_test: True target values.

        Returns:
            Metrics dictionary.
        """
        y_pred = self.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        return {
            "model": self.name,
            "MSE": round(mse, 6),
            "MAE": round(mean_absolute_error(y_test, y_pred), 6),
            "RMSE": round(np.sqrt(mse), 6),
            "R2": round(r2_score(y_test, y_pred), 6),
        }

    def get_decomposition(self) -> Optional[Dict[str, np.ndarray]]:
        """Get physics vs ML contribution from last prediction.

        Returns:
            Dict with 'physics' and 'ml_correction' arrays, or None if
            no prediction has been made yet.
        """
        if self._physics_preds is None:
            return None
        return {
            "physics": self._physics_preds,
            "ml_correction": self._ml_corrections,
            "total": self._physics_preds + self._ml_corrections,
        }

    def save_model(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "physics_params": {
                "solar_constant": self.physics_model.S,
                "albedo": self.physics_model.alpha,
                "base_emissivity": self.physics_model.epsilon_0,
                "co2_sensitivity": self.physics_model.beta,
            },
            "ml_model": self.ml_model,
        }, path)

    def load_model(self, path: str) -> "HybridAIPhysicsModel":
        data = joblib.load(path)
        self.physics_model = EnergyBalanceModel(**data["physics_params"])
        self.ml_model = data["ml_model"]
        self.is_fitted = True
        return self
