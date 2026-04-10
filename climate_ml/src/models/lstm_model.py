"""LSTM models for climate time series prediction.

Implements 3 LSTM variants using TensorFlow/Keras:
- Vanilla LSTM
- Bidirectional LSTM
- Stacked LSTM with Attention

Reference: Sindhuja et al., ICRDICCT'25, 2025 — Deep Learning component
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _build_vanilla_lstm(
    sequence_length: int,
    n_features: int,
    forecast_horizon: int = 1,
    units: tuple = (128, 64),
    dropout: float = 0.2,
    dense_units: int = 32,
):
    """Build vanilla LSTM architecture.

    Architecture:
        Input → LSTM(128, return_sequences=True) → Dropout(0.2)
        → LSTM(64) → Dropout(0.2) → Dense(32, relu) → Dense(horizon)
    """
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input

    model = Sequential([
        Input(shape=(sequence_length, n_features)),
        LSTM(units[0], return_sequences=True),
        Dropout(dropout),
        LSTM(units[1], return_sequences=False),
        Dropout(dropout),
        Dense(dense_units, activation="relu"),
        Dense(forecast_horizon),
    ])
    return model


def _build_bidirectional_lstm(
    sequence_length: int,
    n_features: int,
    forecast_horizon: int = 1,
    units: tuple = (128, 64),
    dropout: float = 0.2,
    dense_units: int = 32,
):
    """Build Bidirectional LSTM architecture."""
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        LSTM, Dense, Dropout, Bidirectional, Input,
    )

    model = Sequential([
        Input(shape=(sequence_length, n_features)),
        Bidirectional(LSTM(units[0], return_sequences=True)),
        Dropout(dropout),
        Bidirectional(LSTM(units[1], return_sequences=False)),
        Dropout(dropout),
        Dense(dense_units, activation="relu"),
        Dense(forecast_horizon),
    ])
    return model


def _build_attention_lstm(
    sequence_length: int,
    n_features: int,
    forecast_horizon: int = 1,
    units: tuple = (128, 64),
    dropout: float = 0.2,
    dense_units: int = 32,
):
    """Build Stacked LSTM with Attention layer.

    Attention: softmax(Q·Kᵀ/√d) · V
    """
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (
        LSTM, Dense, Dropout, Input, Layer,
        Multiply, Activation, Permute, RepeatVector,
        Flatten, Lambda,
    )

    # Custom attention layer
    inputs = Input(shape=(sequence_length, n_features))
    x = LSTM(units[0], return_sequences=True)(inputs)
    x = Dropout(dropout)(x)
    lstm_out = LSTM(units[1], return_sequences=True)(x)
    lstm_out = Dropout(dropout)(lstm_out)

    # Attention mechanism
    attention_weights = Dense(1, activation="tanh")(lstm_out)
    attention_weights = Flatten()(attention_weights)
    attention_weights = Activation("softmax")(attention_weights)
    attention_weights = RepeatVector(units[1])(attention_weights)
    attention_weights = Permute([2, 1])(attention_weights)

    context = Multiply()([lstm_out, attention_weights])
    context = Lambda(lambda x: tf.reduce_sum(x, axis=1))(context)

    x = Dense(dense_units, activation="relu")(context)
    outputs = Dense(forecast_horizon)(x)

    model = Model(inputs=inputs, outputs=outputs)
    return model


class LSTMClimate:
    """LSTM-based climate prediction model.

    Supports vanilla, bidirectional, and attention variants.

    Attributes:
        model: Compiled Keras model.
        history: Training history.
        variant: LSTM variant name.
    """

    VARIANTS = {
        "vanilla": _build_vanilla_lstm,
        "bidirectional": _build_bidirectional_lstm,
        "attention": _build_attention_lstm,
    }

    def __init__(
        self,
        sequence_length: int = 24,
        n_features: int = 10,
        forecast_horizon: int = 1,
        variant: str = "vanilla",
        units: tuple = (128, 64),
        dropout: float = 0.2,
        dense_units: int = 32,
        learning_rate: float = 0.001,
    ):
        """Initialize LSTM model.

        Args:
            sequence_length: Input sequence length (months).
            n_features: Number of input features.
            forecast_horizon: Number of future steps to predict.
            variant: 'vanilla', 'bidirectional', or 'attention'.
            units: Tuple of LSTM units per layer.
            dropout: Dropout rate.
            dense_units: Dense layer units.
            learning_rate: Adam optimizer learning rate.
        """
        import tensorflow as tf

        self.name = f"LSTM_{variant}"
        self.variant = variant
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.forecast_horizon = forecast_horizon
        self.history = None
        self.is_fitted = False

        build_fn = self.VARIANTS.get(variant)
        if build_fn is None:
            raise ValueError(f"Unknown variant: {variant}. Choose from {list(self.VARIANTS)}")

        self.model = build_fn(
            sequence_length=sequence_length,
            n_features=n_features,
            forecast_horizon=forecast_horizon,
            units=units,
            dropout=dropout,
            dense_units=dense_units,
        )

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="mse",
            metrics=["mae"],
        )

        logger.info(f"Built {self.name} model: {self.model.count_params()} parameters")

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        batch_size: int = 32,
        epochs: int = 200,
        patience: int = 20,
    ) -> "LSTMClimate":
        """Train the LSTM model.

        Args:
            X_train: Training sequences (n, seq_len, features).
            y_train: Training targets.
            X_val: Validation sequences.
            y_val: Validation targets.
            batch_size: Training batch size.
            epochs: Maximum epochs.
            patience: Early stopping patience.

        Returns:
            Self for chaining.
        """
        from tensorflow.keras.callbacks import (
            EarlyStopping, ReduceLROnPlateau, ModelCheckpoint,
        )

        # Auto-create validation split if not provided
        if X_val is None:
            split = int(len(X_train) * 0.9)
            X_val, y_val = X_train[split:], y_train[split:]
            X_train, y_train = X_train[:split], y_train[:split]

        callbacks = [
            EarlyStopping(
                monitor="val_loss", patience=patience,
                restore_best_weights=True, verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss", factor=0.5,
                patience=patience // 2, min_lr=1e-6, verbose=1,
            ),
        ]

        logger.info(f"Training {self.name}: {len(X_train)} samples, {epochs} max epochs")

        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1,
        )
        self.is_fitted = True
        logger.info(f"{self.name} training complete — {len(self.history.history['loss'])} epochs")
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Generate predictions from sequences.

        Args:
            X_test: Test sequences (n, seq_len, features).

        Returns:
            Predicted values.
        """
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} not fitted")
        return self.model.predict(X_test, verbose=0).flatten()

    def evaluate(
        self, X_test: np.ndarray, y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate with MSE, MAE, RMSE, R².

        Args:
            X_test: Test sequences.
            y_test: True target values.

        Returns:
            Metrics dictionary.
        """
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

        y_pred = self.predict(X_test)
        y_test_flat = y_test.flatten()

        mse = mean_squared_error(y_test_flat, y_pred)
        mae = mean_absolute_error(y_test_flat, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_flat, y_pred)

        metrics = {
            "model": self.name,
            "MSE": round(mse, 6),
            "MAE": round(mae, 6),
            "RMSE": round(rmse, 6),
            "R2": round(r2, 6),
        }
        logger.info(f"{self.name} evaluation: RMSE={rmse:.4f}, R²={r2:.4f}")
        return metrics

    def save_model(self, path: str) -> None:
        """Save Keras model."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)
        logger.info(f"{self.name} saved to {path}")

    def load_model(self, path: str) -> "LSTMClimate":
        """Load Keras model."""
        import tensorflow as tf
        self.model = tf.keras.models.load_model(path)
        self.is_fitted = True
        logger.info(f"{self.name} loaded from {path}")
        return self
