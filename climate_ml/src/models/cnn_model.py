"""CNN models for climate spatial/temporal pattern analysis.

Implements:
- 1D CNN for time-series climate prediction
- CNN-LSTM hybrid for local + long-range patterns

Reference: Sindhuja et al., ICRDICCT'25, 2025 — Deep Learning
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


class CNNClimate:
    """1D CNN for climate time-series prediction.

    Architecture:
        Input → Conv1D(64, kernel=3, relu) → MaxPool(2)
        → Conv1D(128, kernel=3, relu) → GlobalAvgPool
        → Dense(64, relu) → Dense(horizon)
    """

    def __init__(
        self,
        sequence_length: int = 24,
        n_features: int = 10,
        forecast_horizon: int = 1,
        filters: tuple = (64, 128),
        kernel_size: int = 3,
        dense_units: int = 64,
        learning_rate: float = 0.001,
    ):
        """Initialize 1D CNN model.

        Args:
            sequence_length: Input sequence length.
            n_features: Number of input features.
            forecast_horizon: Steps to predict.
            filters: Conv1D filter counts per layer.
            kernel_size: Convolution kernel size.
            dense_units: Dense layer units.
            learning_rate: Adam optimizer learning rate.
        """
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (
            Conv1D, MaxPooling1D, GlobalAveragePooling1D,
            Dense, Dropout, Input,
        )

        self.name = "CNN_1D"
        self.is_fitted = False
        self.history = None

        self.model = Sequential([
            Input(shape=(sequence_length, n_features)),
            Conv1D(filters[0], kernel_size=kernel_size, activation="relu", padding="same"),
            MaxPooling1D(pool_size=2),
            Conv1D(filters[1], kernel_size=kernel_size, activation="relu", padding="same"),
            GlobalAveragePooling1D(),
            Dense(dense_units, activation="relu"),
            Dropout(0.2),
            Dense(forecast_horizon),
        ])

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="mse",
            metrics=["mae"],
        )
        logger.info(f"Built CNN_1D: {self.model.count_params()} parameters")

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        batch_size: int = 32,
        epochs: int = 200,
        patience: int = 20,
    ) -> "CNNClimate":
        """Train the CNN model."""
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

        if X_val is None:
            split = int(len(X_train) * 0.9)
            X_val, y_val = X_train[split:], y_train[split:]
            X_train, y_train = X_train[:split], y_train[:split]

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=patience,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                              patience=patience // 2, min_lr=1e-6, verbose=1),
        ]

        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1,
        )
        self.is_fitted = True
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Generate predictions."""
        return self.model.predict(X_test, verbose=0).flatten()

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate with MSE, MAE, RMSE, R²."""
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

        y_pred = self.predict(X_test)
        y_test_flat = y_test.flatten()

        mse = mean_squared_error(y_test_flat, y_pred)
        rmse = np.sqrt(mse)
        return {
            "model": self.name,
            "MSE": round(mse, 6),
            "MAE": round(mean_absolute_error(y_test_flat, y_pred), 6),
            "RMSE": round(rmse, 6),
            "R2": round(r2_score(y_test_flat, y_pred), 6),
        }

    def save_model(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)

    def load_model(self, path: str) -> "CNNClimate":
        import tensorflow as tf
        self.model = tf.keras.models.load_model(path)
        self.is_fitted = True
        return self


class CNNLSTMClimate:
    """CNN-LSTM hybrid for capturing local + long-range patterns.

    Architecture:
        TimeDistributed(Conv1D) → TimeDistributed(MaxPool)
        → TimeDistributed(Flatten) → LSTM → Dense
    """

    def __init__(
        self,
        n_subsequences: int = 4,
        subsequence_length: int = 6,
        n_features: int = 10,
        forecast_horizon: int = 1,
        learning_rate: float = 0.001,
    ):
        """Initialize CNN-LSTM hybrid.

        Input is reshaped into (n_subsequences, subsequence_length, features)
        so the CNN processes local windows and the LSTM captures sequence.

        Args:
            n_subsequences: Number of sub-sequences.
            subsequence_length: Length of each sub-sequence.
            n_features: Features per time step.
            forecast_horizon: Steps to predict.
            learning_rate: Adam LR.
        """
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (
            Conv1D, MaxPooling1D, Flatten, Dense,
            LSTM, Dropout, TimeDistributed, Input,
        )

        self.name = "CNN_LSTM"
        self.n_subsequences = n_subsequences
        self.subsequence_length = subsequence_length
        self.is_fitted = False
        self.history = None

        self.model = Sequential([
            Input(shape=(n_subsequences, subsequence_length, n_features)),
            TimeDistributed(Conv1D(64, kernel_size=3, activation="relu", padding="same")),
            TimeDistributed(MaxPooling1D(pool_size=2)),
            TimeDistributed(Flatten()),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(forecast_horizon),
        ])

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="mse",
            metrics=["mae"],
        )
        logger.info(f"Built CNN_LSTM: {self.model.count_params()} parameters")

    def reshape_input(self, X: np.ndarray) -> np.ndarray:
        """Reshape (n, total_steps, features) → (n, n_sub, sub_len, features).

        Args:
            X: Input array of shape (n_samples, total_steps, n_features).

        Returns:
            Reshaped array of shape (n, n_subsequences, subsequence_length, features).
        """
        n_samples = X.shape[0]
        n_features = X.shape[2]
        total = self.n_subsequences * self.subsequence_length
        X_trimmed = X[:, :total, :]
        return X_trimmed.reshape(
            n_samples, self.n_subsequences, self.subsequence_length, n_features
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None,
            batch_size=32, epochs=200, patience=20) -> "CNNLSTMClimate":
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

        X_train = self.reshape_input(X_train)
        if X_val is None:
            split = int(len(X_train) * 0.9)
            X_val, y_val = X_train[split:], y_train[split:]
            X_train, y_train = X_train[:split], y_train[:split]
        else:
            X_val = self.reshape_input(X_val)

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=patience,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                              patience=patience // 2, verbose=1),
        ]

        self.history = self.model.fit(
            X_train, y_train, validation_data=(X_val, y_val),
            batch_size=batch_size, epochs=epochs, callbacks=callbacks, verbose=1,
        )
        self.is_fitted = True
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        X_test = self.reshape_input(X_test)
        return self.model.predict(X_test, verbose=0).flatten()

    def evaluate(self, X_test, y_test) -> Dict[str, float]:
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        y_pred = self.predict(X_test)
        y_test_flat = y_test.flatten()
        mse = mean_squared_error(y_test_flat, y_pred)
        return {
            "model": self.name,
            "MSE": round(mse, 6),
            "MAE": round(mean_absolute_error(y_test_flat, y_pred), 6),
            "RMSE": round(np.sqrt(mse), 6),
            "R2": round(r2_score(y_test_flat, y_pred), 6),
        }

    def save_model(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)

    def load_model(self, path: str) -> "CNNLSTMClimate":
        import tensorflow as tf
        self.model = tf.keras.models.load_model(path)
        self.is_fitted = True
        return self
