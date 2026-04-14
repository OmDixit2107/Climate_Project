"""Data preprocessing module for climate change prediction.

Implements the preprocessing pipeline from Figure 1 of the paper:
Climate Dataset → Z-Normalization → 80/20 Train-Test Split

Reference: Sindhuja et al., ICRDICCT'25, 2025 — Section 2.1.2
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class ClimatePreprocessor:
    """Preprocesses climate data following the paper's pipeline.

    Pipeline: missing values → noise removal → Z-normalization →
    PCA → temporal train/test split → sequence creation (for DL).
    """

    def __init__(self, output_dir: str = "data/processed"):
        """Initialize preprocessor.

        Args:
            output_dir: Directory to save preprocessing artifacts.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scaler: Optional[StandardScaler] = None
        self.pca: Optional[PCA] = None

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        strategy: str = "interpolate",
    ) -> Tuple[pd.DataFrame, Dict]:
        """Handle missing values in the dataset.

        Args:
            df: Input DataFrame with potential missing values.
            strategy: Strategy for handling — 'interpolate', 'forward_fill', or 'mean'.

        Returns:
            Tuple of (cleaned DataFrame, missing report dict).
        """
        missing_report = {}
        total_rows = len(df)

        for col in df.columns:
            n_missing = df[col].isna().sum()
            pct_missing = n_missing / total_rows * 100
            missing_report[col] = {
                "n_missing": int(n_missing),
                "pct_missing": round(pct_missing, 2),
                "flagged_unreliable": pct_missing > 20,
            }
            if pct_missing > 20:
                logger.warning(f"Column '{col}' has {pct_missing:.1f}% missing — flagged unreliable")

        df_clean = df.copy()
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [col for col in df_clean.columns if col not in numeric_cols]

        if strategy == "interpolate":
            if numeric_cols:
                interp_method = "time" if isinstance(df_clean.index, pd.DatetimeIndex) else "linear"
                df_clean[numeric_cols] = df_clean[numeric_cols].interpolate(method=interp_method)
            if non_numeric_cols:
                df_clean[non_numeric_cols] = df_clean[non_numeric_cols].ffill().bfill()
        elif strategy == "forward_fill":
            df_clean = df_clean.ffill()
            if non_numeric_cols:
                df_clean[non_numeric_cols] = df_clean[non_numeric_cols].bfill()
        elif strategy == "mean":
            if numeric_cols:
                df_clean[numeric_cols] = df_clean[numeric_cols].fillna(
                    df_clean[numeric_cols].mean()
                )
            if non_numeric_cols:
                df_clean[non_numeric_cols] = df_clean[non_numeric_cols].ffill().bfill()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Fill any remaining NaNs at edges
        df_clean = df_clean.bfill().ffill()

        n_fixed = df.isna().sum().sum() - df_clean.isna().sum().sum()
        logger.info(f"Missing values handled (strategy={strategy}): {n_fixed} values filled")

        return df_clean, missing_report

    def remove_noise(
        self,
        df: pd.DataFrame,
        method: str = "rolling_mean",
        window: int = 12,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Remove noise from climate time series.

        Preserves original columns as {col}_raw.

        Args:
            df: Input DataFrame.
            method: Noise removal method — 'rolling_mean' or 'savgol'.
            window: Window size for smoothing.
            columns: Columns to smooth. Defaults to temperature & precipitation.

        Returns:
            DataFrame with smoothed columns and originals as {col}_raw.
        """
        if columns is None:
            columns = [c for c in ["temperature", "precipitation"] if c in df.columns]

        df_out = df.copy()

        for col in columns:
            if col not in df_out.columns:
                continue

            df_out[f"{col}_raw"] = df_out[col].copy()

            if method == "rolling_mean":
                df_out[col] = (
                    df_out[col]
                    .rolling(window=window, center=True, min_periods=1)
                    .mean()
                )
            elif method == "savgol":
                # Savitzky-Golay filter — window must be odd
                win = window if window % 2 == 1 else window + 1
                df_out[col] = savgol_filter(df_out[col].values, win, polyorder=3)
            else:
                raise ValueError(f"Unknown noise removal method: {method}")

        logger.info(f"Noise removed (method={method}, window={window}) on {columns}")
        return df_out

    def z_normalize(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, StandardScaler]:
        """Apply Z-score normalization.

        Z = (x - μ) / σ

        This is EXPLICITLY required by the paper (Figure 1).

        Args:
            df: Input DataFrame.
            columns: Columns to normalize. If None, normalizes all numeric.

        Returns:
            Tuple of (normalized DataFrame, fitted StandardScaler).
        """
        df_out = df.copy()

        if columns is None:
            columns = df_out.select_dtypes(include=[np.number]).columns.tolist()

        # StandardScaler will propagate NaNs; clean them here so direct callers
        # (including tests) get a fully usable feature matrix.
        if columns:
            df_out[columns] = df_out[columns].ffill().bfill().fillna(0)

        # Use sample standard deviation (ddof=1) so the normalized frame matches
        # pandas/std-based downstream checks and statistics.
        means = df_out[columns].mean()
        stds = df_out[columns].std(ddof=1).replace(0, 1).fillna(1)
        df_out[columns] = (df_out[columns] - means) / stds

        self.scaler = StandardScaler()
        self.scaler.mean_ = means.to_numpy(dtype=float)
        self.scaler.scale_ = stds.to_numpy(dtype=float)
        self.scaler.var_ = np.square(self.scaler.scale_)
        self.scaler.n_features_in_ = len(columns)
        self.scaler.feature_names_in_ = np.array(columns, dtype=object)

        # Save scaler parameters
        scaler_params = {
            "columns": columns,
            "mean": means.tolist(),
            "std": stds.tolist(),
        }
        params_path = self.output_dir / "scaler_params.json"
        with open(params_path, "w") as f:
            json.dump(scaler_params, f, indent=2)

        logger.info(f"Z-normalization applied to {len(columns)} columns. Params saved to {params_path}")
        return df_out, self.scaler

    def apply_pca(
        self,
        df: pd.DataFrame,
        n_components: Union[float, int] = 0.95,
        method: str = "pca",
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """Apply dimensionality reduction.

        Args:
            df: Input DataFrame (numeric only).
            n_components: Number of components or variance ratio to retain.
            method: 'pca' for PCA (default).

        Returns:
            Tuple of (reduced DataFrame, explained_variance_ratio array).
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        X = df[numeric_cols].values

        if method == "pca":
            self.pca = PCA(n_components=n_components)
            X_reduced = self.pca.fit_transform(X)
            evr = self.pca.explained_variance_ratio_

            col_names = [f"PC{i+1}" for i in range(X_reduced.shape[1])]
            df_reduced = pd.DataFrame(X_reduced, index=df.index, columns=col_names)

            logger.info(
                f"PCA: {len(numeric_cols)} features → {X_reduced.shape[1]} components "
                f"(explaining {evr.sum()*100:.1f}% variance)"
            )
            return df_reduced, evr
        else:
            raise ValueError(f"Unknown PCA method: {method}")

    def train_test_split_temporal(
        self,
        df: pd.DataFrame,
        target_col: str = "temperature",
        train_ratio: float = 0.80,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split data chronologically — no data leakage.

        Paper specifies 80% train / 20% test with temporal ordering.

        Args:
            df: Input DataFrame sorted by date.
            target_col: Target variable column name.
            train_ratio: Fraction of data for training.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test).
        """
        n = len(df)
        split_idx = int(n * train_ratio)

        feature_cols = [c for c in df.columns if c != target_col]

        X_train = df.iloc[:split_idx][feature_cols]
        X_test = df.iloc[split_idx:][feature_cols]
        y_train = df.iloc[:split_idx][target_col]
        y_test = df.iloc[split_idx:][target_col]

        logger.info(
            f"Temporal split: train={len(X_train)} ({train_ratio*100:.0f}%), "
            f"test={len(X_test)} ({(1-train_ratio)*100:.0f}%)"
        )
        logger.info(
            f"Train period: {X_train.index[0]} to {X_train.index[-1]}"
        )
        logger.info(
            f"Test period:  {X_test.index[0]} to {X_test.index[-1]}"
        )

        return X_train, X_test, y_train, y_test

    def create_sequences(
        self,
        df: pd.DataFrame,
        target_col: str = "temperature",
        sequence_length: int = 12,
        horizon: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sliding window sequences for LSTM/RNN models.

        Args:
            df: Input DataFrame.
            target_col: Target variable to predict.
            sequence_length: Number of time steps in each input sequence.
            horizon: Number of future steps to predict.

        Returns:
            Tuple of (X array of shape (n, seq_len, features),
                       y array of shape (n,) or (n, horizon)).
        """
        feature_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns if c != target_col
        ]
        features = df[feature_cols].values
        target = df[target_col].values

        X, y = [], []
        for i in range(len(df) - sequence_length - horizon + 1):
            X.append(features[i : i + sequence_length])
            if horizon == 1:
                y.append(target[i + sequence_length])
            else:
                y.append(target[i + sequence_length : i + sequence_length + horizon])

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)

        logger.info(
            f"Sequences created: X={X.shape}, y={y.shape} "
            f"(seq_len={sequence_length}, horizon={horizon})"
        )
        return X, y


# -----------------------------------------------------------------
# CLI entry point
# -----------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from data_collection import DataCollector

    collector = DataCollector()
    df = collector.load_or_generate()

    pp = ClimatePreprocessor()
    df, report = pp.handle_missing_values(df)
    df = pp.remove_noise(df)
    df_norm, scaler = pp.z_normalize(df)

    X_train, X_test, y_train, y_test = pp.train_test_split_temporal(df_norm)
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

    X_seq, y_seq = pp.create_sequences(df_norm, sequence_length=12)
    print(f"Sequences: X={X_seq.shape}, y={y_seq.shape}")
