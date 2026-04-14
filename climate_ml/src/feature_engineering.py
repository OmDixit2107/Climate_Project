"""Feature engineering module for climate change prediction.

Adds temporal, lag, climate index, and interaction features to
enhance model predictive performance.

Reference: Sindhuja et al., ICRDICCT'25, 2025
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ClimateFeatureEngineer:
    """Engineers climate-specific features from raw time series data.

    Feature categories:
    - Temporal: cyclical month encoding, season, decade
    - Lag: autoregressive features and rolling statistics
    - Climate indices: ENSO proxy, PDSI approximation, anomalies
    - Interactions: CO2×temperature, aridity proxy
    """

    def add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add temporal and seasonal features.

        Adds cyclical encoding of month (sin/cos) to capture seasonality
        without discontinuity at Dec→Jan boundary.

        Args:
            df: Input DataFrame with datetime index.

        Returns:
            DataFrame with added temporal features.
        """
        df_out = df.copy()

        # Extract basic temporal features
        if "month" not in df_out.columns:
            df_out["month"] = df_out.index.month
        if "year" not in df_out.columns:
            df_out["year"] = df_out.index.year

        df_out["quarter"] = df_out.index.quarter
        df_out["day_of_year"] = df_out.index.dayofyear

        # Cyclical month encoding (avoids Dec↔Jan discontinuity)
        df_out["month_sin"] = np.sin(2 * np.pi * df_out["month"] / 12)
        df_out["month_cos"] = np.cos(2 * np.pi * df_out["month"] / 12)

        # Season indicators
        df_out["is_summer"] = df_out["month"].isin([6, 7, 8]).astype(int)
        df_out["is_winter"] = df_out["month"].isin([12, 1, 2]).astype(int)

        # Decade for trend analysis
        df_out["decade"] = (df_out["year"] // 10) * 10

        logger.info("Added temporal features: cyclical month, season, decade")
        return df_out

    def add_lag_features(
        self,
        df: pd.DataFrame,
        target_col: str = "temperature",
        lags: Optional[List[int]] = None,
        rolling_windows: Optional[List[int]] = None,
    ) -> pd.DataFrame:
        """Add lagged values and rolling statistics.

        Args:
            df: Input DataFrame.
            target_col: Column to create lag features for.
            lags: Lag periods in months.
            rolling_windows: Windows for rolling mean/std/min/max.

        Returns:
            DataFrame with lag and rolling features.
        """
        if lags is None:
            lags = [1, 3, 6, 12]
        if rolling_windows is None:
            rolling_windows = [3, 6, 12]

        df_out = df.copy()
        lag_cols = [target_col]

        # Also add lags for CO2 and precipitation if available
        for extra in ["co2", "precipitation"]:
            if extra in df_out.columns:
                lag_cols.append(extra)

        for col in lag_cols:
            for lag in lags:
                df_out[f"{col}_lag{lag}"] = df_out[col].shift(lag)

            for window in rolling_windows:
                df_out[f"{col}_rollmean{window}"] = (
                    df_out[col].rolling(window=window, min_periods=1).mean()
                )
                df_out[f"{col}_rollstd{window}"] = (
                    df_out[col].rolling(window=window, min_periods=1).std()
                )
                df_out[f"{col}_rollmin{window}"] = (
                    df_out[col].rolling(window=window, min_periods=1).min()
                )
                df_out[f"{col}_rollmax{window}"] = (
                    df_out[col].rolling(window=window, min_periods=1).max()
                )

        # Drop rows with NaN from lagging
        initial_len = len(df_out)
        df_out = df_out.dropna()
        n_dropped = initial_len - len(df_out)

        logger.info(
            f"Added lag features for {lag_cols} (lags={lags}, windows={rolling_windows}). "
            f"Dropped {n_dropped} leading NaN rows."
        )
        return df_out

    def add_climate_indices(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add climate index approximations.

        Args:
            df: Input DataFrame with temperature and precipitation.

        Returns:
            DataFrame with ENSO proxy, PDSI proxy, and anomaly columns.
        """
        df_out = df.copy()

        # ENSO proxy: deviation of tropical SST approximated from
        # temperature anomaly with 3-month smoothing
        if "temperature" in df_out.columns:
            temp_mean = df_out["temperature"].mean()
            temp_anomaly = df_out["temperature"] - temp_mean
            df_out["enso_proxy"] = temp_anomaly.rolling(3, min_periods=1).mean()

            # Temperature anomaly relative to 30-year climatological mean
            if "month" in df_out.columns:
                clim_mean = df_out.groupby("month")["temperature"].transform(
                    lambda x: x.rolling(30 * 12, min_periods=12).mean()
                )
                df_out["temp_anomaly_30yr"] = (
                    df_out["temperature"] - clim_mean
                ).fillna(temp_anomaly)
            else:
                df_out["temp_anomaly_30yr"] = temp_anomaly

        # PDSI proxy: simplified drought index from precipitation and temperature
        if "precipitation" in df_out.columns and "temperature" in df_out.columns:
            # Higher temp + lower precip → more drought-like
            precip_norm = (df_out["precipitation"] - df_out["precipitation"].mean()) / (
                df_out["precipitation"].std() + 1e-8
            )
            temp_norm = (df_out["temperature"] - df_out["temperature"].mean()) / (
                df_out["temperature"].std() + 1e-8
            )
            df_out["pdsi_proxy"] = precip_norm - temp_norm

        logger.info("Added climate indices: ENSO proxy, PDSI proxy, temperature anomaly")
        return df_out

    def add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add interaction and derived features.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with interaction features.
        """
        df_out = df.copy()

        # CO2 × temperature interaction
        if "co2" in df_out.columns and "temperature" in df_out.columns:
            df_out["co2_temp_interaction"] = df_out["co2"] * df_out["temperature"]

        # Aridity proxy: precipitation / temperature ratio
        if "precipitation" in df_out.columns and "temperature" in df_out.columns:
            df_out["aridity_proxy"] = df_out["precipitation"] / (
                df_out["temperature"].abs() + 1e-8
            )

        # Cumulative CO2
        if "co2" in df_out.columns:
            df_out["co2_cumulative"] = df_out["co2"].cumsum()

        # Temperature rate of change
        if "temperature" in df_out.columns:
            df_out["temp_rate_of_change"] = df_out["temperature"].diff().fillna(0.0)

        logger.info("Added interaction features: CO2×temp, aridity, cumulative CO2, temp rate")
        return df_out

    def engineer_all_features(
        self,
        df: pd.DataFrame,
        target_col: str = "temperature",
        config: Optional[dict] = None,
    ) -> pd.DataFrame:
        """Apply all feature engineering steps.

        Args:
            df: Input DataFrame.
            target_col: Target column for lag features.
            config: Optional config dict with feature engineering settings.

        Returns:
            Feature-rich DataFrame.
        """
        if config is None:
            config = {}

        df_out = df.copy()

        if config.get("add_temporal", True):
            df_out = self.add_temporal_features(df_out)

        if config.get("add_lags", True):
            lags = config.get("lags", [1, 3, 6, 12])
            windows = config.get("rolling_windows", [3, 6, 12])
            df_out = self.add_lag_features(
                df_out, target_col=target_col, lags=lags, rolling_windows=windows
            )

        if config.get("add_climate_indices", True):
            df_out = self.add_climate_indices(df_out)

        if config.get("add_interactions", True):
            df_out = self.add_interaction_features(df_out)

        logger.info(f"Feature engineering complete: {df.shape[1]} -> {df_out.shape[1]} columns")
        return df_out


# -----------------------------------------------------------------
# CLI entry point
# -----------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from data_collection import DataCollector

    collector = DataCollector()
    df = collector.load_or_generate()

    fe = ClimateFeatureEngineer()
    df_feat = fe.engineer_all_features(df)
    print(f"\nFinal shape: {df_feat.shape}")
    print(f"Columns ({len(df_feat.columns)}):")
    for c in df_feat.columns:
        print(f"  {c}")
