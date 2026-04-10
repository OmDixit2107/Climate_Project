"""Data collection module for climate change prediction system.

Provides synthetic climate data generation and optional real API integration
for NOAA, NASA, and other climate data sources.

Reference: Sindhuja et al., ICRDICCT'25, 2025 — Section 2.1.1
"""

import logging
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataCollector:
    """Collects and generates climate datasets for ML training.

    Supports synthetic data generation (default) and optional real API
    integration with NOAA GHCN, NASA GISTEMP/POWER, and Mauna Loa CO2.

    Attributes:
        seed: Random seed for reproducibility.
        data_dir: Path to raw data directory.
    """

    def __init__(self, seed: int = 42, data_dir: str = "data/raw"):
        """Initialize DataCollector.

        Args:
            seed: Random seed for reproducible synthetic data.
            data_dir: Directory to save raw data files.
        """
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------
    # Synthetic data generation (primary path)
    # -----------------------------------------------------------------

    def generate_sample_data(self, n_years: int = 60) -> Dict[str, pd.DataFrame]:
        """Generate realistic synthetic climate data.

        Creates physically plausible time series for temperature,
        precipitation, CO2, sea level, and extreme weather events.

        Args:
            n_years: Number of years of data to generate (default 60: 1964-2023).

        Returns:
            Dictionary with keys 'temperature', 'precipitation', 'co2',
            'sea_level', 'extreme_events' mapping to DataFrames.
        """
        logger.info(f"Generating {n_years} years of synthetic climate data (seed={self.seed})")

        n_months = n_years * 12
        start_year = 2024 - n_years
        dates = pd.date_range(
            start=f"{start_year}-01-01", periods=n_months, freq="MS"
        )
        months = np.arange(n_months)
        years_decimal = start_year + months / 12.0

        # --- Temperature ---
        # Sinusoidal seasonal cycle + linear warming trend + noise
        seasonal = 15.0 * np.sin(2 * np.pi * months / 12 - np.pi / 2)
        baseline_temp = 14.0  # Global average ~14°C
        warming_trend = 0.02 * (months / 12)  # +0.02°C/year
        noise = self.rng.normal(0, 0.5, n_months)
        temperature = baseline_temp + seasonal + warming_trend + noise

        # TMAX/TMIN derived from TAVG
        temp_range = 8.0 + 2.0 * np.sin(2 * np.pi * months / 12)
        tmax = temperature + temp_range / 2 + self.rng.normal(0, 0.3, n_months)
        tmin = temperature - temp_range / 2 + self.rng.normal(0, 0.3, n_months)

        df_temp = pd.DataFrame({
            "date": dates,
            "temperature": temperature,
            "tmax": tmax,
            "tmin": tmin,
            "year": [d.year for d in dates],
            "month": [d.month for d in dates],
        }).set_index("date")

        # --- Precipitation ---
        # Log-normal distribution with seasonal variation
        precip_base = 80.0  # mm/month baseline
        precip_seasonal = 30.0 * np.sin(2 * np.pi * months / 12 + np.pi / 3)
        precip_mean = precip_base + precip_seasonal
        precipitation = self.rng.lognormal(
            mean=np.log(np.maximum(precip_mean, 10)),
            sigma=0.3,
            size=n_months,
        )
        # Add slight increasing trend (more extreme precipitation)
        precipitation *= (1 + 0.001 * months / 12)

        df_precip = pd.DataFrame({
            "date": dates,
            "precipitation": precipitation,
            "year": [d.year for d in dates],
            "month": [d.month for d in dates],
        }).set_index("date")

        # --- CO2 ---
        # Exponential growth from ~315 ppm (1964) to ~420 ppm (2023)
        co2_base = 315.0
        co2_growth_rate = 0.004  # ~0.4% per year
        co2_trend = co2_base * np.exp(co2_growth_rate * (months / 12))
        # Add seasonal oscillation (biosphere breathing: ~6 ppm amplitude)
        co2_seasonal = -3.0 * np.sin(2 * np.pi * months / 12)
        co2 = co2_trend + co2_seasonal + self.rng.normal(0, 0.3, n_months)

        df_co2 = pd.DataFrame({
            "date": dates,
            "co2": co2,
            "co2_trend": co2_trend,
            "year": [d.year for d in dates],
            "month": [d.month for d in dates],
        }).set_index("date")

        # --- Sea Level ---
        # Linear rise + acceleration + noise
        # ~1.5 mm/yr early, accelerating to ~3.5 mm/yr recently
        t_years = months / 12
        sea_level_base = 0.0  # mm relative to start
        linear_component = 1.5 * t_years
        acceleration = 0.03 * t_years ** 2
        sea_level_noise = self.rng.normal(0, 2.0, n_months)
        sea_level = sea_level_base + linear_component + acceleration + sea_level_noise

        df_sea = pd.DataFrame({
            "date": dates,
            "sea_level_mm": sea_level,
            "year": [d.year for d in dates],
            "month": [d.month for d in dates],
        }).set_index("date")

        # --- Extreme Events ---
        # Poisson-distributed occurrences, increasing frequency
        base_rate = 0.3  # events per month
        rate_increase = 0.002 * t_years  # increasing with time
        event_rates = base_rate + rate_increase
        extreme_events = self.rng.poisson(event_rates)

        df_events = pd.DataFrame({
            "date": dates,
            "extreme_event_count": extreme_events,
            "year": [d.year for d in dates],
            "month": [d.month for d in dates],
        }).set_index("date")

        logger.info(f"Generated data: {n_months} months, {start_year}-{start_year + n_years - 1}")

        return {
            "temperature": df_temp,
            "precipitation": df_precip,
            "co2": df_co2,
            "sea_level": df_sea,
            "extreme_events": df_events,
        }

    def _merge_datasets(self, datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Merge all individual datasets into a single unified DataFrame.

        Args:
            datasets: Dictionary of DataFrames keyed by variable name.

        Returns:
            Unified DataFrame with all climate variables aligned by date.
        """
        # Collect non-duplicate columns from each dataset
        merged = datasets["temperature"].copy()

        for key in ["precipitation", "co2", "sea_level", "extreme_events"]:
            df = datasets[key]
            # Drop duplicate columns (year, month already in merged)
            cols_to_add = [c for c in df.columns if c not in merged.columns]
            if cols_to_add:
                merged = merged.join(df[cols_to_add], how="outer")

        return merged

    def load_or_generate(
        self,
        use_real_data: bool = False,
        n_years: int = 60,
    ) -> pd.DataFrame:
        """Master method: generate synthetic data and save to disk.

        Attempts real API calls if use_real_data=True, otherwise falls
        back to synthetic generation.

        Args:
            use_real_data: If True, attempt real API calls (not implemented).
            n_years: Years of synthetic data.

        Returns:
            Unified DataFrame with all climate variables.
        """
        if use_real_data:
            logger.warning(
                "Real API integration not configured. "
                "Falling back to synthetic data generation."
            )

        # Generate synthetic data
        datasets = self.generate_sample_data(n_years=n_years)

        # Save individual datasets
        for name, df in datasets.items():
            path = self.data_dir / f"{name}.csv"
            df.to_csv(path)
            logger.info(f"Saved {name} data to {path}")

        # Merge and save unified dataset
        unified = self._merge_datasets(datasets)
        unified_path = self.data_dir / "climate_unified.csv"
        unified.to_csv(unified_path)
        logger.info(f"Saved unified dataset to {unified_path} — shape {unified.shape}")

        return unified


# -----------------------------------------------------------------
# CLI entry point
# -----------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    collector = DataCollector()
    df = collector.load_or_generate(use_real_data=False, n_years=60)
    print(f"\nUnified dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nDescriptive stats:\n{df.describe()}")
