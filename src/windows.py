# -*- coding: utf-8 -*-
"""
Expanding-Window Rolling-Origin Generator for Financial Time Series.
Strictly eliminates look-ahead bias by guaranteeing that no training window
contains any information occurring on or after its forecast origin date.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class WindowSplit:
    """
    Immutable representation of a single rolling-origin forecast window.
    
    Attributes:
      origin_idx: Integer index of the forecast origin in the series (last training point).
      origin_date: Timestamp of the observation at origin_idx.
      train_indices: 1D integer array [0, 1, ..., origin_idx] indexing the training set.
      train_dates: DatetimeIndex of all training observations (all <= origin_date).
      horizons: List of forecast horizons (e.g. [1, 4, 13]).
      target_indices: Dict mapping horizon h -> integer index (origin_idx + h).
      target_dates: Dict mapping horizon h -> target timestamp.
      is_refit: Boolean flag indicating if heavy model re-estimation is required at this origin.
      in_final_test: Boolean flag indicating if this origin falls within the final holdout test era.
    """
    origin_idx: int
    origin_date: pd.Timestamp
    train_indices: np.ndarray
    train_dates: pd.DatetimeIndex
    horizons: Tuple[int, ...]
    target_indices: Dict[int, int]
    target_dates: Dict[int, pd.Timestamp]
    is_refit: bool
    in_final_test: bool

    def validate_no_leakage(self) -> None:
        """
        Rigorous assertions proving zero look-ahead bias.
        Raises AssertionError if any training date is >= any target date
        or strictly > origin_date.
        """
        assert len(self.train_dates) > 0, "Training set cannot be empty."
        max_train_date = self.train_dates.max()

        # Rule 1: No training point may exceed origin date
        assert max_train_date <= self.origin_date, (
            f"LOOK-AHEAD LEAKAGE: max(train_dates)={max_train_date} is after origin_date={self.origin_date}"
        )

        # Rule 2: All target dates must be strictly after the origin date
        for h, t_date in self.target_dates.items():
            assert t_date > self.origin_date, (
                f"LOOK-AHEAD LEAKAGE: target_date={t_date} for horizon={h} is not after origin_date={self.origin_date}"
            )
            assert t_date > max_train_date, (
                f"LOOK-AHEAD LEAKAGE: target_date={t_date} is not strictly greater than max_train_date={max_train_date}"
            )


class ExpandingWindowGenerator:
    """
    Generates expanding-window rolling-origin splits across time series data.
    
    Parameters:
      dates: DatetimeIndex or sequence of timestamps of length N.
      init_train_size: Minimum initial training size (e.g. 520 weeks).
      refit_every: Interval in steps between full model parameter refits (e.g. 4 weeks).
      horizons: Sequence of forecast horizons (e.g. [1, 4, 13]).
      step_size: Step size between consecutive forecast origins (default 1).
      final_test_years: Number of trailing years designated as the final test set (default 3).
    """

    def __init__(
        self,
        dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
        init_train_size: int = 520,
        refit_every: int = 4,
        horizons: Sequence[int] = (1, 4, 13),
        step_size: int = 1,
        final_test_years: int = 3,
    ):
        self.dates = pd.DatetimeIndex(dates)
        self.n_obs = len(self.dates)
        self.init_train_size = int(init_train_size)
        self.refit_every = int(refit_every)
        self.horizons = tuple(sorted(int(h) for h in horizons))
        self.step_size = int(step_size)
        self.final_test_years = int(final_test_years)

        if not self.dates.is_monotonic_increasing:
            raise ValueError("Time series dates must be strictly monotonically increasing.")
        if self.dates.has_duplicates:
            raise ValueError("Time series dates must not contain duplicate values.")
        if self.init_train_size < 10:
            raise ValueError(f"init_train_size ({init_train_size}) must be at least 10 observations.")
        if self.n_obs <= self.init_train_size + min(self.horizons):
            raise ValueError(
                f"Total observations ({self.n_obs}) is insufficient for init_train_size={init_train_size} "
                f"and minimum horizon={min(self.horizons)}."
            )

        # Compute cutoff date for the final test period
        final_date = self.dates.max()
        # Approx: final_test_years * 52 weeks or calendar years
        self.final_test_start_date = final_date - pd.DateOffset(years=self.final_test_years)

    def generate_origins(self) -> List[int]:
        """
        Determines the valid origin indices.
        Origin index t ranges from (init_train_size - 1) to (n_obs - min(horizons) - 1).
        """
        min_h = min(self.horizons)
        start_origin = self.init_train_size - 1
        end_origin = self.n_obs - min_h  # so origin + min_h <= n_obs - 1

        origins = list(range(start_origin, end_origin, self.step_size))
        return origins

    def split_generator(self) -> Generator[WindowSplit, None, None]:
        """Generator yielding validated WindowSplit objects sequentially."""
        origins = self.generate_origins()
        start_origin = self.init_train_size - 1

        for origin_idx in origins:
            origin_date = self.dates[origin_idx]
            train_idx = np.arange(0, origin_idx + 1, dtype=int)
            train_dates = self.dates[: origin_idx + 1]

            target_indices: Dict[int, int] = {}
            target_dates: Dict[int, pd.Timestamp] = {}

            for h in self.horizons:
                tgt_idx = origin_idx + h
                if tgt_idx < self.n_obs:
                    target_indices[h] = tgt_idx
                    target_dates[h] = self.dates[tgt_idx]

            # Re-estimation flag: True at first origin and every `refit_every` steps thereafter
            step_from_start = origin_idx - start_origin
            is_refit = (step_from_start % self.refit_every == 0)

            # In final test era flag
            in_final_test = (origin_date >= self.final_test_start_date)

            window = WindowSplit(
                origin_idx=origin_idx,
                origin_date=origin_date,
                train_indices=train_idx,
                train_dates=train_dates,
                horizons=self.horizons,
                target_indices=target_indices,
                target_dates=target_dates,
                is_refit=is_refit,
                in_final_test=in_final_test,
            )

            # Enforce zero leakage assertion
            window.validate_no_leakage()
            yield window

    def get_all_splits(self) -> List[WindowSplit]:
        """Returns all splits as a list."""
        return list(self.split_generator())

    def summary(self) -> Dict[str, Any]:
        """Returns structural telemetry and descriptive statistics of the rolling windows."""
        splits = self.get_all_splits()
        refit_count = sum(1 for w in splits if w.is_refit)
        test_count = sum(1 for w in splits if w.in_final_test)

        return {
            "total_observations": self.n_obs,
            "series_start_date": str(self.dates.min().date()),
            "series_end_date": str(self.dates.max().date()),
            "init_train_size": self.init_train_size,
            "refit_every": self.refit_every,
            "horizons": list(self.horizons),
            "step_size": self.step_size,
            "total_windows": len(splits),
            "total_refits": refit_count,
            "first_origin_date": str(splits[0].origin_date.date()),
            "last_origin_date": str(splits[-1].origin_date.date()),
            "final_test_start_date": str(self.final_test_start_date.date()),
            "windows_in_final_test": test_count,
            "initial_train_date_span": f"{splits[0].train_dates.min().date()} to {splits[0].train_dates.max().date()}",
            "final_train_date_span": f"{splits[-1].train_dates.min().date()} to {splits[-1].train_dates.max().date()}",
        }


def create_weekly_window_generator(
    weekly_df: pd.DataFrame,
    config_path: str = "config.yaml",
) -> ExpandingWindowGenerator:
    """Convenience factory creating ExpandingWindowGenerator from config.yaml and weekly DataFrame."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    win_cfg = cfg.get("windows", {}).get("weekly", {})
    init_train_weeks = win_cfg.get("init_train_weeks", 520)
    refit_every_weeks = win_cfg.get("refit_every_weeks", 4)
    horizons = win_cfg.get("horizons", [1, 4, 13])
    final_test_years = win_cfg.get("final_test_years", 3)

    return ExpandingWindowGenerator(
        dates=weekly_df.index,
        init_train_size=init_train_weeks,
        refit_every=refit_every_weeks,
        horizons=horizons,
        step_size=1,
        final_test_years=final_test_years,
    )


if __name__ == "__main__":
    import json
    weekly_path = "data/processed/aapl_weekly.parquet"
    if Path(weekly_path).exists():
        df_w = pd.read_parquet(weekly_path)
        gen = create_weekly_window_generator(df_w)
        summ = gen.summary()
        print("Weekly Expanding-Window Generator Summary:")
        print(json.dumps(summ, indent=2))
    else:
        print(f"File {weekly_path} not found. Please run data pipeline first.")
