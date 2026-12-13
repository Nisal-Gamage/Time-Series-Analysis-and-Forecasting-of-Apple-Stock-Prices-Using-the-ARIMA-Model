# -*- coding: utf-8 -*-
"""
Unit Tests for Expanding-Window Rolling-Origin Generator and Zero Look-Ahead Leakage Guarantee.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.windows import ExpandingWindowGenerator, WindowSplit, create_weekly_window_generator


@pytest.fixture(scope="module")
def sample_weekly_data() -> pd.DataFrame:
    """Fixture providing real or synthetic weekly data for testing."""
    real_path = Path("data/processed/aapl_weekly.parquet")
    if real_path.exists():
        return pd.read_parquet(real_path)

    # Synthetic fallback if processed parquet is not yet built
    dates = pd.date_range("2000-01-07", periods=1000, freq="W-FRI")
    df = pd.DataFrame(
        {
            "close": np.exp(np.cumsum(np.random.normal(0.002, 0.04, 1000))),
            "weekly_log_return": np.random.normal(0.002, 0.04, 1000),
            "realized_var": np.random.gamma(2.0, 0.001, 1000),
        },
        index=dates,
    )
    return df


def test_no_training_window_contains_data_after_origin(sample_weekly_data: pd.DataFrame):
    """
    CRITICAL PROOF TEST:
    Formally proves that across EVERY generated rolling window:
      1. Training dates contain ONLY observations occurring ON OR BEFORE origin_date.
      2. No training observation occurs after origin_date.
      3. All forecast target dates occur strictly AFTER origin_date.
      4. Zero data leakage exists between training and evaluation partitions.
    """
    gen = ExpandingWindowGenerator(
        dates=sample_weekly_data.index,
        init_train_size=min(520, len(sample_weekly_data) // 2),
        refit_every=4,
        horizons=[1, 4, 13],
        step_size=1,
    )

    splits = gen.get_all_splits()
    assert len(splits) > 0, "Generator must produce at least one split."

    for i, w in enumerate(splits):
        # 1. Training set length strictly matches origin_idx + 1
        assert len(w.train_indices) == w.origin_idx + 1, (
            f"Split {i}: train length ({len(w.train_indices)}) does not match origin_idx+1 ({w.origin_idx + 1})."
        )

        # 2. Origin date must be the exact timestamp of the last training observation
        assert w.train_dates[-1] == w.origin_date, (
            f"Split {i}: Last training date {w.train_dates[-1]} != origin_date {w.origin_date}."
        )

        # 3. Maximum training date is never greater than origin date
        max_train_date = w.train_dates.max()
        assert max_train_date <= w.origin_date, (
            f"Split {i}: LOOK-AHEAD ERROR! Max train date {max_train_date} is after origin_date {w.origin_date}."
        )

        # 4. Target dates are strictly greater than origin date and strictly greater than all train dates
        for h, target_date in w.target_dates.items():
            assert target_date > w.origin_date, (
                f"Split {i}, Horizon {h}: Target date {target_date} is not strictly after origin_date {w.origin_date}."
            )
            assert target_date > max_train_date, (
                f"Split {i}, Horizon {h}: Target date {target_date} <= max_train_date {max_train_date}."
            )

        # 5. Target index equals origin_idx + h
        for h, tgt_idx in w.target_indices.items():
            assert tgt_idx == w.origin_idx + h, (
                f"Split {i}, Horizon {h}: Target index {tgt_idx} != origin_idx ({w.origin_idx}) + h ({h})."
            )


def test_expanding_window_strictly_expands(sample_weekly_data: pd.DataFrame):
    """Verifies that the training window strictly expands or never contracts over time."""
    gen = ExpandingWindowGenerator(
        dates=sample_weekly_data.index,
        init_train_size=min(520, len(sample_weekly_data) // 2),
        refit_every=4,
        horizons=[1, 4, 13],
        step_size=1,
    )

    splits = gen.get_all_splits()
    prev_train_len = 0
    for w in splits:
        curr_train_len = len(w.train_indices)
        assert curr_train_len > prev_train_len, "Expanding window training set length must strictly increase."
        prev_train_len = curr_train_len


def test_refit_frequency(sample_weekly_data: pd.DataFrame):
    """Verifies that is_refit is True exactly at the initial origin and every refit_every steps."""
    refit_every = 4
    gen = ExpandingWindowGenerator(
        dates=sample_weekly_data.index,
        init_train_size=min(520, len(sample_weekly_data) // 2),
        refit_every=refit_every,
        horizons=[1, 4, 13],
        step_size=1,
    )

    splits = gen.get_all_splits()
    for step, w in enumerate(splits):
        expected_refit = (step % refit_every == 0)
        assert w.is_refit == expected_refit, (
            f"Step {step}: expected is_refit={expected_refit}, but got {w.is_refit}."
        )


def test_leakage_detector_catches_intentional_tampering():
    """Verifies that WindowSplit.validate_no_leakage() raises AssertionError if lookahead is injected."""
    dates = pd.date_range("2020-01-01", periods=10, freq="D")
    origin_date = dates[4]

    # Tampered training dates that include future date
    tampered_train_dates = dates[:6]  # includes dates[5] which is > origin_date (dates[4])
    tampered_split = WindowSplit(
        origin_idx=4,
        origin_date=origin_date,
        train_indices=np.arange(6),
        train_dates=tampered_train_dates,
        horizons=(1,),
        target_indices={1: 5},
        target_dates={1: dates[5]},
        is_refit=True,
        in_final_test=False,
    )

    with pytest.raises(AssertionError, match="LOOK-AHEAD LEAKAGE"):
        tampered_split.validate_no_leakage()


def test_create_weekly_window_generator_with_config(sample_weekly_data: pd.DataFrame):
    """Verifies factory creation using config.yaml."""
    gen = create_weekly_window_generator(sample_weekly_data, "config.yaml")
    summary = gen.summary()

    assert summary["init_train_size"] == 520
    assert summary["refit_every"] == 4
    assert summary["horizons"] == [1, 4, 13]
    assert summary["total_windows"] > 800
    assert summary["windows_in_final_test"] >= 150
