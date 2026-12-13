# -*- coding: utf-8 -*-
"""
Unit Tests for Data Pipeline, Processed Datasets, and Realized Variance Integrity.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


def test_processed_files_exist():
    """Verify that processed parquet and summary files exist on disk."""
    assert Path("data/processed/aapl_daily.parquet").exists()
    assert Path("data/processed/aapl_daily.csv").exists()
    assert Path("data/processed/aapl_weekly.parquet").exists()
    assert Path("data/processed/aapl_weekly.csv").exists()
    assert Path("data/processed/dataset_summary.json").exists()


def test_daily_dataset_schema_and_validity():
    """Verify daily dataset columns, types, and values."""
    df_daily = pd.read_parquet("data/processed/aapl_daily.parquet")

    required_cols = ["Open", "High", "Low", "Close", "Volume", "log_price", "daily_log_return"]
    for col in required_cols:
        assert col in df_daily.columns, f"Missing required daily column: {col}"

    assert not df_daily.index.duplicated().any(), "Daily dataset has duplicate dates!"
    assert df_daily.index.is_monotonic_increasing, "Daily dates are not strictly increasing!"
    assert len(df_daily) >= 6500, f"Expected >= 6500 daily rows, got {len(df_daily)}"

    # Check Close prices are positive
    assert (df_daily["Close"] > 0).all(), "Non-positive close prices found!"

    # Check returns exist and have finite values
    clean_rets = df_daily["daily_log_return"].dropna()
    assert len(clean_rets) == len(df_daily) - 1
    assert np.isfinite(clean_rets).all(), "Non-finite returns found in daily data!"


def test_weekly_dataset_schema_and_realized_variance():
    """Verify weekly dataset columns, W-FRI calendar alignment, and realized variance properties."""
    df_weekly = pd.read_parquet("data/processed/aapl_weekly.parquet")

    required_cols = [
        "open", "high", "low", "close", "volume",
        "trading_days", "last_trading_day",
        "realized_var", "realized_vol", "annualized_realized_vol",
        "log_price", "weekly_log_return",
    ]
    for col in required_cols:
        assert col in df_weekly.columns, f"Missing required weekly column: {col}"

    assert not df_weekly.index.duplicated().any(), "Weekly dataset has duplicate dates!"
    assert df_weekly.index.is_monotonic_increasing, "Weekly dates are not strictly increasing!"
    assert len(df_weekly) >= 1350, f"Expected >= 1350 weekly rows, got {len(df_weekly)}"

    # Check all weekly Fridays
    for dt in df_weekly.index:
        assert dt.weekday() == 4, f"Date {dt} is not a Friday (weekday {dt.weekday()})!"

    # Realized variance must be strictly non-negative and finite
    assert (df_weekly["realized_var"] >= 0).all(), "Negative realized variance found!"
    assert np.isfinite(df_weekly["realized_var"]).all(), "Non-finite realized variance found!"
    assert (df_weekly["trading_days"] >= 1).all(), "Week with 0 trading days found!"


def test_dataset_summary_json():
    """Verify structure and checksum of dataset_summary.json."""
    with open("data/processed/dataset_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    assert "ticker" in summary and summary["ticker"] == "AAPL"
    assert "raw_checksum_sha256" in summary
    assert len(summary["raw_checksum_sha256"]) == 64  # SHA-256 length
    assert summary["daily_dataset"]["observations"] >= 6500
    assert summary["weekly_dataset"]["observations"] >= 1350
    assert summary["weekly_dataset"]["validation"]["duplicate_weeks"] == 0
