# -*- coding: utf-8 -*-
"""
Data Acquisition, Validation, and Processing Pipeline for AAPL Stock Data.
Downloads historical prices, caches raw CSV with SHA-256 integrity checksum,
computes daily log returns, weekly W-FRI aggregations, and weekly realized variance.
"""

from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yaml
import yfinance as yf

# Configure logger
logger = logging.getLogger("data_pipeline")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def compute_sha256(filepath: str | Path) -> str:
    """Computes SHA-256 checksum of a file for integrity and reproducibility tracking."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_raw_yfinance(
    ticker: str = "AAPL",
    start_date: str = "2000-01-03",
    end_date: str = "2025-12-12",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """
    Downloads historical market data using yfinance (auto_adjust=True).
    Includes direct Yahoo Finance Chart API fallback in case of Yahoo cookie issues.
    """
    # yfinance uses exclusive end date, so add 1 day to ensure end_date is included
    end_dt = pd.to_datetime(end_date) + pd.Timedelta(days=1)
    end_str = end_dt.strftime("%Y-%m-%d")

    logger.info(f"Attempting download for {ticker} ({start_date} to {end_date}) via yfinance...")
    df = pd.DataFrame()
    try:
        df = yf.download(
            ticker,
            start=start_date,
            end=end_str,
            auto_adjust=auto_adjust,
            progress=False,
        )
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    except Exception as exc:
        logger.warning(f"yfinance download encountered error: {exc}. Trying fallback chart API...")

    if df.empty or len(df) == 0:
        logger.info("Using robust direct Yahoo Finance API fallback...")
        p1 = int(pd.to_datetime(start_date).timestamp())
        p2 = int(end_dt.timestamp())
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={p1}&period2={p2}&interval=1d"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        chart_result = resp.json()["chart"]["result"][0]
        timestamps = chart_result["timestamp"]
        quotes = chart_result["indicators"]["quote"][0]
        adjclose = chart_result["indicators"].get("adjclose", [{}])[0].get("adjclose", quotes["close"])

        dates = pd.to_datetime(timestamps, unit="s").tz_localize("UTC").tz_convert("America/New_York").date
        df = pd.DataFrame(
            {
                "Open": quotes["open"],
                "High": quotes["high"],
                "Low": quotes["low"],
                "Close": quotes["close"],
                "Adj Close": adjclose,
                "Volume": quotes["volume"],
            },
            index=pd.to_datetime(dates),
        )
        if auto_adjust:
            ratio = df["Adj Close"] / df["Close"]
            df["Open"] = df["Open"] * ratio
            df["High"] = df["High"] * ratio
            df["Low"] = df["Low"] * ratio
            df["Close"] = df["Adj Close"]
            df = df.drop(columns=["Adj Close"])

    # Ensure index is standard DatetimeIndex without timezone and named Date
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    df = df.sort_index()

    # Filter strictly within [start_date, end_date]
    df = df.loc[pd.to_datetime(start_date) : pd.to_datetime(end_date)].copy()
    logger.info(f"Successfully retrieved {len(df)} daily observations ({df.index.min().date()} to {df.index.max().date()}).")
    return df


def cache_raw_data(
    df: pd.DataFrame,
    ticker: str,
    raw_csv_path: str | Path,
    metadata_path: str | Path,
) -> Dict[str, Any]:
    """Caches raw DataFrame to CSV and writes metadata JSON with SHA-256 checksum."""
    raw_csv_path = Path(raw_csv_path)
    metadata_path = Path(metadata_path)
    raw_csv_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(raw_csv_path, index=True)
    checksum = compute_sha256(raw_csv_path)

    metadata = {
        "ticker": ticker,
        "download_timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "start_date": str(df.index.min().date()),
        "end_date": str(df.index.max().date()),
        "row_count": len(df),
        "columns": df.columns.tolist(),
        "sha256_checksum": checksum,
        "source": "Yahoo Finance (auto_adjust=True)",
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Raw data cached to {raw_csv_path} (SHA-256: {checksum[:12]}...)")
    return metadata


def build_daily_dataset(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Constructs the processed daily dataset:
      - Daily log returns: r_t = ln(Close_t / Close_{t-1})
      - Log prices: ln(Close_t)
      - Validation checks: duplicates, missing values, extreme single-day moves (> 30%).
    """
    daily = df_raw[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Validation: duplicates
    dup_count = int(daily.index.duplicated().sum())
    if dup_count > 0:
        logger.warning(f"Found {dup_count} duplicate dates in raw data. Removing duplicates...")
        daily = daily[~daily.index.duplicated(keep="first")]

    # Log prices & daily log returns
    daily["log_price"] = np.log(daily["Close"])
    daily["daily_log_return"] = np.log(daily["Close"] / daily["Close"].shift(1))
    daily["pct_change"] = daily["Close"].pct_change()

    # Validation: missing values in Close
    missing_close = int(daily["Close"].isna().sum())

    # Validation: extreme single-day moves (> 30%)
    extreme_mask = daily["daily_log_return"].abs() > 0.30
    extreme_moves = []
    if extreme_mask.sum() > 0:
        for dt, row in daily[extreme_mask].iterrows():
            move_info = {
                "date": str(dt.date()),
                "prev_close": float(daily["Close"].shift(1).loc[dt]),
                "close": float(row["Close"]),
                "daily_log_return": float(row["daily_log_return"]),
                "pct_change": float(row["pct_change"]),
            }
            extreme_moves.append(move_info)
            logger.warning(f"Extreme single-day move (>30%) on {move_info['date']}: {move_info['pct_change']*100:.2f}%")
    else:
        logger.info("Validation passed: No single-day moves exceeding ±30% detected.")

    validation_summary = {
        "total_daily_rows": len(daily),
        "start_date": str(daily.index.min().date()),
        "end_date": str(daily.index.max().date()),
        "duplicate_dates_found": dup_count,
        "missing_close_values": missing_close,
        "extreme_moves_count": len(extreme_moves),
        "extreme_moves_details": extreme_moves,
    }

    return daily, validation_summary


def build_weekly_dataset(df_daily: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Constructs the processed weekly dataset aligned to Friday (W-FRI):
      - Calendar week grouping ending Friday
      - Picks the last trading day's close of each week (handles market holidays)
      - Weekly log price: ln(Close_w)
      - Weekly log return: ln(Close_w / Close_{w-1})
      - Weekly realized variance: sum of squared daily log returns in that week
      - Realized volatility: sqrt(realized_variance)
      - Annualized realized volatility: sqrt(52 * realized_variance)
    """
    df_sorted = df_daily.sort_index().copy()

    # Group by week ending on Friday (W-FRI)
    resampler = df_sorted.resample("W-FRI")

    weekly = pd.DataFrame()
    weekly["open"] = resampler["Open"].first()
    weekly["high"] = resampler["High"].max()
    weekly["low"] = resampler["Low"].min()
    weekly["close"] = resampler["Close"].last()
    weekly["volume"] = resampler["Volume"].sum()
    weekly["trading_days"] = resampler["Close"].count()

    # Capture actual last trading day in case Friday was a market holiday
    df_sorted["trade_date_str"] = df_sorted.index.strftime("%Y-%m-%d")
    weekly["last_trading_day"] = df_sorted["trade_date_str"].resample("W-FRI").last()

    # Realized variance = sum of squared daily log returns within the week
    weekly["realized_var"] = resampler["daily_log_return"].apply(lambda grp: np.sum(grp.dropna() ** 2))
    weekly["realized_vol"] = np.sqrt(weekly["realized_var"])
    weekly["annualized_realized_vol"] = np.sqrt(52 * weekly["realized_var"])

    # Drop any weeks with 0 trading days (e.g., historical exchange closure or gap)
    weekly = weekly[weekly["trading_days"] > 0].copy()

    # Weekly log price and log returns
    weekly["log_price"] = np.log(weekly["close"])
    weekly["weekly_log_return"] = np.log(weekly["close"] / weekly["close"].shift(1))

    # Weekly validation
    dup_weeks = int(weekly.index.duplicated().sum())
    missing_close_weekly = int(weekly["close"].isna().sum())

    weekly_validation = {
        "total_weekly_rows": len(weekly),
        "start_friday": str(weekly.index.min().date()),
        "end_friday": str(weekly.index.max().date()),
        "duplicate_weeks": dup_weeks,
        "missing_weekly_closes": missing_close_weekly,
        "mean_trading_days_per_week": float(weekly["trading_days"].mean()),
        "weeks_with_4_or_fewer_trading_days": int((weekly["trading_days"] < 5).sum()),
    }

    return weekly, weekly_validation


def process_pipeline(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Full data pipeline execution:
      1. Load config
      2. Download raw AAPL data (with checksum & cache)
      3. Build processed daily dataset
      4. Build processed weekly dataset (W-FRI + Realized Variance)
      5. Save Parquet and CSV files
      6. Output dataset_summary.json
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    ticker = data_cfg.get("ticker", "AAPL")
    start_date = data_cfg.get("start_date", "2000-01-03")
    end_date = data_cfg.get("end_date", "2025-12-12")
    auto_adjust = data_cfg.get("auto_adjust", True)

    raw_file = Path(data_cfg.get("raw_file", f"data/raw/{ticker}_{start_date}_{end_date}_raw.csv"))
    metadata_file = Path(data_cfg.get("metadata_file", f"data/raw/{ticker}_metadata.json"))

    # 1. Download & Cache
    if raw_file.exists() and metadata_file.exists():
        logger.info(f"Loading existing raw cache from {raw_file}...")
        df_raw = pd.read_csv(raw_file, index_col=0, parse_dates=True)
        checksum = compute_sha256(raw_file)
        with open(metadata_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["sha256_checksum"] = checksum
    else:
        df_raw = download_raw_yfinance(
            ticker=ticker,
            start_date=start_date,
            end_date=end_date,
            auto_adjust=auto_adjust,
        )
        meta = cache_raw_data(df_raw, ticker, raw_file, metadata_file)

    # 2. Build Daily
    df_daily, daily_val = build_daily_dataset(df_raw)

    # 3. Build Weekly
    df_weekly, weekly_val = build_weekly_dataset(df_daily)

    # 4. Save Processed Datasets (both Parquet and CSV)
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    processed_dir.mkdir(parents=True, exist_ok=True)

    daily_parquet = Path(data_cfg.get("daily_processed_parquet", processed_dir / "aapl_daily.parquet"))
    daily_csv = Path(data_cfg.get("daily_processed_csv", processed_dir / "aapl_daily.csv"))
    weekly_parquet = Path(data_cfg.get("weekly_processed_parquet", processed_dir / "aapl_weekly.parquet"))
    weekly_csv = Path(data_cfg.get("weekly_processed_csv", processed_dir / "aapl_weekly.csv"))

    df_daily.to_parquet(daily_parquet)
    df_daily.to_csv(daily_csv, index=True)

    df_weekly.to_parquet(weekly_parquet)
    df_weekly.to_csv(weekly_csv, index=True)

    logger.info(f"Saved processed daily dataset to {daily_parquet} and {daily_csv}")
    logger.info(f"Saved processed weekly dataset to {weekly_parquet} and {weekly_csv}")

    # 5. Dataset Summary Metrics
    clean_weekly_ret = df_weekly["weekly_log_return"].dropna()
    clean_daily_ret = df_daily["daily_log_return"].dropna()

    summary = {
        "project": cfg["project"]["title"],
        "ticker": ticker,
        "sample_period": {
            "start_date": start_date,
            "end_date": end_date,
        },
        "raw_checksum_sha256": meta["sha256_checksum"],
        "daily_dataset": {
            "observations": len(df_daily),
            "start": str(df_daily.index.min().date()),
            "end": str(df_daily.index.max().date()),
            "mean_log_return": float(clean_daily_ret.mean()),
            "std_log_return": float(clean_daily_ret.std()),
            "annualized_volatility": float(clean_daily_ret.std() * np.sqrt(252)),
            "skewness": float(clean_daily_ret.skew()),
            "kurtosis": float(clean_daily_ret.kurtosis()),
            "validation": daily_val,
        },
        "weekly_dataset": {
            "observations": len(df_weekly),
            "start_friday": str(df_weekly.index.min().date()),
            "end_friday": str(df_weekly.index.max().date()),
            "mean_weekly_log_return": float(clean_weekly_ret.mean()),
            "std_weekly_log_return": float(clean_weekly_ret.std()),
            "annualized_volatility": float(clean_weekly_ret.std() * np.sqrt(52)),
            "mean_realized_var": float(df_weekly["realized_var"].mean()),
            "mean_realized_vol_annualized": float(df_weekly["annualized_realized_vol"].mean()),
            "skewness": float(clean_weekly_ret.skew()),
            "kurtosis": float(clean_weekly_ret.kurtosis()),
            "validation": weekly_val,
        },
    }

    summary_file = Path(data_cfg.get("summary_file", processed_dir / "dataset_summary.json"))
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Dataset summary successfully compiled at {summary_file}")
    return summary


if __name__ == "__main__":
    summary = process_pipeline("config.yaml")
    print(json.dumps(summary, indent=2))
