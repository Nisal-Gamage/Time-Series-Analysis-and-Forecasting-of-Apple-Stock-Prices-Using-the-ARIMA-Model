# -*- coding: utf-8 -*-
"""
Track A Econometric Walk-Forward Forecasting Engine (M1, M2, M3, M4, M5, M6).
Executes expanding-window rolling-origin forecasts across all 156 test origins:
  - M1: Random Walk with Drift
  - M2: Original SARIMA(0,1,1)x(0,1,1)52 on Prices (Induwara 2026 Replication)
  - M3: ARIMA on Log Returns
  - M4: ETS / Holt-Winters Exponential Smoothing
  - M5: ARIMA–sGARCH-t (Symmetric GARCH with Student-t innovations)
  - M6: ARIMA–EGARCH Skew-t (Asymmetric Volatility with Hansen Skewed-t)

Strict zero-leakage protocol:
  - Models estimated strictly on observations up to origin date (t <= origin).
  - Standard parquet forecast schema matching CONTEXT.md with checkpointing.
"""

import copy
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from arch import arch_model
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
import yaml

from src.models_ml import compute_empirical_quantiles
from src.windows import WindowSplit, create_weekly_window_generator

logger = logging.getLogger("engine_econometric")


def setup_logger(log_file: str = "logs/engine_econometric.log") -> logging.Logger:
    """Configures logger writing to stdout and rotating log file."""
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    log = logging.getLogger("engine_econometric")
    log.setLevel(logging.INFO)
    if not log.handlers:
        c_handler = logging.StreamHandler(sys.stdout)
        c_format = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s")
        c_handler.setFormatter(c_format)
        log.addHandler(c_handler)

        f_handler = logging.FileHandler(log_path, encoding="utf-8")
        f_handler.setFormatter(c_format)
        log.addHandler(f_handler)

    return log


class TrackAForecaster:
    """
    Manages expanding-window walk-forward forecasting for econometric models M1 to M6.
    """

    def __init__(self, config_path: str = "config.yaml"):
        setup_logger("logs/engine_econometric.log")
        self.config_path = config_path
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.df_weekly = pd.read_parquet(self.cfg["data"]["weekly_processed_parquet"])
        self.horizons = self.cfg["windows"]["weekly"]["horizons"]
        self.refit_every = int(self.cfg["windows"]["weekly"].get("refit_every_weeks", 4))

        self.results_dir = Path(self.cfg["paths"]["forecasts_dir"])
        self.checkpoints_dir = self.results_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Initialized TrackAForecaster | Horizons: {self.horizons} | Refit Every: {self.refit_every} weeks")

    def get_test_windows(self) -> List[WindowSplit]:
        """Retrieves all WindowSplit objects for the final test era."""
        win_gen = create_weekly_window_generator(self.df_weekly, self.config_path)
        all_splits = list(win_gen.split_generator())
        return [s for s in all_splits if s.in_final_test]

    def _forecast_m1(self, split: WindowSplit) -> Dict[int, Tuple[float, float, np.ndarray]]:
        """M1: Random Walk with Drift."""
        train_df = self.df_weekly.loc[split.train_dates]
        returns = train_df["weekly_log_return"].dropna().values

        drift = float(np.mean(returns))
        sample_var = float(np.var(returns, ddof=1))
        resid = returns - drift
        std_resid = resid / np.sqrt(sample_var)

        step_forecasts = {}
        for h in self.horizons:
            step_forecasts[h] = (drift, sample_var, std_resid)
        return step_forecasts

    def _forecast_m2(
        self,
        split: WindowSplit,
        cached_model_res: Optional[Any],
        last_refit_idx: int,
    ) -> Tuple[Dict[int, Tuple[float, float, np.ndarray]], Any, int]:
        """M2: Original SARIMA(0,1,1)x(0,1,1)52 on Prices."""
        train_df = self.df_weekly.loc[split.train_dates]
        prices = train_df["close"]

        # Refit SARIMA every 26 weeks or first window to manage computation time
        needs_refit = (cached_model_res is None) or ((split.origin_idx - last_refit_idx) >= 26)

        if needs_refit:
            mod = SARIMAX(
                prices,
                order=(0, 1, 1),
                seasonal_order=(0, 1, 1, 52),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = mod.fit(disp=False, maxiter=50)
            cached_model_res = res
            last_refit_idx = split.origin_idx
        else:
            # Filter forward without full re-estimation
            cached_model_res = cached_model_res.apply(prices, refit=False)

        max_h = max(self.horizons)
        price_forecasts = cached_model_res.forecast(steps=max_h).values

        # Convert price forecasts to log returns relative to P_t and P_{t+h-1}
        P_t = prices.iloc[-1]
        ret_forecasts = {}
        prev_p = P_t
        for h_step in range(1, max_h + 1):
            cur_p = price_forecasts[h_step - 1]
            # Ensure price forecast is positive
            cur_p = max(cur_p, 0.01)
            f_ret = float(np.log(cur_p / prev_p))
            ret_forecasts[h_step] = f_ret
            prev_p = cur_p

        # In-sample return residuals
        fitted_prices = cached_model_res.fittedvalues
        valid_fitted = fitted_prices.iloc[53:]  # Skip initialization differencing lag
        valid_actual = prices.loc[valid_fitted.index]
        return_actual = np.log(valid_actual / valid_actual.shift(1)).dropna()
        return_fitted = np.log(valid_fitted / valid_actual.shift(1)).dropna()
        common_idx = return_actual.index.intersection(return_fitted.index)

        resid_returns = (return_actual.loc[common_idx] - return_fitted.loc[common_idx]).values
        var_fc = float(np.var(resid_returns, ddof=1)) if len(resid_returns) > 10 else 0.001
        std_resid = resid_returns / np.sqrt(max(var_fc, 1e-6))

        step_forecasts = {}
        for h in self.horizons:
            step_forecasts[h] = (ret_forecasts[h], var_fc, std_resid)

        return step_forecasts, cached_model_res, last_refit_idx

    def _forecast_m3(self, split: WindowSplit) -> Dict[int, Tuple[float, float, np.ndarray]]:
        """M3: ARIMA on Log Returns."""
        train_df = self.df_weekly.loc[split.train_dates]
        returns = train_df["weekly_log_return"].dropna()

        # Fit ARIMA(1,0,1) with mean
        mod = ARIMA(returns, order=(1, 0, 1), trend="c")
        res = mod.fit()

        max_h = max(self.horizons)
        fc_res = res.get_forecast(steps=max_h)
        fc_means = fc_res.predicted_mean.values
        fc_vars = fc_res.var_pred_mean.values

        resid = res.resid.values
        resid_std = float(np.std(resid, ddof=1))
        std_resid = resid / max(resid_std, 1e-6)

        step_forecasts = {}
        for h in self.horizons:
            mean_h = float(fc_means[h - 1])
            var_h = float(fc_vars[h - 1])
            step_forecasts[h] = (mean_h, var_h, std_resid)
        return step_forecasts

    def _forecast_m4(self, split: WindowSplit) -> Dict[int, Tuple[float, float, np.ndarray]]:
        """M4: ETS / Holt-Winters Exponential Smoothing on Log Prices."""
        train_df = self.df_weekly.loc[split.train_dates]
        log_prices = train_df["log_price"]

        mod = ExponentialSmoothing(log_prices, trend="add", damped_trend=True)
        res = mod.fit()

        max_h = max(self.horizons)
        log_p_forecasts = res.forecast(steps=max_h).values

        # Convert to returns
        prev_log_p = log_prices.iloc[-1]
        step_returns = []
        for h_step in range(max_h):
            cur_log_p = log_p_forecasts[h_step]
            step_returns.append(float(cur_log_p - prev_log_p))
            prev_log_p = cur_log_p

        # Residuals on return scale
        fitted_returns = np.diff(np.concatenate([[log_prices.iloc[0]], res.fittedvalues.values]))
        actual_returns = train_df["weekly_log_return"].fillna(0).values
        resid = actual_returns - fitted_returns
        var_fc = float(np.var(resid, ddof=1))
        std_resid = resid / np.sqrt(max(var_fc, 1e-6))

        step_forecasts = {}
        for h in self.horizons:
            step_forecasts[h] = (step_returns[h - 1], var_fc, std_resid)
        return step_forecasts

    def _forecast_m5(self, split: WindowSplit) -> Dict[int, Tuple[float, float, np.ndarray]]:
        """M5: ARIMA–sGARCH-t (Standard GARCH with Student-t)."""
        train_df = self.df_weekly.loc[split.train_dates]
        r_pct = train_df["weekly_log_return"].dropna() * 100.0

        am = arch_model(r_pct, mean="AR", lags=1, vol="GARCH", p=1, o=0, q=1, dist="t")
        res = am.fit(disp="off", cov_type="robust")

        max_h = max(self.horizons)
        fc = res.forecast(horizon=max_h)
        fc_means = fc.mean.iloc[-1].values / 100.0
        fc_vars = fc.variance.iloc[-1].values / 10000.0

        std_resid = res.std_resid.dropna().values

        step_forecasts = {}
        for h in self.horizons:
            step_forecasts[h] = (float(fc_means[h - 1]), float(fc_vars[h - 1]), std_resid)
        return step_forecasts

    def _forecast_m6(self, split: WindowSplit) -> Dict[int, Tuple[float, float, np.ndarray]]:
        """M6: ARIMA–EGARCH Skew-t (Asymmetric Volatility with Hansen Skewed-t)."""
        train_df = self.df_weekly.loc[split.train_dates]
        r_pct = train_df["weekly_log_return"].dropna() * 100.0

        am = arch_model(r_pct, mean="AR", lags=1, vol="EGARCH", p=1, o=1, q=1, dist="skewt")
        res = am.fit(disp="off", cov_type="robust")

        max_h = max(self.horizons)
        # Simulation method required for EGARCH horizon > 1
        fc = res.forecast(horizon=max_h, method="simulation", simulations=1000)
        fc_means = fc.mean.iloc[-1].values / 100.0
        fc_vars = fc.variance.iloc[-1].values / 10000.0

        std_resid = res.std_resid.dropna().values

        step_forecasts = {}
        for h in self.horizons:
            step_forecasts[h] = (float(fc_means[h - 1]), float(fc_vars[h - 1]), std_resid)
        return step_forecasts

    def run_model(self, model_id: str, splits: List[WindowSplit]) -> pd.DataFrame:
        """
        Executes rolling-origin forecast for a given econometric model ID.
        Saves output to parquet adhering strictly to schema.
        """
        logger.info(f"Starting {model_id} walk-forward across {len(splits)} test origins...")
        ckpt_file = self.checkpoints_dir / f"{model_id}.parquet"
        existing_records = []
        completed_origins = set()

        if ckpt_file.exists():
            try:
                df_existing = pd.read_parquet(ckpt_file)
                if not df_existing.empty:
                    completed_origins = set(df_existing["origin_date"].astype(str).unique())
                    existing_records = df_existing.to_dict(orient="records")
                    logger.info(f"Loaded {len(existing_records)} existing records from checkpoint: {ckpt_file.name}")
            except Exception as e:
                logger.warning(f"Could not read checkpoint {ckpt_file}: {e}")

        new_records = []

        # State cache for M2
        m2_res = None
        m2_last_refit = -9999

        for split_i, split in enumerate(splits):
            origin_str = split.origin_date.strftime("%Y-%m-%d")
            if origin_str in completed_origins:
                continue

            # Generate model-specific forecast for all target horizons
            if model_id == "M1":
                step_forecasts = self._forecast_m1(split)
            elif model_id == "M2":
                step_forecasts, m2_res, m2_last_refit = self._forecast_m2(split, m2_res, m2_last_refit)
            elif model_id == "M3":
                step_forecasts = self._forecast_m3(split)
            elif model_id == "M4":
                step_forecasts = self._forecast_m4(split)
            elif model_id == "M5":
                step_forecasts = self._forecast_m5(split)
            elif model_id == "M6":
                step_forecasts = self._forecast_m6(split)
            else:
                raise ValueError(f"Unknown model_id: {model_id}")

            for h in self.horizons:
                if h not in split.target_dates:
                    continue

                tgt_date = split.target_dates[h]
                tgt_str = tgt_date.strftime("%Y-%m-%d")

                if tgt_date in self.df_weekly.index:
                    y_true = float(self.df_weekly.loc[tgt_date, "weekly_log_return"])
                else:
                    y_true = np.nan

                mean_fc, var_fc, std_resid = step_forecasts[h]

                # Compute empirical quantiles & intervals
                quantiles = compute_empirical_quantiles(
                    std_residuals=std_resid,
                    mean_forecast=mean_fc,
                    var_forecast=var_fc,
                )

                # For deterministic models, emit seed=0 (ensemble/deterministic) and seed=1
                for seed_val in [0, 1]:
                    record = {
                        "model": model_id,
                        "seed": int(seed_val),
                        "origin_date": origin_str,
                        "target_date": tgt_str,
                        "horizon": int(h),
                        "y_true": y_true,
                        "mean_fc": mean_fc,
                        "var_fc": var_fc,
                        "lo95": quantiles["lo95"],
                        "hi95": quantiles["hi95"],
                        "lo80": quantiles["lo80"],
                        "hi80": quantiles["hi80"],
                        "q05": quantiles["q05"],
                        "q01": quantiles["q01"],
                        "es05": quantiles["es05"],
                        "es01": quantiles["es01"],
                    }
                    new_records.append(record)

            if (split_i + 1) % 20 == 0 or (split_i + 1) == len(splits):
                all_current = existing_records + new_records
                pd.DataFrame(all_current).to_parquet(ckpt_file, index=False)
                logger.info(f"  [{model_id}] Progress: {split_i + 1}/{len(splits)} origins processed.")

        all_records = existing_records + new_records
        df_master = pd.DataFrame(all_records)
        df_master = df_master.sort_values(by=["origin_date", "horizon", "seed"]).reset_index(drop=True)

        output_path = self.results_dir / f"{model_id}.parquet"
        df_master.to_parquet(output_path, index=False)
        logger.info(f"Master forecast file for {model_id} written successfully: {output_path} ({len(df_master)} rows)")
        return df_master

    def run_all_track_a(self) -> Dict[str, pd.DataFrame]:
        """Runs all Track A econometric forecast engines: M1 to M6."""
        logger.info("=" * 70)
        logger.info("EXECUTING TRACK A ECONOMETRIC FORECAST ENGINES (M1, M2, M3, M4, M5, M6)")
        logger.info("=" * 70)

        test_splits = self.get_test_windows()
        logger.info(f"Test evaluation period: {len(test_splits)} origins ({test_splits[0].origin_date.strftime('%Y-%m-%d')} to {test_splits[-1].origin_date.strftime('%Y-%m-%d')})")

        models = ["M1", "M2", "M3", "M4", "M5", "M6"]
        results = {}

        for m in models:
            t_start = time.perf_counter()
            df_m = self.run_model(m, test_splits)
            results[m] = df_m
            elapsed = time.perf_counter() - t_start
            logger.info(f"Model {m} completed in {elapsed:.1f}s ({elapsed / 60.0:.2f} min).")

        logger.info("=" * 70)
        logger.info("ALL TRACK A MODELS (M1–M6) SUCCESSFULLY COMPLETED")
        logger.info("=" * 70)
        return results


def main():
    forecaster = TrackAForecaster("config.yaml")
    forecaster.run_all_track_a()


if __name__ == "__main__":
    main()
