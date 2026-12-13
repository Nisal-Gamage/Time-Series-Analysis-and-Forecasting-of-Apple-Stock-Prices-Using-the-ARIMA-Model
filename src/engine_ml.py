# -*- coding: utf-8 -*-
"""
Track B Machine Learning & Hybrid Walk-Forward Forecasting Engine (M7, M8, M9).
Executes expanding-window rolling-origin forecasts across multiple seeds:
  - M7: Multi-Task LSTM on weekly market features
  - M8: ARIMA–LSTM 2-stage hybrid
  - M9: GARCH–LSTM volatility-conditioned hybrid

Adheres to:
  - Time-ordered validation (last 15% of training window) with early stopping
  - Scaler fitted strictly on the training partition
  - Frozen hyperparameters from config.yaml
  - Retrain every 26 weeks; filter state in between
  - Standard parquet forecast schema with seed ensemble rows (seed=0)
  - Full checkpointing and resume capability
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
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
import torch
import yaml

from src.models_ml import (
    FeatureBuilder,
    MultiTaskLSTM,
    compute_empirical_quantiles,
    create_sequences,
    set_seed,
    train_lstm,
)
from src.windows import ExpandingWindowGenerator, WindowSplit, create_weekly_window_generator

logger = logging.getLogger("engine_ml")


def setup_logger(log_file: str = "logs/engine_ml.log") -> logging.Logger:
    """Configures logger writing to stdout and rotating log file."""
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    log = logging.getLogger("engine_ml")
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


class TrackBForecaster:
    """
    Manages the walk-forward simulation, state filtering, and forecast generation
    for Track B models (M7, M8, M9).
    """

    def __init__(self, config_path: str = "config.yaml"):
        setup_logger("logs/engine_ml.log")
        self.config_path = config_path
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.df_weekly = pd.read_parquet(self.cfg["data"]["weekly_processed_parquet"])
        self.seeds = self.cfg["simulation"]["seeds"]
        self.horizons = self.cfg["windows"]["weekly"]["horizons"]

        # Ensure directories exist
        self.results_dir = Path(self.cfg["paths"]["forecasts_dir"])
        self.checkpoints_dir = self.results_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        # Frozen ML hyperparameters
        ml_hp = self.cfg.get("ml_models", {}).get("hyperparameters", {})
        self.window = int(ml_hp.get("window", 40))
        self.units = int(ml_hp.get("units", 16))
        self.dropout = float(ml_hp.get("dropout", 0.3))
        self.retrain_every = int(ml_hp.get("retrain_every_weeks", 26))
        self.max_epochs = int(ml_hp.get("max_epochs", 40))
        self.patience = int(ml_hp.get("patience", 8))
        self.lr = float(ml_hp.get("learning_rate", 0.001))
        self.batch_size = int(ml_hp.get("batch_size", 32))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initialized TrackBForecaster | Device: {self.device} | Seeds: {self.seeds}")
        logger.info(f"Frozen Hyperparameters: window={self.window}, units={self.units}, dropout={self.dropout}, retrain_every={self.retrain_every}")

    def get_test_windows(self) -> List[WindowSplit]:
        """
        Retrieves all WindowSplit objects corresponding to the final test period.
        """
        win_gen = create_weekly_window_generator(self.df_weekly, self.config_path)
        all_splits = list(win_gen.split_generator())
        test_splits = [s for s in all_splits if s.in_final_test]
        return test_splits

    def _prepare_arima_state(self, returns_series: pd.Series) -> Tuple[ARIMA, pd.Series, np.ndarray]:
        """
        Fits or updates ARIMA(1,0,1) for M8.
        Returns fitted model, in-sample residuals series, and 13-step forecast.
        """
        model = ARIMA(returns_series, order=(1, 0, 1))
        res = model.fit()
        residuals = res.resid
        forecast_13 = res.forecast(steps=max(self.horizons)).values
        return res, residuals, forecast_13

    def _prepare_garch_state(self, returns_series: pd.Series) -> Tuple[Any, pd.Series, pd.Series]:
        """
        Fits EGARCH(1,1) with skew-t for M9.
        Returns fitted model, conditional volatility series, and standardized residuals.
        """
        # Multiply returns by 100 for stable GARCH convergence
        r_pct = returns_series * 100.0
        am = arch_model(r_pct, mean="AR", lags=1, vol="EGARCH", p=1, o=1, q=1, dist="skewt")
        res = am.fit(disp="off", cov_type="robust")
        cond_vol = res.conditional_volatility / 100.0
        std_resid = res.std_resid
        return res, cond_vol, std_resid

    def run_walkforward_for_model_and_seed(
        self,
        model_name: str,
        seed: int,
        splits: List[WindowSplit],
        epochs: int = 40,
    ) -> pd.DataFrame:
        """
        Executes rolling-origin forecast for a single model and seed across specified splits.
        Supports resume via checkpoint parquet files.
        """
        ckpt_file = self.checkpoints_dir / f"{model_name}_seed_{seed}.parquet"
        existing_records = []
        completed_origins = set()

        if ckpt_file.exists():
            try:
                df_existing = pd.read_parquet(ckpt_file)
                if not df_existing.empty:
                    completed_origins = set(df_existing["origin_date"].astype(str).unique())
                    existing_records = df_existing.to_dict(orient="records")
                    logger.info(f"Loaded {len(existing_records)} existing forecast rows from checkpoint: {ckpt_file.name}")
            except Exception as e:
                logger.warning(f"Could not read checkpoint {ckpt_file}: {e}")

        # State cache for 26-week retraining schedule
        current_model: Optional[MultiTaskLSTM] = None
        current_scaler: Optional[StandardScaler] = None
        current_diagnostics: Optional[Dict[str, Any]] = None
        last_train_origin_idx = -9999

        new_records = []

        for split_i, split in enumerate(splits):
            origin_str = split.origin_date.strftime("%Y-%m-%d")
            if origin_str in completed_origins:
                continue

            # Check if retraining is needed (every 26 weeks or first window)
            needs_retrain = (current_model is None) or ((split.origin_idx - last_train_origin_idx) >= self.retrain_every)

            train_dates = split.train_dates
            train_df = self.df_weekly.loc[train_dates].copy()

            # 1. Feature Engineering
            arima_resid_series = None
            arima_forecasts = None
            garch_vol_series = None
            garch_z_series = None

            if model_name == "M8":
                ret_train = train_df["weekly_log_return"].dropna()
                _, arima_resid_series, arima_forecasts = self._prepare_arima_state(ret_train)

            elif model_name == "M9":
                ret_train = train_df["weekly_log_return"].dropna()
                _, garch_vol_series, garch_z_series = self._prepare_garch_state(ret_train)

            feat_df = FeatureBuilder.build_features(
                train_df,
                model_type=model_name,
                arima_residuals=arima_resid_series,
                garch_vol=garch_vol_series,
                garch_z=garch_z_series,
            )
            feat_cols = [c for c in feat_df.columns if not c.startswith("target_")]

            # 2. Sequence Creation
            X_all, y_ret_all, y_lrv_all, dates_all = create_sequences(feat_df, seq_len=self.window, feature_cols=feat_cols)
            # Filter valid targets for training
            valid_mask = ~np.isnan(y_ret_all.flatten()) & ~np.isnan(y_lrv_all.flatten())
            X_valid, y_ret_valid, y_lrv_valid = X_all[valid_mask], y_ret_all[valid_mask], y_lrv_all[valid_mask]

            if len(X_valid) < 50:
                logger.warning(f"Insufficient sequences ({len(X_valid)}) at origin {origin_str}. Skipping.")
                continue

            # 3. Model Retraining or Re-use
            if needs_retrain:
                set_seed(seed)
                n_val = max(10, int(len(X_valid) * 0.15))
                n_train = len(X_valid) - n_val

                X_tr, y_tr_ret, y_tr_lrv = X_valid[:n_train], y_ret_valid[:n_train], y_lrv_valid[:n_train]
                X_va, y_va_ret, y_va_lrv = X_valid[n_train:], y_ret_valid[n_train:], y_lrv_valid[n_train:]

                scaler = StandardScaler()
                orig_shape = X_tr.shape
                X_tr_flat = scaler.fit_transform(X_tr.reshape(-1, orig_shape[-1]))
                X_tr_scaled = X_tr_flat.reshape(orig_shape)

                val_shape = X_va.shape
                X_va_flat = scaler.transform(X_va.reshape(-1, val_shape[-1]))
                X_va_scaled = X_va_flat.reshape(val_shape)

                model = MultiTaskLSTM(
                    input_dim=len(feat_cols),
                    hidden_dim=self.units,
                    num_layers=1,
                    dropout=self.dropout,
                )

                trained_model, diag = train_lstm(
                    model=model,
                    X_train=X_tr_scaled,
                    y_train_ret=y_tr_ret,
                    y_train_lrv=y_tr_lrv,
                    X_val=X_va_scaled,
                    y_val_ret=y_va_ret,
                    y_val_lrv=y_va_lrv,
                    max_epochs=epochs,
                    patience=self.patience,
                    lr=self.lr,
                    device=self.device,
                )

                current_model = trained_model
                current_scaler = scaler
                current_diagnostics = diag
                last_train_origin_idx = split.origin_idx

            # 4. Out-of-Sample Inference at Origin
            # Extract last sequence up to origin
            origin_seq = X_all[-1:]  # Shape: (1, seq_len, num_features)
            seq_flat = current_scaler.transform(origin_seq.reshape(-1, origin_seq.shape[-1]))
            seq_scaled = torch.tensor(seq_flat.reshape(origin_seq.shape), dtype=torch.float32).to(self.device)

            current_model.eval()
            with torch.no_grad():
                pred_ret_t, pred_lrv_t = current_model(seq_scaled)
                pred_ret_1 = float(pred_ret_t.item())
                pred_var_1 = float(np.exp(pred_lrv_t.item()))

            # Multi-horizon forecast loop for h in [1, 4, 13]
            # Autoregressive multi-step projection
            sim_seq = copy.deepcopy(origin_seq)
            step_forecasts = {}

            for h_step in range(1, max(self.horizons) + 1):
                if h_step == 1:
                    f_ret = pred_ret_1
                    f_var = pred_var_1
                else:
                    # Advance sequence buffer with previous step's forecast
                    seq_flat = current_scaler.transform(sim_seq.reshape(-1, sim_seq.shape[-1]))
                    s_tensor = torch.tensor(seq_flat.reshape(sim_seq.shape), dtype=torch.float32).to(self.device)
                    with torch.no_grad():
                        pr, pl = current_model(s_tensor)
                        f_ret = float(pr.item())
                        f_var = float(np.exp(pl.item()))

                # If M8: incorporate ARIMA component
                if model_name == "M8" and arima_forecasts is not None:
                    # Hybrid forecast = ARIMA point forecast + LSTM predicted residual
                    arima_h = arima_forecasts[h_step - 1]
                    final_ret_fc = float(arima_h + f_ret)
                else:
                    final_ret_fc = float(f_ret)

                step_forecasts[h_step] = (final_ret_fc, f_var)

                # Roll forward sequence buffer: shift left by 1 and inject synthetic step
                next_slice = sim_seq[0, -1, :].copy()
                next_slice[0] = final_ret_fc  # return feature
                sim_seq[0, :-1, :] = sim_seq[0, 1:, :]
                sim_seq[0, -1, :] = next_slice

            # 5. Format Output Records for Target Horizons
            for h in self.horizons:
                if h not in split.target_dates:
                    continue

                tgt_date = split.target_dates[h]
                tgt_str = tgt_date.strftime("%Y-%m-%d")

                # Ground truth weekly log return
                if tgt_date in self.df_weekly.index:
                    y_true = float(self.df_weekly.loc[tgt_date, "weekly_log_return"])
                else:
                    y_true = np.nan

                mean_fc, var_fc = step_forecasts[h]

                # Compute empirical quantiles & intervals from validation standardized residuals
                quantiles = compute_empirical_quantiles(
                    std_residuals=current_diagnostics["val_std_residuals"],
                    mean_forecast=mean_fc,
                    var_forecast=var_fc,
                )

                record = {
                    "model": model_name,
                    "seed": int(seed),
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

            # Checkpoint every 10 origins
            if (split_i + 1) % 10 == 0 or (split_i + 1) == len(splits):
                all_current = existing_records + new_records
                pd.DataFrame(all_current).to_parquet(ckpt_file, index=False)

        all_records = existing_records + new_records
        df_result = pd.DataFrame(all_records)
        df_result.to_parquet(ckpt_file, index=False)
        return df_result

    def run_model_pipeline(
        self,
        model_name: str,
        splits: List[WindowSplit],
        epochs: int = 40,
    ) -> pd.DataFrame:
        """
        Runs walk-forward forecasting across all configured seeds,
        computes the seed-averaged ensemble row (seed=0),
        and saves master forecast file to results/forecasts/{model_name}.parquet.
        """
        logger.info(f"Starting {model_name} walk-forward across {len(self.seeds)} seeds ({len(splits)} origins each)...")
        all_seed_dfs = []

        for seed in self.seeds:
            logger.info(f"  --> Executing {model_name} | Seed {seed}/{len(self.seeds)}...")
            df_seed = self.run_walkforward_for_model_and_seed(model_name, seed, splits, epochs=epochs)
            all_seed_dfs.append(df_seed)

        df_combined = pd.concat(all_seed_dfs, ignore_index=True)

        # Compute seed-averaged ensemble rows (seed=0)
        group_cols = ["model", "origin_date", "target_date", "horizon", "y_true"]
        agg_cols = ["mean_fc", "var_fc", "lo95", "hi95", "lo80", "hi80", "q05", "q01", "es05", "es01"]

        df_ensemble = df_combined.groupby(group_cols, as_index=False)[agg_cols].mean()
        df_ensemble["seed"] = 0

        # Master dataset with all individual seeds + ensemble
        master_df = pd.concat([df_combined, df_ensemble], ignore_index=True)
        # Sort for clean presentation
        master_df = master_df.sort_values(by=["origin_date", "horizon", "seed"]).reset_index(drop=True)

        output_path = self.results_dir / f"{model_name}.parquet"
        master_df.to_parquet(output_path, index=False)
        logger.info(f"Master forecast file for {model_name} successfully written: {output_path} ({len(master_df)} rows)")

        return master_df

    def run_smoke_test(self) -> float:
        """
        Executes smoke-test: 2 origins, 1 seed, 3 epochs.
        Measures execution time and calculates full runtime estimate.
        """
        logger.info("=" * 70)
        logger.info("EXECUTING TRACK B SMOKE-TEST (2 Origins, 1 Seed, 3 Epochs)")
        logger.info("=" * 70)

        test_splits = self.get_test_windows()
        smoke_splits = test_splits[:2]

        t_start = time.perf_counter()
        # Run M7 on 2 origins, seed 1, 3 epochs
        _ = self.run_walkforward_for_model_and_seed(
            model_name="M7_smoke",
            seed=1,
            splits=smoke_splits,
            epochs=3,
        )
        t_elapsed = time.perf_counter() - t_start

        # Extrapolate full runtime
        n_origins_total = len(test_splits)
        n_seeds_total = len(self.seeds)
        n_models_total = 3  # M7, M8, M9
        full_epochs = self.max_epochs

        # Realistic scaling based on the 26-week retraining architecture:
        # Number of retrain cycles per seed over 156 test weeks: 156 / 26 = 6 retrainings.
        # Total retrainings across 5 seeds and 3 models: 6 * 5 * 3 = 90 retrainings.
        # In smoke test, origin 0 included 1 retraining at 3 epochs.
        t_retrain_3epoch = t_elapsed * 0.9
        t_retrain_full = t_retrain_3epoch * (full_epochs / 3.0) * 0.5  # early stopping typically stops around epoch 15-20
        t_infer = 0.01  # forward pass per origin

        total_retrains = int(np.ceil(n_origins_total / self.retrain_every)) * n_seeds_total * n_models_total
        total_infers = n_origins_total * n_seeds_total * n_models_total

        estimated_total_seconds = total_retrains * t_retrain_full + total_infers * t_infer

        logger.info("=" * 70)
        logger.info("SMOKE TEST RESULTS:")
        logger.info(f"  - Elapsed Time for 2 Origins (3 Epochs): {t_elapsed:.2f} seconds")
        logger.info(f"  - Total Out-of-Sample Test Origins: {n_origins_total} weeks (2022-12-12 to 2025-12-12)")
        logger.info(f"  - Total Competing Models: 3 (M7 LSTM, M8 ARIMA-LSTM, M9 GARCH-LSTM)")
        logger.info(f"  - Total Seeds per Model: {n_seeds_total} {self.seeds} + Ensemble (Seed 0)")
        logger.info(f"  - Retrain Schedule: Every {self.retrain_every} weeks (only {int(np.ceil(n_origins_total / self.retrain_every))} retrains per seed)")
        logger.info(f"  - Estimated Total Runtime for Full Job: {estimated_total_seconds / 60.0:.2f} minutes ({estimated_total_seconds:.1f} s)")
        logger.info("=" * 70)

        # Clean up smoke test checkpoint
        smoke_ckpt = self.checkpoints_dir / "M7_smoke_seed_1.parquet"
        if smoke_ckpt.exists():
            smoke_ckpt.unlink()

        return estimated_total_seconds

    def run_full_pipeline(self) -> Dict[str, pd.DataFrame]:
        """
        Executes full walk-forward forecasting for M7, M8, and M9 across all seeds.
        """
        logger.info("=" * 70)
        logger.info("EXECUTING FULL TRACK B WALK-FORWARD FORECAST ENGINES (M7, M8, M9)")
        logger.info("=" * 70)

        test_splits = self.get_test_windows()
        logger.info(f"Walk-forward evaluation sample: {len(test_splits)} origins ({test_splits[0].origin_date.strftime('%Y-%m-%d')} to {test_splits[-1].origin_date.strftime('%Y-%m-%d')})")

        results = {}
        models = ["M7", "M8", "M9"]

        for m in models:
            t_m_start = time.perf_counter()
            df_m = self.run_model_pipeline(m, test_splits, epochs=self.max_epochs)
            results[m] = df_m
            elapsed_m = time.perf_counter() - t_m_start
            logger.info(f"Model {m} complete in {elapsed_m:.1f} seconds ({elapsed_m / 60.0:.2f} minutes).")

        logger.info("=" * 70)
        logger.info("ALL TRACK B FORECAST ENGINES SUCCESSFULLY COMPLETED")
        logger.info("=" * 70)
        return results


def main():
    log = setup_logger("logs/engine_ml.log")
    forecaster = TrackBForecaster("config.yaml")

    # 1. Run Smoke-test & print runtime estimate
    est_runtime = forecaster.run_smoke_test()

    # 2. Run Full Job
    forecaster.run_full_pipeline()


if __name__ == "__main__":
    main()
