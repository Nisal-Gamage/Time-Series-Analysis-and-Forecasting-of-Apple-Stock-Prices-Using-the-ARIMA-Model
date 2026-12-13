# -*- coding: utf-8 -*-
"""
Track B Machine Learning & Hybrid Architectures (M7, M8, M9).
Implements PyTorch-based Multi-Task LSTM models with dual output heads:
  - Head 1: Conditional Mean Return (r_{t+h})
  - Head 2: Conditional Log Realized Variance (ln(RV_{t+h}))

Strict zero-leakage protocol:
  - Feature scalers fitted strictly on the training partition (excluding validation block).
  - Validation block is time-ordered last 15% of training window with early stopping.
  - Hyperparameter search frozen on pre-test data (t <= 2022-12-09) and saved to config.yaml.
  - Retrained every 26 weeks; state filtered in between.
"""

import copy
import logging
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

from arch import arch_model
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

logger = logging.getLogger("models_ml")


def set_seed(seed: int) -> None:
    """Sets random seeds for reproducibility across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultiTaskLSTM(nn.Module):
    """
    Multi-Task LSTM for simultaneous point return and volatility forecasting.
    Shared LSTM backbone -> dense representation -> dual linear heads.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # LSTM Layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Dense trunk
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(hidden_dim, max(16, hidden_dim // 2))
        self.relu = nn.ReLU()

        # Head 1: Return forecast
        self.head_return = nn.Linear(max(16, hidden_dim // 2), 1)

        # Head 2: Log Realized Variance forecast
        self.head_log_rv = nn.Linear(max(16, hidden_dim // 2), 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        Args:
          x: Tensor of shape (batch_size, seq_len, input_dim)
        Returns:
          pred_return: (batch_size, 1)
          pred_log_rv: (batch_size, 1)
        """
        lstm_out, _ = self.lstm(x)
        # Take representation from last time step
        last_step = lstm_out[:, -1, :]
        last_step = self.dropout(last_step)

        feat = self.relu(self.dense(last_step))
        feat = self.dropout(feat)

        pred_return = self.head_return(feat)
        pred_log_rv = self.head_log_rv(feat)

        return pred_return, pred_log_rv


class FeatureBuilder:
    """
    Constructs feature matrices for M7, M8, and M9 models without look-ahead bias.
    """

    @staticmethod
    def build_features(
        df_weekly: pd.DataFrame,
        model_type: str = "M7",
        arima_residuals: Optional[pd.Series] = None,
        garch_vol: Optional[pd.Series] = None,
        garch_z: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Builds aligned tabular feature set for weekly data.
        Features:
          - weekly_log_return
          - lags 1..4 of weekly_log_return
          - rolling mean & std (4w, 12w)
          - rolling realized vol (4w)
          - volume log change
          - (M8) arima_residual and lag 1
          - (M9) garch_vol and garch_z
        """
        df = pd.DataFrame(index=df_weekly.index)
        ret = df_weekly["weekly_log_return"].copy()
        df["ret"] = ret

        # Lagged returns
        for lag in range(1, 5):
            df[f"ret_lag{lag}"] = ret.shift(lag)

        # Rolling statistics (strictly lagged by 1 to prevent current-week leakage into feature)
        df["roll_mean_4"] = ret.shift(1).rolling(4, min_periods=2).mean()
        df["roll_std_4"] = ret.shift(1).rolling(4, min_periods=2).std()
        df["roll_mean_12"] = ret.shift(1).rolling(12, min_periods=4).mean()
        df["roll_std_12"] = ret.shift(1).rolling(12, min_periods=4).std()

        # Realized volatility (rolling 4-week mean of weekly realized vol, lagged)
        if "realized_vol" in df_weekly.columns:
            df["roll_rv_4"] = df_weekly["realized_vol"].shift(1).rolling(4, min_periods=2).mean()
        else:
            df["roll_rv_4"] = df["roll_std_4"]

        # Volume change: ln(V_t / V_{t-1})
        if "volume" in df_weekly.columns:
            vol = df_weekly["volume"].replace(0, np.nan)
            df["log_vol_chg"] = np.log(vol / vol.shift(1))
        else:
            df["log_vol_chg"] = 0.0

        # M8: ARIMA residual features
        if model_type == "M8":
            if arima_residuals is not None:
                df["arima_resid"] = arima_residuals
                df["arima_resid_lag1"] = arima_residuals.shift(1)
            else:
                df["arima_resid"] = 0.0
                df["arima_resid_lag1"] = 0.0

        # M9: GARCH features
        if model_type == "M9":
            if garch_vol is not None and garch_z is not None:
                df["garch_vol"] = garch_vol
                df["garch_z"] = garch_z
            else:
                df["garch_vol"] = 0.0
                df["garch_z"] = 0.0

        # Forward targets (next-week return and next-week log realized variance)
        df["target_return"] = ret.shift(-1)
        if "realized_var" in df_weekly.columns:
            min_pos_var = df_weekly["realized_var"][df_weekly["realized_var"] > 0].min()
            clipped_rv = df_weekly["realized_var"].clip(lower=min_pos_var)
            df["target_log_rv"] = np.log(clipped_rv).shift(-1)
        else:
            # Fallback to squared return
            sq_ret = (ret ** 2).clip(lower=1e-6)
            df["target_log_rv"] = np.log(sq_ret).shift(-1)

        # Forward fill initial gaps and drop leading rows with NaN from rolling/lags
        df = df.bfill()
        return df


def create_sequences(
    features_df: pd.DataFrame,
    seq_len: int,
    feature_cols: List[str],
    target_return_col: str = "target_return",
    target_log_rv_col: str = "target_log_rv",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """
    Transforms tabular dataframe into 3D sequence tensors of shape (N, seq_len, num_features).
    Returns (X, y_ret, y_lrv, dates_at_t).
    """
    from numpy.lib.stride_tricks import sliding_window_view

    feat_values = np.ascontiguousarray(features_df[feature_cols].values, dtype=np.float32)
    y_ret_all = np.ascontiguousarray(features_df[target_return_col].values, dtype=np.float32)
    y_lrv_all = np.ascontiguousarray(features_df[target_log_rv_col].values, dtype=np.float32)

    X = sliding_window_view(feat_values, window_shape=(seq_len, feat_values.shape[1])).squeeze(1).copy()
    y_ret = y_ret_all[seq_len - 1 :].reshape(-1, 1)
    y_lrv = y_lrv_all[seq_len - 1 :].reshape(-1, 1)
    dates_idx = features_df.index[seq_len - 1 :]

    return X, y_ret, y_lrv, dates_idx


def train_lstm(
    model: MultiTaskLSTM,
    X_train: np.ndarray,
    y_train_ret: np.ndarray,
    y_train_lrv: np.ndarray,
    X_val: np.ndarray,
    y_val_ret: np.ndarray,
    y_val_lrv: np.ndarray,
    max_epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 8,
    device: Optional[torch.device] = None,
) -> Tuple[MultiTaskLSTM, Dict[str, Any]]:
    """
    Trains MultiTaskLSTM using early stopping on validation loss.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train_ret, dtype=torch.float32),
        torch.tensor(y_train_lrv, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val_ret, dtype=torch.float32),
        torch.tensor(y_val_lrv, dtype=torch.float32),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    best_weights = None
    epochs_no_improve = 0

    for epoch in range(max_epochs):
        model.train()
        train_loss = 0.0
        for bx, by_ret, by_lrv in train_loader:
            bx, by_ret, by_lrv = bx.to(device), by_ret.to(device), by_lrv.to(device)
            optimizer.zero_grad()
            p_ret, p_lrv = model(bx)
            loss = criterion(p_ret, by_ret) + criterion(p_lrv, by_lrv)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(bx)

        train_loss /= len(train_dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by_ret, by_lrv in val_loader:
                bx, by_ret, by_lrv = bx.to(device), by_ret.to(device), by_lrv.to(device)
                p_ret, p_lrv = model(bx)
                loss = criterion(p_ret, by_ret) + criterion(p_lrv, by_lrv)
                val_loss += loss.item() * len(bx)

        val_loss /= len(val_dataset)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    # Compute validation predictions, residuals, and residual standard deviation
    model.eval()
    val_preds_ret, val_preds_lrv = [], []
    with torch.no_grad():
        for bx, _, _ in val_loader:
            bx = bx.to(device)
            p_ret, p_lrv = model(bx)
            val_preds_ret.append(p_ret.cpu().numpy())
            val_preds_lrv.append(p_lrv.cpu().numpy())

    val_preds_ret = np.vstack(val_preds_ret).flatten()
    val_preds_lrv = np.vstack(val_preds_lrv).flatten()
    val_true_ret = y_val_ret.flatten()

    val_residuals = val_true_ret - val_preds_ret
    val_pred_var = np.exp(val_preds_lrv)
    val_pred_std = np.sqrt(np.maximum(val_pred_var, 1e-6))
    val_std_residuals = val_residuals / val_pred_std

    diagnostics = {
        "best_val_loss": float(best_val_loss),
        "val_residuals": val_residuals,
        "val_std_residuals": val_std_residuals,
        "val_pred_std": val_pred_std,
    }

    return model, diagnostics


def compute_empirical_quantiles(
    std_residuals: np.ndarray,
    mean_forecast: float,
    var_forecast: float,
) -> Dict[str, float]:
    """
    Computes lo95, hi95, lo80, hi80, q05, q01, es05, es01
    using empirical quantiles of standardized validation residuals.
    """
    std_fc = np.sqrt(max(var_forecast, 1e-6))

    # Empirical percentiles of standardized residuals
    z_clean = std_residuals[~np.isnan(std_residuals)]
    if len(z_clean) < 10:
        # Fallback to Gaussian quantiles if validation sample is tiny
        q025_z, q975_z = -1.96, 1.96
        q10_z, q90_z = -1.282, 1.282
        q05_z, q01_z = -1.645, -2.326
        es05_z, es01_z = -2.06, -2.665
    else:
        q025_z = float(np.percentile(z_clean, 2.5))
        q975_z = float(np.percentile(z_clean, 97.5))
        q10_z = float(np.percentile(z_clean, 10.0))
        q90_z = float(np.percentile(z_clean, 90.0))
        q05_z = float(np.percentile(z_clean, 5.0))
        q01_z = float(np.percentile(z_clean, 1.0))

        tail_05 = z_clean[z_clean <= q05_z]
        es05_z = float(np.mean(tail_05)) if len(tail_05) > 0 else q05_z

        tail_01 = z_clean[z_clean <= q01_z]
        es01_z = float(np.mean(tail_01)) if len(tail_01) > 0 else q01_z

    return {
        "lo95": float(mean_forecast + std_fc * q025_z),
        "hi95": float(mean_forecast + std_fc * q975_z),
        "lo80": float(mean_forecast + std_fc * q10_z),
        "hi80": float(mean_forecast + std_fc * q90_z),
        "q05": float(mean_forecast + std_fc * q05_z),
        "q01": float(mean_forecast + std_fc * q01_z),
        "es05": float(mean_forecast + std_fc * es05_z),
        "es01": float(mean_forecast + std_fc * es01_z),
    }


def run_hyperparameter_search(
    df_weekly: pd.DataFrame,
    pre_test_cutoff: str = "2022-12-09",
    n_configs: int = 8,
    config_yaml_path: str = "config.yaml",
) -> Dict[str, Any]:
    """
    Conducts random search over (window, units, dropout) strictly on pre-test data (<= cutoff).
    Selects best config and saves it into config.yaml under ml_models.hyperparameters.
    """
    logger.info("=" * 70)
    logger.info("RUNNING PRE-TEST HYPERPARAMETER SEARCH (ZERO-LEAKAGE)")
    logger.info("=" * 70)

    pre_test_df = df_weekly.loc[:pre_test_cutoff].copy()
    logger.info(f"Pre-test data: {len(pre_test_df)} weeks ({pre_test_df.index.min()} to {pre_test_df.index.max()})")

    # Search candidates
    windows = [10, 20, 40]
    hidden_units = [16, 32, 64]
    dropouts = [0.1, 0.2, 0.3]

    # Deterministic generation of 8 distinct configurations
    all_combos = [
        {"window": w, "units": u, "dropout": d}
        for w in windows
        for u in hidden_units
        for d in dropouts
    ]
    # Pick 8 evenly distributed / representative combinations
    random.seed(42)
    selected_combos = random.sample(all_combos, min(n_configs, len(all_combos)))

    best_score = float("inf")
    best_config = None

    # Base tabular features for pre-test window
    feat_df = FeatureBuilder.build_features(pre_test_df, model_type="M7")
    feat_cols = [c for c in feat_df.columns if not c.startswith("target_")]

    for idx, cfg in enumerate(selected_combos, start=1):
        w = cfg["window"]
        u = cfg["units"]
        d = cfg["dropout"]

        X, y_ret, y_lrv, dates = create_sequences(feat_df, seq_len=w, feature_cols=feat_cols)
        # Drop last row where target is NaN (since pre_test_cutoff has no forward target within pre_test)
        valid_mask = ~np.isnan(y_ret.flatten()) & ~np.isnan(y_lrv.flatten())
        X, y_ret, y_lrv = X[valid_mask], y_ret[valid_mask], y_lrv[valid_mask]

        # Time-ordered validation split: last 15%
        n_val = max(10, int(len(X) * 0.15))
        n_train = len(X) - n_val

        X_train, y_train_ret, y_train_lrv = X[:n_train], y_ret[:n_train], y_lrv[:n_train]
        X_val, y_val_ret, y_val_lrv = X[n_train:], y_ret[n_train:], y_lrv[n_train:]

        # Scale features strictly on train partition
        scaler = StandardScaler()
        orig_shape = X_train.shape
        X_train_flat = scaler.fit_transform(X_train.reshape(-1, orig_shape[-1]))
        X_train_scaled = X_train_flat.reshape(orig_shape)

        val_shape = X_val.shape
        X_val_flat = scaler.transform(X_val.reshape(-1, val_shape[-1]))
        X_val_scaled = X_val_flat.reshape(val_shape)

        set_seed(42)
        model = MultiTaskLSTM(input_dim=len(feat_cols), hidden_dim=u, num_layers=1, dropout=d)
        _, diag = train_lstm(
            model=model,
            X_train=X_train_scaled,
            y_train_ret=y_train_ret,
            y_train_lrv=y_train_lrv,
            X_val=X_val_scaled,
            y_val_ret=y_val_ret,
            y_val_lrv=y_val_lrv,
            max_epochs=25,
            patience=5,
        )

        score = diag["best_val_loss"]
        logger.info(f"Config {idx}/{len(selected_combos)}: window={w}, units={u}, dropout={d:.1f} -> Val Loss: {score:.5f}")

        if score < best_score:
            best_score = score
            best_config = cfg

    logger.info(f"Optimal Frozen Hyperparameters: {best_config} with Best Val Loss: {best_score:.5f}")

    # Save to config.yaml
    with open(config_yaml_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    if "ml_models" not in config_data:
        config_data["ml_models"] = {}

    config_data["ml_models"]["hyperparameters"] = {
        "window": int(best_config["window"]),
        "units": int(best_config["units"]),
        "dropout": float(best_config["dropout"]),
        "retrain_every_weeks": 26,
        "val_split_ratio": 0.15,
        "max_epochs": 40,
        "patience": 8,
        "batch_size": 32,
        "learning_rate": 0.001,
        "best_pretest_val_loss": float(best_score),
    }

    with open(config_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(config_data, f, sort_keys=False, default_flow_style=False)

    logger.info(f"Saved frozen hyperparameters to {config_yaml_path}")
    return best_config
