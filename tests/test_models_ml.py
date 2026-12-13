# -*- coding: utf-8 -*-
"""
Unit Tests for Track B Machine Learning Architectures & Forecast Artifacts.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from src.models_ml import (
    FeatureBuilder,
    MultiTaskLSTM,
    compute_empirical_quantiles,
    create_sequences,
)


def test_multitask_lstm_shapes():
    """Verify PyTorch model forward pass generates expected dual-head shapes."""
    batch_size = 8
    seq_len = 20
    input_dim = 10
    model = MultiTaskLSTM(input_dim=input_dim, hidden_dim=16, num_layers=1, dropout=0.2)
    x = torch.randn(batch_size, seq_len, input_dim)
    pred_ret, pred_lrv = model(x)

    assert pred_ret.shape == (batch_size, 1), f"Expected (8, 1), got {pred_ret.shape}"
    assert pred_lrv.shape == (batch_size, 1), f"Expected (8, 1), got {pred_lrv.shape}"


def test_empirical_quantiles_monotonicity():
    """Verify empirical quantiles satisfy risk orderings."""
    z = np.random.randn(200)
    res = compute_empirical_quantiles(std_residuals=z, mean_forecast=0.01, var_forecast=0.001)

    # Monotonicity checks
    assert res["lo95"] <= res["lo80"], "95% lower bound must be <= 80% lower bound"
    assert res["lo80"] <= res["hi80"], "80% lower bound must be <= 80% upper bound"
    assert res["hi80"] <= res["hi95"], "80% upper bound must be <= 95% upper bound"
    assert res["q01"] <= res["q05"], "1% quantile must be <= 5% quantile"
    assert res["es01"] <= res["q01"] + 1e-6, "Expected Shortfall 1% must be <= 1% quantile"
    assert res["es05"] <= res["q05"] + 1e-6, "Expected Shortfall 5% must be <= 5% quantile"


def test_feature_builder_and_sequences():
    """Verify feature builder and sequence tensor creation."""
    dates = pd.date_range("2020-01-03", periods=100, freq="W-FRI")
    df_toy = pd.DataFrame(
        {
            "weekly_log_return": np.random.randn(100) * 0.03,
            "realized_vol": np.abs(np.random.randn(100) * 0.04),
            "realized_var": (np.random.randn(100) * 0.04) ** 2,
            "volume": np.random.randint(1000000, 5000000, size=100),
        },
        index=dates,
    )

    feat_df = FeatureBuilder.build_features(df_toy, model_type="M7")
    feat_cols = [c for c in feat_df.columns if not c.startswith("target_")]
    seq_len = 10
    X, y_ret, y_lrv, dates_idx = create_sequences(feat_df, seq_len=seq_len, feature_cols=feat_cols)

    assert X.ndim == 3, "X must be 3-dimensional"
    assert X.shape[1] == seq_len, f"Sequence length must be {seq_len}"
    assert X.shape[2] == len(feat_cols), "Feature dim must match feature_cols"
    assert len(X) == len(feat_df) - seq_len + 1, "Length of sequence tensor mismatch"


@pytest.mark.parametrize("model_id", ["M7", "M8", "M9"])
def test_forecast_parquet_schema(model_id: str):
    """Verify parquet forecast files conform strictly to CONTEXT.md schema."""
    parquet_path = Path(f"results/forecasts/{model_id}.parquet")
    assert parquet_path.exists(), f"Forecast file missing: {parquet_path}"

    df = pd.read_parquet(parquet_path)
    expected_cols = [
        "model", "seed", "origin_date", "target_date", "horizon",
        "y_true", "mean_fc", "var_fc", "lo95", "hi95",
        "lo80", "hi80", "q05", "q01", "es05", "es01"
    ]
    assert list(df.columns) == expected_cols, f"Column mismatch in {model_id}.parquet"
    assert df["origin_date"].nunique() == 156, f"Expected 156 test origins, got {df['origin_date'].nunique()}"
    assert set(df["seed"].unique()) == {0, 1, 2, 3, 4, 5}, f"Seeds must include 0 (ensemble) and 1..5 in {model_id}"
    assert set(df["horizon"].unique()) == {1, 4, 13}, f"Horizons must be [1, 4, 13] in {model_id}"
    assert df["mean_fc"].isna().sum() == 0, f"Nulls found in mean_fc of {model_id}"
    assert df["var_fc"].isna().sum() == 0, f"Nulls found in var_fc of {model_id}"
    assert (df["var_fc"] > 0).all(), f"Variance forecasts must be strictly positive in {model_id}"
