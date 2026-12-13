# -*- coding: utf-8 -*-
"""
Unit Tests for Track A Econometric Forecasting Engines (M1-M6) & Artifacts.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize("model_id", ["M1", "M2", "M3", "M4", "M5", "M6"])
def test_track_a_parquet_schema(model_id: str):
    """Verify all Track A parquet forecast files conform strictly to CONTEXT.md schema."""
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
    assert set(df["seed"].unique()) == {0, 1}, f"Seeds must include 0 and 1 for deterministic model {model_id}"
    assert set(df["horizon"].unique()) == {1, 4, 13}, f"Horizons must be [1, 4, 13] in {model_id}"
    assert df["mean_fc"].isna().sum() == 0, f"Nulls found in mean_fc of {model_id}"
    assert df["var_fc"].isna().sum() == 0, f"Nulls found in var_fc of {model_id}"
    assert (df["var_fc"] > 0).all(), f"Variance forecasts must be strictly positive in {model_id}"
    assert (df["hi95"] >= df["lo95"]).all(), f"hi95 must be >= lo95 in {model_id}"
    assert (df["hi80"] >= df["lo80"]).all(), f"hi80 must be >= lo80 in {model_id}"
    assert (df["q05"] >= df["q01"]).all(), f"q05 must be >= q01 in {model_id}"
    assert (df["q05"] >= df["es05"] - 1e-6).all(), f"q05 must be >= es05 in {model_id}"
    assert (df["q01"] >= df["es01"] - 1e-6).all(), f"q01 must be >= es01 in {model_id}"
