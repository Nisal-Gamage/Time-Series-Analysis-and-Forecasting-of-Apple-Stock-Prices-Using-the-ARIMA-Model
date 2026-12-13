# -*- coding: utf-8 -*-
"""
Unit Tests for Evaluation Suite & Statistical Inference Outputs.
"""

from pathlib import Path
import pandas as pd
import pytest


def test_hypotheses_csv_integrity():
    """Verify results/hypotheses.csv exists, contains all 5 hypotheses, and adheres to schema."""
    hypo_path = Path("results/hypotheses.csv")
    assert hypo_path.exists(), "results/hypotheses.csv does not exist"

    df = pd.read_csv(hypo_path)
    assert len(df) == 5, f"Expected 5 hypotheses, got {len(df)}"
    assert list(df["hypothesis_id"]) == ["H1", "H2", "H3", "H4", "H5"]
    assert set(df["status"]).issubset({"supported", "not supported", "mixed"})
    assert df["evidence_file"].str.len().all() > 0
    assert df["verdict_details"].str.len().all() > 0


@pytest.mark.parametrize(
    "table_name",
    [
        "eval_point_metrics.csv",
        "eval_volatility_metrics.csv",
        "eval_interval_and_risk_metrics.csv",
        "eval_diebold_mariano.csv",
        "eval_model_confidence_set.csv",
        "eval_ml_seeds_summary.csv",
        "eval_regime_slices.csv",
    ],
)
def test_evaluation_tables_exist_and_non_empty(table_name: str):
    """Verify that all core evaluation CSV tables exist and have valid rows."""
    p = Path(f"results/tables/{table_name}")
    assert p.exists(), f"Evaluation table missing: {p}"

    df = pd.read_csv(p)
    assert len(df) > 0, f"Table {table_name} is empty"
    assert not df.isnull().values.any(), f"Table {table_name} contains NaN values"


def test_diebold_mariano_pairwise_matrices():
    """Verify pairwise DM p-value matrices exist for all 3 horizons and have proper diagonal."""
    for h in [1, 4, 13]:
        p = Path(f"results/tables/eval_diebold_mariano_matrix_h{h}.csv")
        assert p.exists(), f"Pairwise DM matrix missing for h={h}"
        df = pd.read_csv(p, index_col=0)
        assert df.shape == (9, 9), f"Expected 9x9 matrix, got {df.shape}"
        # Diagonal must be 1.0
        for i in range(9):
            assert df.iloc[i, i] == 1.0


def test_metric_sanity_bounds():
    """Verify metrics obey natural statistical bounds."""
    df_pt = pd.read_csv("results/tables/eval_point_metrics.csv")
    assert (df_pt["rmse"] > 0).all()
    assert (df_pt["mae"] > 0).all()
    assert (df_pt["mda_pct"] >= 0).all() and (df_pt["mda_pct"] <= 100).all()

    df_risk = pd.read_csv("results/tables/eval_interval_and_risk_metrics.csv")
    assert (df_risk["cov95_pct"] >= 0).all() and (df_risk["cov95_pct"] <= 100).all()
    assert (df_risk["kupiec_p05"] >= 0).all() and (df_risk["kupiec_p05"] <= 1).all()
    assert set(df_risk["basel_traffic_light"]).issubset({"Green", "Yellow", "Red"})
