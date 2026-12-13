"""
Unit tests for Task 7: Publication Figures and Robustness Checks.
Verifies that all 8 publication figures (PNG and PDF, 300 DPI) and robustness tables/reports exist and are well-formed.
"""
from pathlib import Path
import pandas as pd
import pytest


def test_publication_figures_exist():
    fig_dir = Path("results/figures")
    assert fig_dir.exists(), "results/figures directory does not exist"
    
    expected_stems = [
        "fig1_forecast_vs_actual_95bands",
        "fig2_conditional_volatility_vs_rv",
        "fig3_var_es_violations",
        "fig4_model_ranking_heatmap",
        "fig5_diebold_mariano_heatmap",
        "fig6_interval_coverage_vs_nominal",
        "fig7_ml_seed_variability_boxplots",
        "fig8_skill_vs_horizon",
    ]
    
    for stem in expected_stems:
        png_path = fig_dir / f"{stem}.png"
        pdf_path = fig_dir / f"{stem}.pdf"
        
        assert png_path.exists(), f"Missing PNG figure: {png_path}"
        assert pdf_path.exists(), f"Missing PDF figure: {pdf_path}"
        
        # Verify non-trivial size (> 5 KB)
        assert png_path.stat().st_size > 5000, f"PNG figure too small: {png_path}"
        assert pdf_path.stat().st_size > 5000, f"PDF figure too small: {pdf_path}"


def test_robustness_table_exists_and_valid():
    csv_path = Path("results/tables/robustness.csv")
    assert csv_path.exists(), "results/tables/robustness.csv does not exist"
    
    df = pd.read_csv(csv_path)
    assert not df.empty, "robustness.csv is empty"
    
    required_cols = ["check_id", "variation", "asset", "model", "rmse", "mae", "qlike", "cov95_pct", "var05_viol_pct", "kupiec_p05"]
    for col in required_cols:
        assert col in df.columns, f"Missing required column {col} in robustness.csv"
        
    # Check that all 4 dimensions are represented
    check_ids = set(df["check_id"].unique())
    expected_ids = {"Check_A_Rolling_Window", "Check_B_Distributions", "Check_C_Exclude_2020", "Check_D_Cross_Asset"}
    assert expected_ids.issubset(check_ids), f"Missing check dimensions in robustness.csv. Found: {check_ids}"


def test_robustness_markdown_report_exists():
    md_path = Path("ROBUSTNESS.md")
    assert md_path.exists(), "ROBUSTNESS.md does not exist"
    
    content = md_path.read_text(encoding="utf-8")
    assert len(content.strip()) > 100, "ROBUSTNESS.md content is too short"
    assert "Rolling" in content or "rolling" in content.lower()
    assert "Cross-Asset" in content or "cross-asset" in content.lower()
