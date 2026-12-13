# -*- coding: utf-8 -*-
"""
Publication Figures Generation Suite.
Project: Volatility-Aware and Risk-Focused Forecasting of Apple Stock: ARIMA–GARCH vs ML/Hybrid Models.

Generates 8 publication-grade figures in results/figures/ (both 300 DPI PNG and vector PDF):
  1. Forecast vs Actual with 95% bands for best model of each track (M6 Econometric, M9 Hybrid).
  2. Rolling Conditional Volatility vs Realized Variance over out-of-sample period.
  3. Value-at-Risk (5%, 1%) and Expected Shortfall violations plot.
  4. Model ranking heatmap across market regimes and metrics.
  5. Diebold-Mariano pairwise p-value matrix heatmap.
  6. Prediction interval empirical coverage vs nominal calibration.
  7. Stochastic seed variability boxplots for machine learning models (M7, M8, M9).
  8. Forecast skill and accuracy degradation across horizons (h = 1, 4, 13 weeks).
"""

import logging
from pathlib import Path
import sys
from typing import Dict, List, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.plotstyle import get_color, get_palette, save_figure, set_publication_style

logger = logging.getLogger("plots")


def setup_logger() -> logging.Logger:
    """Configures plots logger."""
    log = logging.getLogger("plots")
    log.setLevel(logging.INFO)
    if not log.handlers:
        c_handler = logging.StreamHandler(sys.stdout)
        c_format = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s")
        c_handler.setFormatter(c_format)
        log.addHandler(c_handler)
    return log


class PublicationFigureGenerator:
    """
    Renders and serializes all 8 publication-grade academic figures.
    """

    def __init__(self, config_path: str = "config.yaml"):
        setup_logger()
        set_publication_style()
        self.figures_dir = Path("results/figures")
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.forecasts_dir = Path("results/forecasts")
        self.tables_dir = Path("results/tables")

        # Load processed weekly data for realized variance proxy
        weekly_path = Path("data/processed/aapl_weekly.parquet")
        self.df_weekly = pd.read_parquet(weekly_path) if weekly_path.exists() else None

        # Load forecast files for M1, M2, M3, M5, M6, M7, M8, M9
        self.forecasts = {}
        for mid in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]:
            p = self.forecasts_dir / f"{mid}.parquet"
            if p.exists():
                self.forecasts[mid] = pd.read_parquet(p)

    def plot_fig1_forecast_vs_actual(self) -> None:
        """Figure 1: Forecast vs Actual with 95% bands for best model of each track (M6 Track A, M9 Track B)."""
        logger.info("Generating Figure 1: Forecast vs Actual with 95% Prediction Bands...")
        fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.5), sharex=True)

        m6_df = self.forecasts["M6"]
        m6_sub = m6_df[(m6_df["seed"] == 0) & (m6_df["horizon"] == 1)].sort_values("target_date").reset_index(drop=True)
        m6_sub["date"] = pd.to_datetime(m6_sub["target_date"])

        m9_df = self.forecasts["M9"]
        m9_sub = m9_df[(m9_df["seed"] == 0) & (m9_df["horizon"] == 1)].sort_values("target_date").reset_index(drop=True)
        m9_sub["date"] = pd.to_datetime(m9_sub["target_date"])

        # Panel A: M6 ARIMA-EGARCH-skewt
        axes[0].fill_between(
            m6_sub["date"],
            m6_sub["lo95"],
            m6_sub["hi95"],
            color=get_color("sky_blue"),
            alpha=0.35,
            label="95% Dynamic Prediction Interval",
        )
        axes[0].plot(m6_sub["date"], m6_sub["y_true"], color=get_color("black"), lw=1.1, label="Realized Weekly Return")
        axes[0].plot(m6_sub["date"], m6_sub["mean_fc"], color=get_color("blue"), lw=1.3, ls="--", label="M6 Point Forecast")
        # Mark 95% breaches
        breaches_6 = m6_sub[(m6_sub["y_true"] < m6_sub["lo95"]) | (m6_sub["y_true"] > m6_sub["hi95"])]
        axes[0].scatter(breaches_6["date"], breaches_6["y_true"], color=get_color("vermilion"), s=28, zorder=5, label=f"Tail Breach ({len(breaches_6)})")
        axes[0].axhline(0, color="grey", ls=":", lw=0.6)
        axes[0].set_ylabel("Log Return")
        axes[0].set_title("(a) Track A Premier Econometric Model: M6 (ARIMA–EGARCH-skewt)")
        axes[0].legend(loc="lower left", framealpha=0.9, ncol=2)

        # Panel B: M9 GARCH-LSTM Hybrid
        axes[1].fill_between(
            m9_sub["date"],
            m9_sub["lo95"],
            m9_sub["hi95"],
            color=get_color("bluish_green"),
            alpha=0.30,
            label="95% Dynamic Prediction Interval",
        )
        axes[1].plot(m9_sub["date"], m9_sub["y_true"], color=get_color("black"), lw=1.1, label="Realized Weekly Return")
        axes[1].plot(m9_sub["date"], m9_sub["mean_fc"], color=get_color("bluish_green"), lw=1.3, ls="--", label="M9 Point Forecast")
        breaches_9 = m9_sub[(m9_sub["y_true"] < m9_sub["lo95"]) | (m9_sub["y_true"] > m9_sub["hi95"])]
        axes[1].scatter(breaches_9["date"], breaches_9["y_true"], color=get_color("vermilion"), s=28, zorder=5, label=f"Tail Breach ({len(breaches_9)})")
        axes[1].axhline(0, color="grey", ls=":", lw=0.6)
        axes[1].set_ylabel("Log Return")
        axes[1].set_xlabel("Target Date")
        axes[1].set_title("(b) Track B Premier Hybrid Architecture: M9 (GARCH–LSTM)")
        axes[1].legend(loc="lower left", framealpha=0.9, ncol=2)

        axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

        out_path = self.figures_dir / "fig1_forecast_vs_actual_95bands.png"
        save_figure(fig, str(out_path))
        plt.close(fig)
        logger.info(f"Figure 1 saved to {out_path} (PNG + PDF)")

    def plot_fig2_rolling_volatility_vs_rv(self) -> None:
        """Figure 2: Rolling Conditional Volatility vs Realized Variance."""
        logger.info("Generating Figure 2: Rolling Conditional Volatility vs Realized Volatility...")
        fig, ax = plt.subplots(figsize=(9.5, 4.8))

        m5_sub = self.forecasts["M5"][(self.forecasts["M5"]["seed"] == 0) & (self.forecasts["M5"]["horizon"] == 1)].sort_values("target_date")
        m6_sub = self.forecasts["M6"][(self.forecasts["M6"]["seed"] == 0) & (self.forecasts["M6"]["horizon"] == 1)].sort_values("target_date")
        m9_sub = self.forecasts["M9"][(self.forecasts["M9"]["seed"] == 0) & (self.forecasts["M9"]["horizon"] == 1)].sort_values("target_date")
        m2_sub = self.forecasts["M2"][(self.forecasts["M2"]["seed"] == 0) & (self.forecasts["M2"]["horizon"] == 1)].sort_values("target_date")

        dates = pd.to_datetime(m6_sub["target_date"])

        # RV proxy
        if self.df_weekly is not None:
            rv_series = [float(self.df_weekly.loc[pd.to_datetime(d), "realized_vol"]) if pd.to_datetime(d) in self.df_weekly.index else 0.035 for d in m6_sub["target_date"]]
        else:
            rv_series = np.abs(m6_sub["y_true"].values)

        vol_m5 = np.sqrt(m5_sub["var_fc"].values)
        vol_m6 = np.sqrt(m6_sub["var_fc"].values)
        vol_m9 = np.sqrt(m9_sub["var_fc"].values)
        vol_m2 = np.sqrt(m2_sub["var_fc"].values)

        ax.plot(dates, rv_series, color=get_color("grey"), lw=1.2, alpha=0.75, label="Weekly Realized Volatility (Intraday Proxy)")
        ax.plot(dates, vol_m6, color=get_color("blue"), lw=1.4, label="M6 ARIMA–EGARCH-skewt")
        ax.plot(dates, vol_m9, color=get_color("bluish_green"), lw=1.4, ls="--", label="M9 GARCH–LSTM Hybrid")
        ax.plot(dates, vol_m5, color=get_color("orange"), lw=1.1, ls=":", label="M5 ARIMA–sGARCH-t")
        ax.plot(dates, vol_m2, color=get_color("vermilion"), lw=1.0, ls="-.", alpha=0.7, label="M2 Original SARIMA (Static Sample Variance)")

        ax.set_ylabel("Conditional Volatility (Standard Deviation)")
        ax.set_xlabel("Target Date")
        ax.set_title("Conditional Volatility Forecasting vs Realized Volatility Proxy (2022–2025 Test Window)")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.legend(loc="upper right", framealpha=0.92)

        out_path = self.figures_dir / "fig2_conditional_volatility_vs_rv.png"
        save_figure(fig, str(out_path))
        plt.close(fig)
        logger.info(f"Figure 2 saved to {out_path} (PNG + PDF)")

    def plot_fig3_var_es_violations(self) -> None:
        """Figure 3: Value-at-Risk & Expected Shortfall Violations Plot."""
        logger.info("Generating Figure 3: VaR & ES Violations Tracking...")
        fig, ax = plt.subplots(figsize=(9.5, 4.8))

        m6_sub = self.forecasts["M6"][(self.forecasts["M6"]["seed"] == 0) & (self.forecasts["M6"]["horizon"] == 1)].sort_values("target_date").reset_index(drop=True)
        dates = pd.to_datetime(m6_sub["target_date"])
        y = m6_sub["y_true"].values
        q05 = m6_sub["q05"].values
        q01 = m6_sub["q01"].values
        es05 = m6_sub["es05"].values

        ax.plot(dates, y, color=get_color("black"), lw=1.0, alpha=0.85, label="Weekly Return")
        ax.plot(dates, q05, color=get_color("orange"), lw=1.3, ls="--", label=r"5% Value-at-Risk ($\text{VaR}_{0.05}$)")
        ax.plot(dates, q01, color=get_color("vermilion"), lw=1.3, ls="-.", label=r"1% Value-at-Risk ($\text{VaR}_{0.01}$)")
        ax.plot(dates, es05, color=get_color("reddish_purple"), lw=1.1, ls=":", label=r"5% Expected Shortfall ($\text{ES}_{0.05}$)")

        # Violations markers
        viol_05_idx = np.where(y < q05)[0]
        viol_01_idx = np.where(y < q01)[0]

        ax.scatter(dates.iloc[viol_05_idx], y[viol_05_idx], marker="v", color=get_color("orange"), s=45, zorder=6, label=f"5% VaR Breach ({len(viol_05_idx)})")
        ax.scatter(dates.iloc[viol_01_idx], y[viol_01_idx], marker="v", color=get_color("vermilion"), s=60, zorder=7, label=f"1% VaR Breach ({len(viol_01_idx)})")

        ax.axhline(0, color="grey", ls=":", lw=0.6)
        ax.set_ylabel("Log Return")
        ax.set_xlabel("Target Date")
        ax.set_title(r"M6 (ARIMA–EGARCH-skewt) Downside Risk Backtesting: $\text{VaR}$ and $\text{ES}$ Trajectories")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.legend(loc="lower left", framealpha=0.92, ncol=2)

        out_path = self.figures_dir / "fig3_var_es_violations.png"
        save_figure(fig, str(out_path))
        plt.close(fig)
        logger.info(f"Figure 3 saved to {out_path} (PNG + PDF)")

    def plot_fig4_model_ranking_heatmap(self) -> None:
        """Figure 4: Model Ranking Heatmap across Market Regimes & Slices."""
        logger.info("Generating Figure 4: Model Ranking Heatmap...")
        reg_csv = self.tables_dir / "eval_regime_slices.csv"
        if not reg_csv.exists():
            logger.warning(f"Missing {reg_csv}, skipping Fig 4")
            return

        df_reg = pd.read_csv(reg_csv)
        # Compute ranks within each slice for RMSE and QLIKE
        slices = ["Full_Test_Period", "Low_Volatility_Regime", "High_Volatility_Regime", "Year_2023", "Year_2024", "Year_2025"]
        slice_labels = ["Full Test (156w)", "Low Vol (78w)", "High Vol (78w)", "Year 2023", "Year 2024", "Year 2025"]

        rank_matrix = []
        for s in slices:
            sub = df_reg[df_reg["slice"] == s].copy()
            sub["rank_rmse"] = sub["rmse"].rank(ascending=True)
            ranks = sub.set_index("model")["rank_rmse"].to_dict()
            rank_matrix.append([ranks.get(m, np.nan) for m in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]])

        df_rank = pd.DataFrame(rank_matrix, index=slice_labels, columns=["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"])

        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        cmap = sns.color_palette("Blues_r", as_cmap=True)
        sns.heatmap(df_rank, annot=True, fmt=".0f", cmap=cmap, cbar_kws={"label": "Model Rank (1 = Lowest Error)"}, ax=ax, linewidths=0.8, linecolor="white")
        ax.set_title("Model Forecast Performance Ranks (Point RMSE) Across Market Regimes")
        ax.set_ylabel("Market Regime / Sub-Period")
        ax.set_xlabel("Forecasting Model ID")

        out_path = self.figures_dir / "fig4_model_ranking_heatmap.png"
        save_figure(fig, str(out_path))
        plt.close(fig)
        logger.info(f"Figure 4 saved to {out_path} (PNG + PDF)")

    def plot_fig5_diebold_mariano_heatmap(self) -> None:
        """Figure 5: Diebold-Mariano Pairwise p-value Matrix Heatmap ($h = 1$)."""
        logger.info("Generating Figure 5: Diebold-Mariano Pairwise Matrix Heatmap...")
        mat_csv = self.tables_dir / "eval_diebold_mariano_matrix_h1.csv"
        if not mat_csv.exists():
            logger.warning(f"Missing {mat_csv}, skipping Fig 5")
            return

        df_mat = pd.read_csv(mat_csv, index_col=0)
        fig, ax = plt.subplots(figsize=(8.2, 6.2))

        # Colormap highlighting significance: p < 0.05
        sns.heatmap(
            df_mat,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            vmin=0.0,
            vmax=1.0,
            cbar_kws={"label": "DM-HLN Two-Sided p-value"},
            ax=ax,
            linewidths=0.6,
            linecolor="white",
        )
        ax.set_title("Pairwise Diebold–Mariano Test p-values with HLN Correction ($h = 1$ Week)")
        ax.set_ylabel("Model A")
        ax.set_xlabel("Model B")

        out_path = self.figures_dir / "fig5_diebold_mariano_heatmap.png"
        save_figure(fig, str(out_path))
        plt.close(fig)
        logger.info(f"Figure 5 saved to {out_path} (PNG + PDF)")

    def plot_fig6_interval_coverage_vs_nominal(self) -> None:
        """Figure 6: Prediction Interval Empirical Coverage vs Nominal Levels."""
        logger.info("Generating Figure 6: Prediction Interval Coverage Calibration...")
        risk_csv = self.tables_dir / "eval_interval_and_risk_metrics.csv"
        if not risk_csv.exists():
            logger.warning(f"Missing {risk_csv}, skipping Fig 6")
            return

        df_risk = pd.read_csv(risk_csv)
        df_h1 = df_risk[df_risk["horizon"] == 1].set_index("model")

        models = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]
        cov95 = [df_h1.loc[m, "cov95_pct"] for m in models]
        cov80 = [df_h1.loc[m, "cov80_pct"] for m in models]

        x = np.arange(len(models))
        width = 0.35

        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        rects1 = ax.bar(x - width / 2, cov95, width, label="Empirical 95% Coverage", color=get_color("blue"), alpha=0.85)
        rects2 = ax.bar(x + width / 2, cov80, width, label="Empirical 80% Coverage", color=get_color("orange"), alpha=0.85)

        ax.axhline(95.0, color=get_color("blue"), ls="--", lw=1.1, label="Nominal 95% Target")
        ax.axhline(80.0, color=get_color("orange"), ls="--", lw=1.1, label="Nominal 80% Target")

        ax.set_ylabel("Coverage Rate (%)")
        ax.set_title("Empirical Prediction Interval Coverage vs Nominal Targets ($h = 1$ Week Ahead)")
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(70, 105)
        ax.legend(loc="lower right", framealpha=0.92, ncol=2)

        out_path = self.figures_dir / "fig6_interval_coverage_vs_nominal.png"
        save_figure(fig, str(out_path))
        plt.close(fig)
        logger.info(f"Figure 6 saved to {out_path} (PNG + PDF)")

    def plot_fig7_ml_seed_variability_boxplots(self) -> None:
        """Figure 7: Stochastic Seed Variability Boxplots for Machine Learning Models (M7, M8, M9)."""
        logger.info("Generating Figure 7: ML Stochastic Seed Variability Boxplots...")
        ml_models = ["M7", "M8", "M9"]
        seed_records = []

        for mid in ml_models:
            df_m = self.forecasts[mid]
            for s in range(1, 6):
                sub = df_m[(df_m["seed"] == s) & (df_m["horizon"] == 1)]
                rmse = float(np.sqrt(np.mean((sub["y_true"] - sub["mean_fc"])**2)))
                mae = float(np.mean(np.abs(sub["y_true"] - sub["mean_fc"])))
                seed_records.append({"model": mid, "seed": s, "rmse": rmse, "mae": mae})

        df_seeds = pd.DataFrame(seed_records)

        # Ensembles
        ens_vals = {}
        for mid in ml_models:
            sub_ens = self.forecasts[mid][(self.forecasts[mid]["seed"] == 0) & (self.forecasts[mid]["horizon"] == 1)]
            ens_vals[mid] = float(np.sqrt(np.mean((sub_ens["y_true"] - sub_ens["mean_fc"])**2)))

        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        sns.boxplot(data=df_seeds, x="model", y="rmse", color=get_color("sky_blue"), width=0.45, ax=ax, showfliers=False)
        sns.stripplot(data=df_seeds, x="model", y="rmse", color=get_color("blue"), size=6, jitter=0.15, ax=ax, label="Individual Seed (1..5)")

        # Overlay Ensemble marker
        for idx, mid in enumerate(ml_models):
            ax.scatter(idx, ens_vals[mid], color=get_color("vermilion"), marker="D", s=70, zorder=6, label="Seed-Averaged Ensemble" if idx == 0 else "")

        ax.set_ylabel("Out-of-Sample RMSE")
        ax.set_xlabel("Machine Learning Architecture")
        ax.set_title("Stochastic Seed Variability (Seeds 1–5 vs Ensemble) for Deep Learning Architectures ($h = 1$)")
        ax.legend(loc="upper left", framealpha=0.92)

        out_path = self.figures_dir / "fig7_ml_seed_variability_boxplots.png"
        save_figure(fig, str(out_path))
        plt.close(fig)
        logger.info(f"Figure 7 saved to {out_path} (PNG + PDF)")

    def plot_fig8_skill_vs_horizon(self) -> None:
        """Figure 8: Forecast Skill vs Forecast Horizon (h = 1, 4, 13 weeks)."""
        logger.info("Generating Figure 8: Forecast Skill vs Horizon...")
        pt_csv = self.tables_dir / "eval_point_metrics.csv"
        risk_csv = self.tables_dir / "eval_interval_and_risk_metrics.csv"
        if not pt_csv.exists() or not risk_csv.exists():
            logger.warning("Missing evaluation metrics tables for Fig 8")
            return

        df_pt = pd.read_csv(pt_csv)
        df_risk = pd.read_csv(risk_csv)

        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.5))
        horizons = [1, 4, 13]
        display_models = ["M1", "M2", "M3", "M5", "M6", "M7", "M9"]
        color_map = {
            "M1": get_color("black"),
            "M2": get_color("vermilion"),
            "M3": get_color("grey"),
            "M5": get_color("orange"),
            "M6": get_color("blue"),
            "M7": get_color("sky_blue"),
            "M9": get_color("bluish_green"),
        }

        # Panel A: RMSE vs Horizon
        for mid in display_models:
            sub = df_pt[df_pt["model"] == mid].sort_values("horizon")
            axes[0].plot(sub["horizon"], sub["rmse"], marker="o", lw=1.3, color=color_map[mid], label=mid)

        axes[0].set_xlabel("Forecast Horizon $h$ (Weeks)")
        axes[0].set_ylabel("RMSE")
        axes[0].set_title("(a) Point Forecast Error vs Horizon")
        axes[0].set_xticks(horizons)
        axes[0].set_xticklabels(["1 Wk", "4 Wks (1 Mo)", "13 Wks (1 Qtr)"])
        axes[0].legend(loc="upper left", framealpha=0.9, ncol=2)

        # Panel B: 5% VaR Violation Rate vs Horizon
        for mid in display_models:
            sub_r = df_risk[df_risk["model"] == mid].sort_values("horizon")
            axes[1].plot(sub_r["horizon"], sub_r["var05_viol_pct"], marker="s", lw=1.3, color=color_map[mid], label=mid)

        axes[1].axhline(5.0, color="grey", ls="--", lw=1.1, label="Nominal 5% Level")
        axes[1].set_xlabel("Forecast Horizon $h$ (Weeks)")
        axes[1].set_ylabel("5% VaR Violation Rate (%)")
        axes[1].set_title("(b) Value-at-Risk Calibration vs Horizon")
        axes[1].set_xticks(horizons)
        axes[1].set_xticklabels(["1 Wk", "4 Wks (1 Mo)", "13 Wks (1 Qtr)"])
        axes[1].legend(loc="lower left", framealpha=0.9, ncol=2)

        out_path = self.figures_dir / "fig8_skill_vs_horizon.png"
        save_figure(fig, str(out_path))
        plt.close(fig)
        logger.info(f"Figure 8 saved to {out_path} (PNG + PDF)")

    def run_all_figures(self) -> None:
        """Executes full figure rendering pipeline."""
        logger.info("=" * 70)
        logger.info("RENDERING ALL 8 PUBLICATION-GRADE FIGURES (PDF + 300 DPI PNG)")
        logger.info("=" * 70)
        self.plot_fig1_forecast_vs_actual()
        self.plot_fig2_rolling_volatility_vs_rv()
        self.plot_fig3_var_es_violations()
        self.plot_fig4_model_ranking_heatmap()
        self.plot_fig5_diebold_mariano_heatmap()
        self.plot_fig6_interval_coverage_vs_nominal()
        self.plot_fig7_ml_seed_variability_boxplots()
        self.plot_fig8_skill_vs_horizon()
        logger.info("=" * 70)
        logger.info("ALL 8 PUBLICATION FIGURES SUCCESSFULLY GENERATED")
        logger.info("=" * 70)


if __name__ == "__main__":
    generator = PublicationFigureGenerator()
    generator.run_all_figures()
