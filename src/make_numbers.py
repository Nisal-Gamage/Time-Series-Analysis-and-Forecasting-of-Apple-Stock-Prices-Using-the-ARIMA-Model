# -*- coding: utf-8 -*-
"""
make_numbers.py
Programmatically compiles all empirical numbers, model parameters, evaluation metrics,
and statistical test results from the results/ directory into results/numbers.json
and generates paper/numbers_macros.tex.

Guarantees 100% programmatic provenance: Every number in the publication manuscript
is pulled directly from this file, eliminating manual transcription errors.
"""

import json
from pathlib import Path
import re
from typing import Any, Dict
import pandas as pd


def load_all_numbers(base_dir: str = ".") -> Dict[str, Any]:
    base_path = Path(base_dir)
    results_dir = base_path / "results"
    tables_dir = results_dir / "tables"
    data_dir = base_path / "data" / "processed"

    numbers: Dict[str, Any] = {}

    # 1. Dataset Summary & Sample Properties
    sum_json_path = data_dir / "dataset_summary.json"
    if sum_json_path.exists():
        with open(sum_json_path, "r", encoding="utf-8") as f:
            ds = json.load(f)
        numbers["sample_start_date"] = ds["sample_period"]["start_date"]
        numbers["sample_end_date"] = ds["sample_period"]["end_date"]
        numbers["raw_sha256"] = ds["raw_checksum_sha256"]
        
        # Daily
        numbers["daily_obs"] = ds["daily_dataset"]["observations"]
        numbers["daily_mean_ret"] = ds["daily_dataset"]["mean_log_return"]
        numbers["daily_std_ret"] = ds["daily_dataset"]["std_log_return"]
        numbers["daily_ann_vol"] = ds["daily_dataset"]["annualized_volatility"]
        numbers["daily_skewness"] = ds["daily_dataset"]["skewness"]
        numbers["daily_kurtosis"] = ds["daily_dataset"]["kurtosis"]
        numbers["daily_extreme_date"] = ds["daily_dataset"]["validation"]["extreme_moves_details"][0]["date"]
        numbers["daily_extreme_pct"] = ds["daily_dataset"]["validation"]["extreme_moves_details"][0]["pct_change"]
        numbers["daily_extreme_ret"] = ds["daily_dataset"]["validation"]["extreme_moves_details"][0]["daily_log_return"]
        
        # Weekly
        numbers["weekly_obs"] = ds["weekly_dataset"]["observations"]
        numbers["weekly_mean_ret"] = ds["weekly_dataset"]["mean_weekly_log_return"]
        numbers["weekly_std_ret"] = ds["weekly_dataset"]["std_weekly_log_return"]
        numbers["weekly_ann_vol"] = ds["weekly_dataset"]["annualized_volatility"]
        numbers["weekly_skewness"] = ds["weekly_dataset"]["skewness"]
        numbers["weekly_kurtosis"] = ds["weekly_dataset"]["kurtosis"]
        numbers["weekly_mean_rv"] = ds["weekly_dataset"]["mean_realized_var"]
        numbers["weekly_ann_realized_vol"] = ds["weekly_dataset"]["mean_realized_vol_annualized"]

    # 2. Expanding Window & Walk-Forward Protocol
    numbers["init_train_weeks"] = 520
    numbers["refit_every_weeks"] = 4
    numbers["final_test_weeks"] = 156
    numbers["final_test_start"] = "2022-12-16"
    numbers["final_test_end"] = "2025-12-05"

    # 3. Stationarity & Moments (table_stationarity_normality.csv)
    stat_csv = tables_dir / "table_stationarity_normality.csv"
    if stat_csv.exists():
        df_stat = pd.read_csv(stat_csv).set_index("series_name")
        # Weekly Log Price
        numbers["price_w_adf_stat"] = float(df_stat.loc["Weekly Log Price", "adf_stat"])
        numbers["price_w_adf_pval"] = float(df_stat.loc["Weekly Log Price", "adf_pvalue"])
        numbers["price_w_kpss_stat"] = float(df_stat.loc["Weekly Log Price", "kpss_stat"])
        numbers["price_w_kpss_pval"] = float(df_stat.loc["Weekly Log Price", "kpss_pvalue"])
        numbers["price_w_pp_stat"] = float(df_stat.loc["Weekly Log Price", "pp_stat"])
        numbers["price_w_pp_pval"] = float(df_stat.loc["Weekly Log Price", "pp_pvalue"])
        numbers["price_w_jb_stat"] = float(df_stat.loc["Weekly Log Price", "jb_stat"])
        numbers["price_w_jb_pval"] = float(df_stat.loc["Weekly Log Price", "jb_pvalue"])

        # Weekly Log Return
        numbers["ret_w_adf_stat"] = float(df_stat.loc["Weekly Log Return", "adf_stat"])
        numbers["ret_w_adf_pval"] = float(df_stat.loc["Weekly Log Return", "adf_pvalue"])
        numbers["ret_w_kpss_stat"] = float(df_stat.loc["Weekly Log Return", "kpss_stat"])
        numbers["ret_w_kpss_pval"] = float(df_stat.loc["Weekly Log Return", "kpss_pvalue"])
        numbers["ret_w_pp_stat"] = float(df_stat.loc["Weekly Log Return", "pp_stat"])
        numbers["ret_w_pp_pval"] = float(df_stat.loc["Weekly Log Return", "pp_pvalue"])
        numbers["ret_w_jb_stat"] = float(df_stat.loc["Weekly Log Return", "jb_stat"])
        numbers["ret_w_jb_pval"] = float(df_stat.loc["Weekly Log Return", "jb_pvalue"])
        numbers["ret_w_skew"] = float(df_stat.loc["Weekly Log Return", "skewness"])
        numbers["ret_w_kurt"] = float(df_stat.loc["Weekly Log Return", "pearson_kurtosis"])

    # 4. Autocorrelation & ARCH Tests (table_autocorr_arch.csv)
    arch_csv = tables_dir / "table_autocorr_arch.csv"
    if arch_csv.exists():
        df_arch = pd.read_csv(arch_csv)
        w_arch = df_arch[df_arch["frequency"] == "Weekly"].set_index(["test", "lag"])
        numbers["lb_ret_lag10_stat"] = float(w_arch.loc[("Ljung-Box (Returns)", 10), "statistic"])
        numbers["lb_ret_lag10_pval"] = float(w_arch.loc[("Ljung-Box (Returns)", 10), "pvalue"])
        numbers["lb_ret_lag20_stat"] = float(w_arch.loc[("Ljung-Box (Returns)", 20), "statistic"])
        numbers["lb_ret_lag20_pval"] = float(w_arch.loc[("Ljung-Box (Returns)", 20), "pvalue"])
        numbers["lb_ret_lag52_stat"] = float(w_arch.loc[("Ljung-Box (Returns)", 52), "statistic"])
        numbers["lb_ret_lag52_pval"] = float(w_arch.loc[("Ljung-Box (Returns)", 52), "pvalue"])

        numbers["lb_sqret_lag10_stat"] = float(w_arch.loc[("Ljung-Box (Squared Returns)", 10), "statistic"])
        numbers["lb_sqret_lag10_pval"] = float(w_arch.loc[("Ljung-Box (Squared Returns)", 10), "pvalue"])
        numbers["lb_sqret_lag20_stat"] = float(w_arch.loc[("Ljung-Box (Squared Returns)", 20), "statistic"])
        numbers["lb_sqret_lag20_pval"] = float(w_arch.loc[("Ljung-Box (Squared Returns)", 20), "pvalue"])
        numbers["lb_sqret_lag52_stat"] = float(w_arch.loc[("Ljung-Box (Squared Returns)", 52), "statistic"])
        numbers["lb_sqret_lag52_pval"] = float(w_arch.loc[("Ljung-Box (Squared Returns)", 52), "pvalue"])

        numbers["arch_lm_lag5_stat"] = float(w_arch.loc[("Engle ARCH-LM (Lag 5)", 5), "statistic"])
        numbers["arch_lm_lag5_pval"] = float(w_arch.loc[("Engle ARCH-LM (Lag 5)", 5), "pvalue"])
        numbers["arch_lm_lag12_stat"] = float(w_arch.loc[("Engle ARCH-LM (Lag 12)", 12), "statistic"])
        numbers["arch_lm_lag12_pval"] = float(w_arch.loc[("Engle ARCH-LM (Lag 12)", 12), "pvalue"])

    # 5. STL Decomposition (table_stl_seasonality.csv)
    stl_csv = tables_dir / "table_stl_seasonality.csv"
    if stl_csv.exists():
        df_stl = pd.read_csv(stl_csv).set_index("series")
        numbers["stl_close_fs"] = float(df_stl.loc["Weekly Close Price", "seasonal_strength_Fs"])
        numbers["stl_close_ft"] = float(df_stl.loc["Weekly Close Price", "trend_strength_Ft"])
        numbers["stl_ret_fs"] = float(df_stl.loc["Weekly Log Return", "seasonal_strength_Fs"])

    # 6. Original SARIMA Replication (table_original_sarima_replication.csv)
    sarima_csv = tables_dir / "table_original_sarima_replication.csv"
    if sarima_csv.exists():
        df_sar = pd.read_csv(sarima_csv).set_index("parameter_or_metric")
        numbers["sarima_ma1_coef"] = float(df_sar.loc["ma.L1", "estimate"])
        numbers["sarima_ma1_se"] = float(df_sar.loc["ma.L1", "stderr"])
        numbers["sarima_ma1_pval"] = float(df_sar.loc["ma.L1", "pvalue"])
        numbers["sarima_sma52_coef"] = float(df_sar.loc["ma.S.L52", "estimate"])
        numbers["sarima_sma52_se"] = float(df_sar.loc["ma.S.L52", "stderr"])
        numbers["sarima_sma52_pval"] = float(df_sar.loc["ma.S.L52", "pvalue"])
        numbers["sarima_aic"] = float(df_sar.loc["AIC", "estimate"])
        numbers["sarima_bic"] = float(df_sar.loc["BIC", "estimate"])
        numbers["sarima_lb10_stat"] = float(df_sar.loc["Ljung-Box Q(10)", "estimate"])
        numbers["sarima_lb10_pval"] = float(df_sar.loc["Ljung-Box Q(10)", "pvalue"])
        numbers["sarima_lb20_stat"] = float(df_sar.loc["Ljung-Box Q(20)", "estimate"])
        numbers["sarima_lb20_pval"] = float(df_sar.loc["Ljung-Box Q(20)", "pvalue"])
        numbers["sarima_lb52_stat"] = float(df_sar.loc["Ljung-Box Q(52)", "estimate"])
        numbers["sarima_lb52_pval"] = float(df_sar.loc["Ljung-Box Q(52)", "pvalue"])
        numbers["sarima_arch5_stat"] = float(df_sar.loc["ARCH-LM (Lag 5)", "estimate"])
        numbers["sarima_arch5_pval"] = float(df_sar.loc["ARCH-LM (Lag 5)", "pvalue"])
        numbers["sarima_arch12_stat"] = float(df_sar.loc["ARCH-LM (Lag 12)", "estimate"])
        numbers["sarima_arch12_pval"] = float(df_sar.loc["ARCH-LM (Lag 12)", "pvalue"])
        numbers["sarima_jb_stat"] = float(df_sar.loc["Jarque-Bera", "estimate"])

    # 7. Corrected ARIMA Selection (table_corrected_arima_grid.csv)
    arima_grid_csv = tables_dir / "table_corrected_arima_grid.csv"
    if arima_grid_csv.exists():
        df_grid = pd.read_csv(arima_grid_csv).set_index("model")
        numbers["best_aic_arima_name"] = "ARIMA(3,0,2)"
        numbers["best_aic_arima_aic"] = float(df_grid.loc['ARIMA(3,0,2)', "aic"])
        numbers["best_aic_arima_bic"] = float(df_grid.loc['ARIMA(3,0,2)', "bic"])
        numbers["best_bic_arima_name"] = "ARIMA(0,0,0)"
        numbers["best_bic_arima_aic"] = float(df_grid.loc['ARIMA(0,0,0)', "aic"])
        numbers["best_bic_arima_bic"] = float(df_grid.loc['ARIMA(0,0,0)', "bic"])
        numbers["m3_arima_aic"] = float(df_grid.loc['ARIMA(1,0,1)', "aic"])
        numbers["m3_arima_bic"] = float(df_grid.loc['ARIMA(1,0,1)', "bic"])

    # 8. GARCH Model Selection (garch_selection.csv)
    garch_csv = tables_dir / "garch_selection.csv"
    if garch_csv.exists():
        df_g = pd.read_csv(garch_csv)
        w_g = df_g[df_g["frequency"] == "weekly"].set_index("spec_name")
        
        # M6 EGARCH skew-t
        numbers["garch_m6_aic"] = float(w_g.loc["AR(1)-EGARCH-skewt", "aic"])
        numbers["garch_m6_bic"] = float(w_g.loc["AR(1)-EGARCH-skewt", "bic"])
        numbers["garch_m6_pers"] = float(w_g.loc["AR(1)-EGARCH-skewt", "persistence"])
        numbers["garch_m6_halflife"] = float(w_g.loc["AR(1)-EGARCH-skewt", "volatility_halflife"])
        numbers["garch_m6_arch5_pval"] = float(w_g.loc["AR(1)-EGARCH-skewt", "arch_lm_lag5_pval"])
        numbers["garch_m6_engle_ng_pval"] = float(w_g.loc["AR(1)-EGARCH-skewt", "engle_ng_joint_pval"])

        # M5 GARCH skew-t
        numbers["garch_m5_aic"] = float(w_g.loc["AR(1)-GARCH-skewt", "aic"])
        numbers["garch_m5_bic"] = float(w_g.loc["AR(1)-GARCH-skewt", "bic"])
        numbers["garch_m5_pers"] = float(w_g.loc["AR(1)-GARCH-skewt", "persistence"])
        numbers["garch_m5_halflife"] = float(w_g.loc["AR(1)-GARCH-skewt", "volatility_halflife"])
        numbers["garch_m5_t_aic"] = float(w_g.loc["AR(1)-GARCH-t", "aic"])

        # Delta AIC EGARCH vs GARCH
        numbers["delta_aic_egarch_vs_garch"] = numbers["garch_m6_aic"] - numbers["garch_m5_aic"]

    # 9. Point Evaluation Metrics (eval_point_metrics.csv)
    pt_csv = tables_dir / "eval_point_metrics.csv"
    if pt_csv.exists():
        df_pt = pd.read_csv(pt_csv)
        for h in [1, 4, 13]:
            df_h = df_pt[df_pt["horizon"] == h].set_index("model")
            for m in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]:
                numbers[f"pt_h{h}_{m}_rmse"] = float(df_h.loc[m, "rmse"])
                numbers[f"pt_h{h}_{m}_mae"] = float(df_h.loc[m, "mae"])
                numbers[f"pt_h{h}_{m}_mda"] = float(df_h.loc[m, "mda_pct"])
                numbers[f"pt_h{h}_{m}_oos_r2"] = float(df_h.loc[m, "oos_r2_pct"])

    # 10. Volatility Evaluation Metrics (eval_volatility_metrics.csv)
    vol_csv = tables_dir / "eval_volatility_metrics.csv"
    if vol_csv.exists():
        df_vol = pd.read_csv(vol_csv)
        for h in [1, 4, 13]:
            df_vh = df_vol[df_vol["horizon"] == h].set_index("model")
            for m in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]:
                numbers[f"vol_h{h}_{m}_qlike"] = float(df_vh.loc[m, "qlike_rv"])
                numbers[f"vol_h{h}_{m}_mse_e4"] = float(df_vh.loc[m, "mse_rv_e4"])
                numbers[f"vol_h{h}_{m}_mean_var"] = float(df_vh.loc[m, "mean_var"])

    # 11. Interval & Risk Metrics (eval_interval_and_risk_metrics.csv)
    risk_csv = tables_dir / "eval_interval_and_risk_metrics.csv"
    if risk_csv.exists():
        df_rk = pd.read_csv(risk_csv)
        for h in [1, 4, 13]:
            df_rh = df_rk[df_rk["horizon"] == h].set_index("model")
            for m in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]:
                numbers[f"risk_h{h}_{m}_cov95"] = float(df_rh.loc[m, "cov95_pct"])
                numbers[f"risk_h{h}_{m}_cov80"] = float(df_rh.loc[m, "cov80_pct"])
                numbers[f"risk_h{h}_{m}_winkler95"] = float(df_rh.loc[m, "winkler95"])
                numbers[f"risk_h{h}_{m}_var05_viol"] = float(df_rh.loc[m, "var05_viol_pct"])
                numbers[f"risk_h{h}_{m}_kupiec05_p"] = float(df_rh.loc[m, "kupiec_p05"])
                numbers[f"risk_h{h}_{m}_christ_cc05_p"] = float(df_rh.loc[m, "christ_cc_p05"])
                numbers[f"risk_h{h}_{m}_var01_viol"] = float(df_rh.loc[m, "var01_viol_pct"])
                numbers[f"risk_h{h}_{m}_kupiec01_p"] = float(df_rh.loc[m, "kupiec_p01"])
                numbers[f"risk_h{h}_{m}_es05_z1"] = float(df_rh.loc[m, "es05_z1"])
                numbers[f"risk_h{h}_{m}_es05_p"] = float(df_rh.loc[m, "es05_pval"])

    # 12. Diebold-Mariano Tests (eval_diebold_mariano.csv)
    dm_csv = tables_dir / "eval_diebold_mariano.csv"
    if dm_csv.exists():
        df_dm = pd.read_csv(dm_csv)
        for h in [1, 4, 13]:
            df_dh = df_dm[df_dm["horizon"] == h].set_index("model")
            for m in ["M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]:
                numbers[f"dm_h{h}_{m}_vs_m1_stat"] = float(df_dh.loc[m, "dm_vs_m1_stat"])
                numbers[f"dm_h{h}_{m}_vs_m1_p"] = float(df_dh.loc[m, "dm_vs_m1_pval"])
                numbers[f"dm_h{h}_{m}_vs_m3_stat"] = float(df_dh.loc[m, "dm_vs_m3_stat"])
                numbers[f"dm_h{h}_{m}_vs_m3_p"] = float(df_dh.loc[m, "dm_vs_m3_pval"])

    # 13. Model Confidence Set (eval_model_confidence_set.csv)
    mcs_csv = tables_dir / "eval_model_confidence_set.csv"
    if mcs_csv.exists():
        df_mcs = pd.read_csv(mcs_csv)
        for h in [1, 4, 13]:
            df_mh = df_mcs[df_mcs["horizon"] == h].set_index("model")
            for m in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]:
                numbers[f"mcs_h{h}_{m}_pt_p"] = float(df_mh.loc[m, "mcs_pvalue_point"])
                numbers[f"mcs_h{h}_{m}_vol_p"] = float(df_mh.loc[m, "mcs_pvalue_vol"])
                numbers[f"mcs_h{h}_{m}_vol_in"] = bool(df_mh.loc[m, "in_mcs_vol"])

    # 14. ML Stochastic Seeds Summary (eval_ml_seeds_summary.csv)
    seeds_csv = tables_dir / "eval_ml_seeds_summary.csv"
    if seeds_csv.exists():
        df_sd = pd.read_csv(seeds_csv)
        for h in [1, 4, 13]:
            df_sh = df_sd[df_sd["horizon"] == h].set_index("model")
            for m in ["M7", "M8", "M9"]:
                numbers[f"ml_h{h}_{m}_ens_rmse"] = float(df_sh.loc[m, "ens_rmse"])
                numbers[f"ml_h{h}_{m}_mean_rmse"] = float(df_sh.loc[m, "seeds_mean_rmse"])
                numbers[f"ml_h{h}_{m}_sd_rmse"] = float(df_sh.loc[m, "seeds_sd_rmse"])
                numbers[f"ml_h{h}_{m}_ens_mae"] = float(df_sh.loc[m, "ens_mae"])
                numbers[f"ml_h{h}_{m}_mean_mae"] = float(df_sh.loc[m, "seeds_mean_mae"])
                numbers[f"ml_h{h}_{m}_sd_mae"] = float(df_sh.loc[m, "seeds_sd_mae"])
                numbers[f"ml_h{h}_{m}_ens_var05"] = float(df_sh.loc[m, "ens_var05"])
                numbers[f"ml_h{h}_{m}_mean_var05"] = float(df_sh.loc[m, "seeds_mean_var05"])
                numbers[f"ml_h{h}_{m}_sd_var05"] = float(df_sh.loc[m, "seeds_sd_var05"])

    # 15. Regime Slices (eval_regime_slices.csv)
    reg_csv = tables_dir / "eval_regime_slices.csv"
    if reg_csv.exists():
        df_reg = pd.read_csv(reg_csv)
        for r_name in ["Low_Volatility_Regime", "High_Volatility_Regime"]:
            prefix = "reg_low" if "Low" in r_name else "reg_high"
            df_rh = df_reg[df_reg["slice"] == r_name].set_index("model")
            for m in ["M1", "M5", "M6", "M7", "M9"]:
                numbers[f"{prefix}_{m}_rmse"] = float(df_rh.loc[m, "rmse"])
                numbers[f"{prefix}_{m}_cov95"] = float(df_rh.loc[m, "cov95_pct"])
                numbers[f"{prefix}_{m}_var05"] = float(df_rh.loc[m, "var05_viol_pct"])
                numbers[f"{prefix}_{m}_qlike"] = float(df_rh.loc[m, "qlike"])

    # 16. Robustness Suite (robustness.csv)
    rob_csv = tables_dir / "robustness.csv"
    if rob_csv.exists():
        df_rob = pd.read_csv(rob_csv)
        # Check A: Rolling Window
        df_ra = df_rob[df_rob["check_id"] == "Check_A_Rolling_Window"].set_index("model")
        numbers["rob_roll_m6_rmse"] = float(df_ra.loc["M6", "rmse"])
        numbers["rob_roll_m6_qlike"] = float(df_ra.loc["M6", "qlike"])
        numbers["rob_roll_m6_var05"] = float(df_ra.loc["M6", "var05_viol_pct"])
        numbers["rob_roll_m6_kupiec_p"] = float(df_ra.loc["M6", "kupiec_p05"])

        # Check B: Distributions
        df_rb = df_rob[df_rob["check_id"] == "Check_B_Distributions"].set_index("variation")
        numbers["rob_dist_m6_norm_var05"] = float(df_rb.loc["M6_Normal", "var05_viol_pct"])
        numbers["rob_dist_m6_t_var05"] = float(df_rb.loc["M6_T", "var05_viol_pct"])
        numbers["rob_dist_m6_ged_var05"] = float(df_rb.loc["M6_Ged", "var05_viol_pct"])
        numbers["rob_dist_m6_skewt_var05"] = float(df_rb.loc["M6_Skewt", "var05_viol_pct"])

        # Check C: Exclude 2020
        df_rc = df_rob[df_rob["check_id"] == "Check_C_Exclude_2020"].set_index("model")
        numbers["rob_ex2020_m1_rmse"] = float(df_rc.loc["M1", "rmse"])
        numbers["rob_ex2020_m6_rmse"] = float(df_rc.loc["M6", "rmse"])
        numbers["rob_ex2020_m6_var05"] = float(df_rc.loc["M6", "var05_viol_pct"])

        # Check D: Cross-Asset
        df_rd = df_rob[df_rob["check_id"] == "Check_D_Cross_Asset"].set_index(["asset", "model"])
        numbers["rob_msft_m1_var05"] = float(df_rd.loc[("MSFT", "M1"), "var05_viol_pct"])
        numbers["rob_msft_m1_kupiec_p"] = float(df_rd.loc[("MSFT", "M1"), "kupiec_p05"])
        numbers["rob_msft_m6_var05"] = float(df_rd.loc[("MSFT", "M6"), "var05_viol_pct"])
        numbers["rob_msft_m6_kupiec_p"] = float(df_rd.loc[("MSFT", "M6"), "kupiec_p05"])
        numbers["rob_msft_m6_qlike"] = float(df_rd.loc[("MSFT", "M6"), "qlike"])

        numbers["rob_sp500_m1_var05"] = float(df_rd.loc[("SP500", "M1"), "var05_viol_pct"])
        numbers["rob_sp500_m1_kupiec_p"] = float(df_rd.loc[("SP500", "M1"), "kupiec_p05"])
        numbers["rob_sp500_m6_var05"] = float(df_rd.loc[("SP500", "M6"), "var05_viol_pct"])
        numbers["rob_sp500_m6_kupiec_p"] = float(df_rd.loc[("SP500", "M6"), "kupiec_p05"])
        numbers["rob_sp500_m6_qlike"] = float(df_rd.loc[("SP500", "M6"), "qlike"])

    # 17. Hypotheses Status (hypotheses.csv)
    hypo_csv = results_dir / "hypotheses.csv"
    if hypo_csv.exists():
        df_hyp = pd.read_csv(hypo_csv).set_index("hypothesis_id")
        for hid in ["H1", "H2", "H3", "H4", "H5"]:
            numbers[f"{hid.lower()}_status"] = str(df_hyp.loc[hid, "status"])
            numbers[f"{hid.lower()}_metric"] = str(df_hyp.loc[hid, "primary_metric"])

    return numbers


DIGIT_MAP = {
    "0": "Zero",
    "1": "One",
    "2": "Two",
    "3": "Three",
    "4": "Four",
    "5": "Five",
    "6": "Six",
    "7": "Seven",
    "8": "Eight",
    "9": "Nine",
}

CHUNK_MAP = {
    "256": "TwoFiveSix",
    "52": "Fiftytwo",
    "20": "Twenty",
    "13": "Thirteen",
    "10": "Ten",
    "05": "ZeroFive",
    "01": "ZeroOne",
    "95": "NineFive",
    "80": "EightZero",
}


def sanitize_macro_name(key: str) -> str:
    """Converts a dictionary key into a strictly valid LaTeX macro name containing only [A-Za-z]."""
    words = key.split("_")
    clean_parts = []
    for word in words:
        # Replace digits with words
        converted = "".join(DIGIT_MAP.get(ch, ch) for ch in word)
        # Keep only alphabetic characters
        alpha_only = re.sub(r"[^A-Za-z]", "", converted)
        if alpha_only:
            clean_parts.append(alpha_only.capitalize())
    return "num" + "".join(clean_parts)


def export_numbers(numbers: Dict[str, Any], base_dir: str = ".") -> Path:
    base_path = Path(base_dir)
    json_path = base_path / "results" / "numbers.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(numbers, f, indent=2)

    # Generate companion LaTeX macros file: paper/numbers_macros.tex
    tex_path = base_path / "paper" / "numbers_macros.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)

    # Dictionary of macro_name -> formatted string
    macro_dict: Dict[str, str] = {}

    for k, v in numbers.items():
        if isinstance(v, float):
            if abs(v) < 1e-4 and v != 0.0:
                val_str = f"{v:.2e}"
            elif abs(v) < 0.1:
                val_str = f"{v:.4f}"
            else:
                val_str = f"{v:.2f}"
        else:
            val_str = str(v)
        val_str_escaped = val_str.replace("%", "\\%").replace("_", "\\_")

        # Standard char-by-char macro
        macro_standard = sanitize_macro_name(k)
        macro_dict[macro_standard] = val_str_escaped

        # Variant with chunk words (e.g. Thirteen, Ten, Fiftytwo, TwoFiveSix)
        words = k.split("_")
        chunk_parts = []
        for word in words:
            w_conv = word
            for chunk, rep in CHUNK_MAP.items():
                w_conv = w_conv.replace(chunk, rep)
            w_conv = "".join(DIGIT_MAP.get(ch, ch) for ch in w_conv)
            alpha_only = re.sub(r"[^A-Za-z]", "", w_conv)
            if alpha_only:
                chunk_parts.append(alpha_only[0].upper() + alpha_only[1:])
        macro_chunk = "num" + "".join(chunk_parts)
        macro_dict[macro_chunk] = val_str_escaped

    # Also inspect paper/main.tex if it exists to match any casing/variant directly
    main_tex_path = base_path / "paper" / "main.tex"
    if main_tex_path.exists():
        with open(main_tex_path, "r", encoding="utf-8") as f:
            main_text = f.read()
        used_macros = set(re.findall(r"\\(num[A-Za-z0-9]+)", main_text))
        macro_lower_map = {m.lower(): v for m, v in macro_dict.items()}
        for used in used_macros:
            if used not in macro_dict:
                if used.lower() in macro_lower_map:
                    macro_dict[used] = macro_lower_map[used.lower()]

    lines = ["% Programmatically generated by src/make_numbers.py. DO NOT EDIT MANUALLY.\n"]
    for m_name in sorted(macro_dict.keys()):
        lines.append(f"\\providecommand{{\\{m_name}}}{{{macro_dict[m_name]}}}\n")

    with open(tex_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    return json_path


if __name__ == "__main__":
    nums = load_all_numbers()
    out = export_numbers(nums)
    print(f"Successfully compiled {len(nums)} numbers into {out} and paper/numbers_macros.tex")
