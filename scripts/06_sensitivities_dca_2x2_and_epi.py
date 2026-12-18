"""Evaluate sensitivity to timing, outcome definitions and calendar restrictions.

Estimate standardized risks and temporal associations. Additional analyses
of risk thresholds are retained for the research archive."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from adapter import setup_logger, write_summary_csv
from model_transformers import HarrellRCS

cohort_spec = importlib.util.spec_from_file_location("cohort_tools", PROJECT_ROOT / "scripts" / "04_build_deterministic_4site_cohorts.py")
cohort_tools = importlib.util.module_from_spec(cohort_spec)
cohort_spec.loader.exec_module(cohort_tools)
rhu = cohort_tools.rhu

model_spec = importlib.util.spec_from_file_location("model_tools", PROJECT_ROOT / "scripts" / "05_train_frozen_models_and_recalibration.py")
model_tools = importlib.util.module_from_spec(model_spec)
model_spec.loader.exec_module(model_tools)

OUT_ROOT = PROJECT_ROOT / "outputs" / "analysis"
COHORT_DIR = OUT_ROOT / "cohorts"
MODEL_DIR = (OUT_ROOT / "frozen_models") if (OUT_ROOT / "frozen_models").exists() else (PROJECT_ROOT / "models")
PRED_DIR = OUT_ROOT / "preds"
TABLE_DIR = OUT_ROOT / "tables"

CORE_DRUGS = ["ceftriaxone", "ciprofloxacin", "levofloxacin", "piperacillin_tazobactam"]
SITES = [
    ("mgb", "armd_mgb_v2", "MGB (MA, Development)"),
    ("utsw", "armd_utsw", "UTSW (TX, External)"),
    ("stanford", "armd_stanford", "Stanford (CA, External)"),
    ("ecuh", "armd_ecuh", "ECUH (NC, Rural External)"),
]


def load_frozen(drug: str, mode: str):
    obj = joblib.load(MODEL_DIR / f"{drug}_{mode}.joblib")
    assert obj["contains_gender"] is False
    return obj["pipeline"], obj["feature_cols"]


def build_epi_design(df: pd.DataFrame, drug: str, exp_col: str, ref_level: str, add_rcs_last_r: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    same_abx, other_abx = model_tools.DRUG_ABX_MAP[drug]
    w = df.copy()
    w["adi_imp"] = w["adi_state_rank_mean"].fillna(w["adi_state_rank_mean"].median())
    num_cols = [
        same_abx, other_abx,
        "proc_90d_any", "proc_90d_mechvent", "proc_90d_cvc", "proc_90d_dialysis", "proc_90d_surgery",
        "nh_visit_90d", "adi_imp", "adi_missing",
    ]
    cat_cols = ["age_bin", "setting_2grp", "culture_site", "lookback_bin"]

    levels = [lvl for lvl in sorted(w[exp_col].dropna().unique()) if lvl != ref_level]
    X_parts, exp_names = [], []
    for lvl in levels:
        cname = f"EXP__{lvl}"
        X_parts.append(pd.Series((w[exp_col] == lvl).astype(float).to_numpy(), name=cname, index=w.index))
        exp_names.append(cname)
    for c in num_cols:
        X_parts.append(pd.Series(w[c].fillna(0.0).astype(float).to_numpy(), name=c, index=w.index))
    if add_rcs_last_r:
        ld = np.log1p(np.clip(w["days_since_last_R"].astype(float).to_numpy(), 0.0, None)).reshape(-1, 1)
        B_spl = HarrellRCS(df=3).fit_transform(ld)
        for k in range(B_spl.shape[1]):
            X_parts.append(pd.Series(B_spl[:, k], name=f"rcs_lastR_{k}", index=w.index))
    for c in cat_cols:
        X_parts.append(pd.get_dummies(w[c].astype(str), prefix=c, drop_first=True, dtype=float))
    X = pd.concat(X_parts, axis=1)
    keep = [c for c in X.columns if X[c].nunique(dropna=True) > 1]
    X = sm.add_constant(X[keep], has_constant="add")
    return X, [c for c in exp_names if c in X.columns]


def fit_clustered_poisson_and_stdprob(
    df: pd.DataFrame, drug: str, exp_col: str, ref_level: str, levels_order: List[str], add_rcs_last_r: bool = False
) -> Dict[str, Dict[str, float]]:
    y = df["is_RI"].to_numpy(dtype=float)
    pids = df["patient_id"].astype(str).to_numpy()
    X, _ = build_epi_design(df, drug, exp_col, ref_level, add_rcs_last_r=add_rcs_last_r)
    res_p = sm.GLM(y, X, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": pids}, maxiter=100)

    X_no_c = X.drop(columns=["const"])
    lr = LogisticRegression(C=1e4, tol=1e-7, max_iter=2000, solver="lbfgs")
    lr.fit(X_no_c.to_numpy(dtype=float), y.astype(int))
    X_arr = X_no_c.to_numpy(dtype=float)
    col_idx = {c: i for i, c in enumerate(X_no_c.columns)}

    out: Dict[str, Dict[str, float]] = {}
    for lvl in levels_order:
        sub_m = (df[exp_col] == lvl).to_numpy()
        n_l = int(sub_m.sum())
        crude = 100.0 * float(y[sub_m].mean()) if n_l > 0 else np.nan
        X_cf = X_arr.copy()
        for c, idx in col_idx.items():
            if c.startswith("EXP__"):
                X_cf[:, idx] = 0.0
        cname = f"EXP__{lvl}"
        if lvl != ref_level and cname in col_idx:
            X_cf[:, col_idx[cname]] = 1.0
        std_p = 100.0 * float(lr.predict_proba(X_cf)[:, 1].mean())
        if lvl == ref_level:
            arr, lo, hi, pv = 1.0, 1.0, 1.0, np.nan
        elif cname in res_p.params.index:
            b, se = float(res_p.params[cname]), float(res_p.bse[cname])
            arr, lo, hi, pv = float(np.exp(b)), float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se)), float(res_p.pvalues[cname])
        else:
            arr, lo, hi, pv = np.nan, np.nan, np.nan, np.nan
        out[lvl] = {"N": n_l, "crude_pct": crude, "std_pct": std_p, "aRR": arr, "aRR_lo": lo, "aRR_hi": hi, "p": pv}
    return out


def run_s4a_and_s4c(logger) -> None:
    logger.info("=== [1/6] Running Table S4A (Lag Buffers) & Table S4C (Tie + Stanford Curated, BOTH Path B & Uniform Strong) ===")
    df_main = pd.read_csv(TABLE_DIR / "table_main_zerorefit_pathB.csv")
    s4a_rows, s4c_rows = [], []

    for s_idx, (site_key, ds_name, site_lbl) in enumerate(SITES[1:], start=1):
        con = cohort_tools.open_site_connection(site_key, ds_name, threads=8)
        for d_idx, drug in enumerate(CORE_DRUGS):
            p_m1, c_m1 = load_frozen(drug, "M1_History_Plus_Process")
            p_mr, c_mr = load_frozen(drug, "M_Recent_Plus_Process")
            p_m2, c_m2 = load_frozen(drug, "M2_Full")
            p_sb, c_sb = load_frozen(drug, "M_Strong_Recent_FixedWin")
            p_sf, c_sf = load_frozen(drug, "M_Strong_Full")
            bseed = 1000 + s_idx * 100 + d_idx

            for lag in (15, 21, 30):
                df = pd.read_parquet(COHORT_DIR / f"{site_key}_{drug}_det15.parquet") if lag == 15 else cohort_tools.fetch_deterministic_cohort(con, site_key, drug, min_lag_days=lag, tie_mode="worst_case")
                work = model_tools.prepare_frame(df[df["defA_group"].notna()].reset_index(drop=True))
                y, pids = work["is_RI"].to_numpy(dtype=int), work["patient_id"].to_numpy()
                pr_m1, pr_mr, pr_m2 = p_m1.predict_proba(work[c_m1])[:, 1], p_mr.predict_proba(work[c_mr])[:, 1], p_m2.predict_proba(work[c_m2])[:, 1]
                pr_sb, pr_sf = p_sb.predict_proba(work[c_sb])[:, 1], p_sf.predict_proba(work[c_sf])[:, 1]

                rb = model_tools.cluster_bootstrap_paired_and_abs(y, pr_mr, pr_m2, pids, B=1000, seed=bseed, compute_cal_boot=False)
                ra = model_tools.cluster_bootstrap_paired_and_abs(y, pr_m1, pr_m2, pids, B=1000, seed=bseed, compute_cal_boot=False)
                rs = model_tools.cluster_bootstrap_paired_and_abs(y, pr_sb, pr_sf, pids, B=1000, seed=bseed, compute_cal_boot=False)

                if lag == 15:
                    rm = df_main[(df_main["site_key"] == site_key) & (df_main["antibiotic"] == drug)].iloc[0]
                    assert int(len(work)) == int(rm["N_orders"])
                    assert abs(rhu(rb["full_auroc"], 4) - float(rm["M2_Full_auroc"])) < 1e-9
                    assert abs(rhu(rb["dAUROC"], 4) - float(rm["PathB_dAUROC"])) < 1e-9

                s4a_rows.append((
                    site_lbl, drug, f">={lag}d", len(work), int(work["patient_id"].nunique()),
                    rhu(rb["base_auroc"], 4), rhu(rb["full_auroc"], 4),
                    rhu(rb["dAUROC"], 4), rhu(rb["dAUROC_lo"], 4), rhu(rb["dAUROC_hi"], 4), rhu(rb["dAUROC_p"], 4),
                    rhu(rb["dBrier"], 4), rhu(rb["dBrier_p"], 4),
                    rhu(ra["dAUROC"], 4), rhu(ra["dAUROC_lo"], 4), rhu(ra["dAUROC_hi"], 4), rhu(ra["dAUROC_p"], 4),
                    rhu(rs["dAUROC"], 4), rhu(rs["dAUROC_lo"], 4), rhu(rs["dAUROC_hi"], 4), rhu(rs["dAUROC_p"], 4),
                ))

            # Table S4C: Best-Case Tie Sensitivity (BOTH Path B & Uniform Strong!)
            df_bc = cohort_tools.fetch_deterministic_cohort(con, site_key, drug, min_lag_days=15, tie_mode="best_case")
            w_bc = model_tools.prepare_frame(df_bc[df_bc["defA_group"].notna()].reset_index(drop=True))
            y_bc, pid_bc = w_bc["is_RI"].to_numpy(dtype=int), w_bc["patient_id"].to_numpy()
            rb_bc = model_tools.cluster_bootstrap_paired_and_abs(y_bc, p_mr.predict_proba(w_bc[c_mr])[:, 1], p_m2.predict_proba(w_bc[c_m2])[:, 1], pid_bc, B=1000, seed=bseed, compute_cal_boot=False)
            rs_bc = model_tools.cluster_bootstrap_paired_and_abs(y_bc, p_sb.predict_proba(w_bc[c_sb])[:, 1], p_sf.predict_proba(w_bc[c_sf])[:, 1], pid_bc, B=1000, seed=bseed, compute_cal_boot=False)
            s4c_rows.append((
                "TieBreak_BestCase_S_over_R", site_lbl, drug, len(w_bc),
                rhu(rb_bc["full_auroc"], 4), rhu(rb_bc["dAUROC"], 4), rhu(rb_bc["dAUROC_lo"], 4), rhu(rb_bc["dAUROC_hi"], 4), rhu(rb_bc["dAUROC_p"], 4),
                rhu(rb_bc["dBrier"], 4), rhu(rb_bc["dBrier_p"], 4),
                rhu(rs_bc["full_auroc"], 4), rhu(rs_bc["dAUROC"], 4), rhu(rs_bc["dAUROC_lo"], 4), rhu(rs_bc["dAUROC_hi"], 4), rhu(rs_bc["dAUROC_p"], 4),
            ))

            # Table S4C: Stanford Curated-Only Sensitivity (BOTH Path B & Uniform Strong!)
            if site_key == "stanford" and drug != "piperacillin_tazobactam":
                df_cu = cohort_tools.fetch_deterministic_cohort(con, site_key, drug, min_lag_days=15, tie_mode="worst_case", stanford_pr_mode="curated_only")
                w_cu = model_tools.prepare_frame(df_cu[df_cu["defA_group"].notna()].reset_index(drop=True))
                y_cu, pid_cu = w_cu["is_RI"].to_numpy(dtype=int), w_cu["patient_id"].to_numpy()
                rb_cu = model_tools.cluster_bootstrap_paired_and_abs(y_cu, p_mr.predict_proba(w_cu[c_mr])[:, 1], p_m2.predict_proba(w_cu[c_m2])[:, 1], pid_cu, B=1000, seed=bseed, compute_cal_boot=False)
                rs_cu = model_tools.cluster_bootstrap_paired_and_abs(y_cu, p_sb.predict_proba(w_cu[c_sb])[:, 1], p_sf.predict_proba(w_cu[c_sf])[:, 1], pid_cu, B=1000, seed=bseed, compute_cal_boot=False)
                s4c_rows.append((
                    "Stanford_CuratedOnly_NoUnion", site_lbl, drug, len(w_cu),
                    rhu(rb_cu["full_auroc"], 4), rhu(rb_cu["dAUROC"], 4), rhu(rb_cu["dAUROC_lo"], 4), rhu(rb_cu["dAUROC_hi"], 4), rhu(rb_cu["dAUROC_p"], 4),
                    rhu(rb_cu["dBrier"], 4), rhu(rb_cu["dBrier_p"], 4),
                    rhu(rs_cu["full_auroc"], 4), rhu(rs_cu["dAUROC"], 4), rhu(rs_cu["dAUROC_lo"], 4), rhu(rs_cu["dAUROC_hi"], 4), rhu(rs_cu["dAUROC_p"], 4),
                ))
        con.close()

    write_summary_csv(
        TABLE_DIR / "table_s4a_lag_buffers.csv",
        ["health_system", "antibiotic", "lag_buffer", "N_orders", "n_patients",
         "MRec_auroc", "M2_auroc", "PathB_dAUROC", "PathB_lo", "PathB_hi", "PathB_p",
         "PathB_dBrier", "PathB_dBrier_p", "PathA_dAUROC", "PathA_lo", "PathA_hi", "PathA_p",
         "StrongA5_dAUROC", "StrongA5_lo", "StrongA5_hi", "StrongA5_p"],
        s4a_rows,
    )
    write_summary_csv(
        TABLE_DIR / "table_s4c_tie_and_curated.csv",
        ["sensitivity_type", "health_system", "antibiotic", "N_orders",
         "M2_auroc", "PathB_dAUROC", "PathB_lo", "PathB_hi", "PathB_p", "PathB_dBrier", "PathB_dBrier_p",
         "StrongFull_auroc", "Strong_dAUROC", "Strong_lo", "Strong_hi", "Strong_p"],
        s4c_rows,
    )


def run_s4b_and_s10_era(logger) -> None:
    logger.info("=== [2/6] Running Table S4B (Strict R) & Table S10 (Contemporary Era >=2015 / >=2019 Sensitivity) ===")
    s4b_rows, s10_rows = [], []
    for s_idx, (site_key, _, site_lbl) in enumerate(SITES[1:], start=1):
        for d_idx, drug in enumerate(CORE_DRUGS):
            dfp = pd.read_parquet(PRED_DIR / f"{site_key}_{drug}_preds.parquet")
            y_r = dfp["is_R"].to_numpy(dtype=int)
            pids = dfp["patient_id"].to_numpy()
            bseed = 2000 + s_idx * 100 + d_idx
            rb = model_tools.cluster_bootstrap_paired_and_abs(y_r, dfp["p_M_Recent_Plus_Process"].to_numpy(), dfp["p_M2_Full"].to_numpy(), pids, B=1000, seed=bseed, compute_cal_boot=False)
            ra = model_tools.cluster_bootstrap_paired_and_abs(y_r, dfp["p_M1_History_Plus_Process"].to_numpy(), dfp["p_M2_Full"].to_numpy(), pids, B=1000, seed=bseed, compute_cal_boot=False)
            rs = model_tools.cluster_bootstrap_paired_and_abs(y_r, dfp["p_M_Strong_Recent_FixedWin"].to_numpy(), dfp["p_M_Strong_Full"].to_numpy(), pids, B=1000, seed=bseed, compute_cal_boot=False)
            s4b_rows.append((
                site_lbl, drug, len(dfp), rhu(100.0 * float(y_r.mean()), 2), rhu(rb["full_auroc"], 4),
                rhu(rb["dAUROC"], 4), rhu(rb["dAUROC_lo"], 4), rhu(rb["dAUROC_hi"], 4), rhu(rb["dAUROC_p"], 4),
                rhu(ra["dAUROC"], 4), rhu(ra["dAUROC_lo"], 4), rhu(ra["dAUROC_hi"], 4), rhu(ra["dAUROC_p"], 4),
                rhu(rs["dAUROC"], 4), rhu(rs["dAUROC_lo"], 4), rhu(rs["dAUROC_hi"], 4), rhu(rs["dAUROC_p"], 4),
            ))

            # Table S10: Contemporary calendar-year restriction (>=2015 and >=2019)
            for yr_cut in (2015, 2019):
                sub_y = dfp[dfp["order_year"] >= yr_cut].reset_index(drop=True)
                if len(sub_y) < 50 or sub_y["is_RI"].nunique() < 2:
                    continue
                yy, pp = sub_y["is_RI"].to_numpy(dtype=int), sub_y["patient_id"].to_numpy()
                eb = model_tools.cluster_bootstrap_paired_and_abs(yy, sub_y["p_M_Recent_Plus_Process"].to_numpy(), sub_y["p_M2_Full"].to_numpy(), pp, B=500, seed=bseed + yr_cut, compute_cal_boot=False)
                es = model_tools.cluster_bootstrap_paired_and_abs(yy, sub_y["p_M_Strong_Recent_FixedWin"].to_numpy(), sub_y["p_M_Strong_Full"].to_numpy(), pp, B=500, seed=bseed + yr_cut, compute_cal_boot=False)
                s10_rows.append((
                    f">={yr_cut}", site_lbl, drug, len(sub_y), rhu(100.0 * len(sub_y) / len(dfp), 1),
                    rhu(eb["full_auroc"], 4), rhu(eb["dAUROC"], 4), rhu(eb["dAUROC_p"], 4),
                    rhu(eb["dBrier"], 4), rhu(eb["slope"], 4),
                    rhu(es["dAUROC"], 4), rhu(es["dAUROC_p"], 4),
                ))

    write_summary_csv(
        TABLE_DIR / "table_s4b_strict_R.csv",
        ["health_system", "antibiotic", "N_orders", "strict_R_pct", "M2_auroc",
         "PathB_dAUROC", "PathB_lo", "PathB_hi", "PathB_p",
         "PathA_dAUROC", "PathA_lo", "PathA_hi", "PathA_p",
         "StrongA5_dAUROC", "StrongA5_lo", "StrongA5_hi", "StrongA5_p"],
        s4b_rows,
    )
    write_summary_csv(
        TABLE_DIR / "table_s10_contemporary_era.csv",
        ["era_filter", "health_system", "antibiotic", "N_orders", "pct_of_full_cohort",
         "M2_auroc", "PathB_dAUROC", "PathB_p", "PathB_dBrier", "M2_slope", "Strong_dAUROC", "Strong_p"],
        s10_rows,
    )


def run_s5_mgb_all_cultures(logger) -> None:
    logger.info("=== [3/6] Running Table S5 (MGB All-Ordered-Cultures N=353,603 with Visibility Lookback & Floored Days) ===")
    con = cohort_tools.open_site_connection("mgb", "armd_mgb_v2", threads=8)
    s5_rows: List[Tuple] = []
    for d_idx, drug in enumerate(CORE_DRUGS):
        sql = f"""
        WITH idx_all AS (
            SELECT o.order_id, o.patient_id, TRY_CAST(o.order_time AS TIMESTAMP) AS order_time,
                   MAX(CASE WHEN c.was_positive = 1 AND c.antibiotic = '{drug}' AND c.susceptibility IN ('Resistant', 'Intermediate') THEN 1 ELSE 0 END) AS is_RI
            FROM site_cov o
            LEFT JOIN std_cohort c ON o.order_id = c.order_id AND c.antibiotic = '{drug}'
            GROUP BY o.order_id, o.patient_id, TRY_CAST(o.order_time AS TIMESTAMP)
        ),
        pr_raw AS (
            SELECT order_id, CAST(TRY_CAST(days_to_culture AS DOUBLE) AS INTEGER) AS days_d,
                   CASE WHEN TRY_CAST(recorded_time AS TIMESTAMP) < TRY_CAST(order_time AS TIMESTAMP) THEN 1 ELSE 0 END AS is_visible,
                   TRY_CAST(recorded_time AS TIMESTAMP) AS rt
            FROM std_prior_resistance
            WHERE antibiotic = '{drug}' AND days_to_culture IS NOT NULL AND TRY_CAST(days_to_culture AS DOUBLE) >= 0
        ),
        pr_flags AS (
            SELECT order_id, COUNT(*) AS n_any_pr_rows,
                   MIN(CASE WHEN is_visible = 1 AND days_d >= 15 THEN days_d END) AS days_since_last_R_any,
                   COUNT(DISTINCT CASE WHEN is_visible = 1 AND days_d BETWEEN 15 AND 730 THEN days_d END) AS n_prior_R_win,
                   MIN(CASE WHEN is_visible = 1 AND days_d BETWEEN 15 AND 730 THEN days_d END) AS days_since_last_R_win,
                   MAX(CASE WHEN is_visible = 1 AND days_d BETWEEN 15 AND 730 THEN days_d END) AS days_since_first_R_win
            FROM pr_raw GROUP BY order_id
        ),
        pr_anchors AS (
            SELECT f.*,
                   (SELECT MIN(p.rt) FROM pr_raw p WHERE p.order_id = f.order_id AND p.is_visible = 1 AND p.days_d = f.days_since_first_R_win) AS first_R_rt_win,
                   (SELECT COUNT(DISTINCT p.days_d) FROM pr_raw p WHERE p.order_id = f.order_id AND p.is_visible = 1 AND p.days_d BETWEEN 15 AND 730 AND p.days_d < f.days_since_first_R_win) AS n_later_pr_R_days,
                   (SELECT MAX(p.rt) FROM pr_raw p WHERE p.order_id = f.order_id AND p.is_visible = 1 AND p.days_d BETWEEN 15 AND 730 AND p.days_d < f.days_since_first_R_win) AS last_later_pr_R_rt,
                   (SELECT MIN(p.days_d) FROM pr_raw p WHERE p.order_id = f.order_id AND p.is_visible = 1 AND p.days_d BETWEEN 15 AND 730 AND p.days_d < f.days_since_first_R_win) AS min_days_later_pr_R
            FROM pr_flags f
        ),
        ord_ast AS (
            SELECT o.order_id, o.patient_id, TRY_CAST(o.order_time AS TIMESTAMP) AS ot,
                   MAX(CASE WHEN c.was_positive = 1 AND c.antibiotic = '{drug}' AND c.susceptibility IN ('Resistant','Intermediate','Susceptible') THEN 1 ELSE 0 END) AS has_target_ast,
                   MAX(CASE WHEN c.was_positive = 1 AND c.antibiotic = '{drug}' AND c.susceptibility = 'Resistant' THEN 2
                            WHEN c.was_positive = 1 AND c.antibiotic = '{drug}' AND c.susceptibility = 'Intermediate' THEN 1
                            WHEN c.was_positive = 1 AND c.antibiotic = '{drug}' AND c.susceptibility = 'Susceptible' THEN 0 ELSE NULL END) AS target_rank
            FROM site_cov o LEFT JOIN std_cohort c ON o.order_id = c.order_id AND c.antibiotic = '{drug}'
            GROUP BY o.order_id, o.patient_id, TRY_CAST(o.order_time AS TIMESTAMP)
        ),
        mid_sym AS (
            SELECT i.order_id,
                   COUNT(DISTINCT m.order_id) AS n_mid_any_cohort,
                   MIN(CAST(FLOOR(DATE_DIFF('second', m.ot, i.order_time) / 86400.0) AS INTEGER)) AS min_days_mid_any_cohort,
                   MIN(CASE WHEN m.has_target_ast = 1 THEN CAST(FLOOR(DATE_DIFF('second', m.ot, i.order_time) / 86400.0) AS INTEGER) END) AS min_days_mid_ast_cohort,
                   MAX(CASE WHEN m.has_target_ast = 1 THEN m.ot END) AS max_mid_ast_ot_cohort,
                   ARG_MAX(m.target_rank, STRUCT_PACK(ot := m.ot, tr := m.target_rank, oid := CAST(m.order_id AS VARCHAR))) FILTER (WHERE m.has_target_ast = 1) AS last_mid_rank_cohort,
                   COUNT(DISTINCT CASE WHEN m.has_target_ast = 1 AND m.target_rank IN (0, 1) THEN m.order_id END) AS n_mid_SI_cohort
            FROM idx_all i
            JOIN pr_anchors p ON i.order_id = p.order_id AND p.days_since_first_R_win IS NOT NULL
            LEFT JOIN ord_ast m ON i.patient_id = m.patient_id AND m.order_id <> i.order_id
             AND m.ot > p.first_R_rt_win AND m.ot < i.order_time
             AND CAST(FLOOR(DATE_DIFF('second', m.ot, i.order_time) / 86400.0) AS INTEGER) >= 15
            GROUP BY i.order_id
        )
        SELECT
            i.order_id, i.patient_id, i.is_RI,
            cov.culture_site, cov.setting_2grp, cov.age_bin,
            cov.abx_90d_3gc, cov.abx_90d_non_3gc, cov.abx_90d_fq, cov.abx_90d_non_fq, cov.abx_90d_tzp, cov.abx_90d_non_tzp,
            cov.proc_90d_any, cov.proc_90d_mechvent, cov.proc_90d_cvc, cov.proc_90d_dialysis, cov.proc_90d_surgery,
            cov.nh_visit_90d, cov.adi_state_rank_mean, cov.adi_missing, cov.lookback_bin,
            CASE
                WHEN p.days_since_last_R_any IS NOT NULL THEN
                    CASE WHEN p.days_since_last_R_any <= 90 THEN '15-90d'
                         WHEN p.days_since_last_R_any <= 180 THEN '91-180d'
                         WHEN p.days_since_last_R_any <= 365 THEN '181-365d'
                         WHEN p.days_since_last_R_any <= 730 THEN '366-730d' ELSE '>730d' END
                WHEN p.n_any_pr_rows IS NOT NULL THEN 'Excluded_1_14d_or_NotVisible'
                ELSE 'No_prior_any'
            END AS prior_time_bin,
            CAST(COALESCE(p.n_prior_R_win, 0) AS DOUBLE) AS n_prior_R,
            CAST(p.days_since_last_R_win AS DOUBLE) AS days_since_last_R,
            CAST(GREATEST(COALESCE(ms.n_mid_any_cohort, 0), COALESCE(ms.n_mid_SI_cohort, 0) + COALESCE(p.n_later_pr_R_days, 0)) AS DOUBLE) AS n_intervening_any_cultures,
            CASE WHEN GREATEST(COALESCE(ms.n_mid_any_cohort, 0), COALESCE(p.n_later_pr_R_days, 0)) > 0 THEN 1 ELSE 0 END AS has_any_intervening_culture,
            CASE WHEN ms.min_days_mid_any_cohort IS NOT NULL AND p.min_days_later_pr_R IS NOT NULL THEN CAST(LEAST(ms.min_days_mid_any_cohort, p.min_days_later_pr_R) AS DOUBLE)
                 WHEN ms.min_days_mid_any_cohort IS NOT NULL THEN CAST(ms.min_days_mid_any_cohort AS DOUBLE)
                 ELSE CAST(p.min_days_later_pr_R AS DOUBLE) END AS days_since_last_any_culture,
            CAST(COALESCE(ms.n_mid_SI_cohort, 0) + COALESCE(p.n_later_pr_R_days, 0) AS DOUBLE) AS n_intervening_same_drug_AST,
            CASE WHEN (COALESCE(ms.n_mid_SI_cohort, 0) + COALESCE(p.n_later_pr_R_days, 0)) > 0 THEN 1 ELSE 0 END AS has_intervening_same_drug_AST,
            CASE WHEN ms.min_days_mid_ast_cohort IS NOT NULL AND p.min_days_later_pr_R IS NOT NULL THEN CAST(LEAST(ms.min_days_mid_ast_cohort, p.min_days_later_pr_R) AS DOUBLE)
                 WHEN ms.min_days_mid_ast_cohort IS NOT NULL THEN CAST(ms.min_days_mid_ast_cohort AS DOUBLE)
                 ELSE CAST(p.min_days_later_pr_R AS DOUBLE) END AS days_since_last_same_drug_AST,
            CASE WHEN p.days_since_first_R_win IS NULL THEN NULL
                 WHEN ms.max_mid_ast_ot_cohort IS NOT NULL AND (p.last_later_pr_R_rt IS NULL OR ms.max_mid_ast_ot_cohort > p.last_later_pr_R_rt)
                      THEN CASE ms.last_mid_rank_cohort WHEN 0 THEN 'Latest_S' WHEN 1 THEN 'Latest_I' ELSE 'Latest_R' END
                 ELSE 'Latest_R' END AS latest_same_drug_AST_label
        FROM idx_all i JOIN site_cov cov ON i.order_id = cov.order_id
        LEFT JOIN pr_anchors p ON i.order_id = p.order_id
        LEFT JOIN mid_sym ms ON i.order_id = ms.order_id
        ORDER BY CAST(i.order_id AS VARCHAR) ASC
        """
        df_all = con.execute(sql).fetchdf()
        assert len(df_all) == 353603
        epi_df = df_all[df_all["prior_time_bin"] != "Excluded_1_14d_or_NotVisible"].reset_index(drop=True)
        tv = fit_clustered_poisson_and_stdprob(epi_df, drug, "prior_time_bin", "No_prior_any", ["No_prior_any", "15-90d", "91-180d", "181-365d", "366-730d", ">730d"])

        sub = df_all[df_all["days_since_last_R"].notna()].reset_index(drop=True)
        w = sub.copy()
        w["nh_use"] = w["nh_visit_90d"].fillna(0).astype(float)
        w["log_days_last_R"] = np.log1p(np.clip(w["days_since_last_R"].astype(float), 0.0, None))
        w["log_n_prior_R"] = np.log1p(np.clip(w["n_prior_R"].astype(float), 0.0, None))
        w["has_any_intervening_culture"] = w["has_any_intervening_culture"].fillna(0).astype(float)
        w["log_n_any"] = np.log1p(np.clip(w["n_intervening_any_cultures"].fillna(0).astype(float), 0.0, None))
        w["log_days_any_cond"] = w["has_any_intervening_culture"] * np.log1p(np.clip(w["days_since_last_any_culture"].fillna(0).astype(float), 0.0, None))
        w["has_intervening_same_drug_AST"] = w["has_intervening_same_drug_AST"].fillna(0).astype(float)
        w["log_n_ast"] = np.log1p(np.clip(w["n_intervening_same_drug_AST"].fillna(0).astype(float), 0.0, None))
        w["log_days_ast_cond"] = w["has_intervening_same_drug_AST"] * np.log1p(np.clip(w["days_since_last_same_drug_AST"].fillna(0).astype(float), 0.0, None))
        for c in ["age_bin", "setting_2grp", "culture_site", "lookback_bin", "latest_same_drug_AST_label"]:
            w[c] = w[c].astype(str)

        y_s, pids_s = w["is_RI"].to_numpy(dtype=int), w["patient_id"].to_numpy()
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        folds = list(cv.split(w, y_s, groups=pids_s))
        oofs = {}
        for mode in ("M1_History_Plus_Process", "M_Recent_Plus_Process", "M2_Full"):
            pr_o = np.zeros(len(w), dtype=float)
            for tr_i, va_i in folds:
                p, cols = model_tools.build_pipeline(drug, mode, include_gender=False, seed=42)
                p.fit(w.iloc[tr_i][cols], y_s[tr_i])
                pr_o[va_i] = p.predict_proba(w.iloc[va_i][cols])[:, 1]
            oofs[mode] = pr_o
        rb = model_tools.cluster_bootstrap_paired_and_abs(y_s, oofs["M_Recent_Plus_Process"], oofs["M2_Full"], pids_s, B=1000, seed=3000 + d_idx, compute_cal_boot=False)
        ra = model_tools.cluster_bootstrap_paired_and_abs(y_s, oofs["M1_History_Plus_Process"], oofs["M2_Full"], pids_s, B=1000, seed=3000 + d_idx, compute_cal_boot=False)
        s5_rows.append((
            drug, len(df_all), rhu(tv["No_prior_any"]["crude_pct"], 2),
            rhu(tv["15-90d"]["crude_pct"], 2), rhu(tv["15-90d"]["aRR"], 2),
            rhu(tv[">730d"]["crude_pct"], 2), rhu(tv[">730d"]["aRR"], 2),
            len(w), int(w["patient_id"].nunique()), rhu(100.0 * float(y_s.mean()), 2),
            rhu(rb["full_auroc"], 4),
            rhu(rb["dAUROC"], 4), rhu(rb["dAUROC_lo"], 4), rhu(rb["dAUROC_hi"], 4), rhu(rb["dAUROC_p"], 4),
            rhu(ra["dAUROC"], 4), rhu(ra["dAUROC_lo"], 4), rhu(ra["dAUROC_hi"], 4), rhu(ra["dAUROC_p"], 4),
        ))
    con.close()
    write_summary_csv(
        TABLE_DIR / "table_s5_mgb_all_cultures.csv",
        ["antibiotic", "N_all_orders", "baseline_yield_pct", "d15_90_yield_pct", "d15_90_aRR",
         "gt730_yield_pct", "gt730_aRR", "N_15_730d", "n_pat_15_730d", "yield_15_730d_pct",
         "M2_auroc", "PathB_dAUROC", "PathB_lo", "PathB_hi", "PathB_p",
         "PathA_dAUROC", "PathA_lo", "PathA_hi", "PathA_p"],
        s5_rows,
    )


def run_epi_fig1_and_g1g5_sensitivity(logger) -> None:
    logger.info("=== [4/6] Running Table 2, Figure 1A (1,095d + 95% CI Bands + Long-Tail N), and Table S2B (G1-G5 Recency/Overlap) ===")
    epi_rows, rcs_rows, s2b_rows = [], [], []
    g_lvls = ["G1_SingleR_NoLaterCulture", "G2_PriorR_LaterCulture_NoTargetAST", "G3_RepeatR_MostRecentR", "G4_MostRecentI", "G5_MostRecentS"]

    for site_key, _, site_lbl in SITES:
        for drug in CORE_DRUGS:
            df = pd.read_parquet(COHORT_DIR / f"{site_key}_{drug}_det15.parquet")
            df_tv = df[df["prior_time_bin"] != "Excluded_1_14d_or_NotVisible"].reset_index(drop=True)
            tv_lvls = ["No_prior_any", "15-90d", "91-180d", "181-365d", "366-730d", ">730d"]
            tv_res = fit_clustered_poisson_and_stdprob(df_tv, drug, "prior_time_bin", "No_prior_any", tv_lvls)
            for lvl in tv_lvls:
                r = tv_res[lvl]
                epi_rows.append((
                    site_lbl, drug, "TimeVarying", lvl, r["N"],
                    rhu(r["crude_pct"], 2) if pd.notna(r["crude_pct"]) else np.nan,
                    rhu(r["std_pct"], 2), rhu(r["aRR"], 3) if pd.notna(r["aRR"]) else np.nan,
                    rhu(r["aRR_lo"], 3) if pd.notna(r["aRR_lo"]) else np.nan,
                    rhu(r["aRR_hi"], 3) if pd.notna(r["aRR_hi"]) else np.nan,
                    r["p"], np.nan, np.nan, np.nan,
                ))

            # Primary G1-G5 (adjusted strictly for X_PreIndex_NoGender, intentionally without log_days_last_R)
            df_g = df[df["defA_group"].notna()].reset_index(drop=True)
            g1_res = fit_clustered_poisson_and_stdprob(df_g, drug, "defA_group", "G1_SingleR_NoLaterCulture", g_lvls, add_rcs_last_r=False)
            g3_res = fit_clustered_poisson_and_stdprob(df_g, drug, "defA_group", "G3_RepeatR_MostRecentR", g_lvls, add_rcs_last_r=False)
            for lvl in g_lvls:
                r1, r3 = g1_res[lvl], g3_res[lvl]
                epi_rows.append((
                    site_lbl, drug, "G1_G5", lvl, r1["N"],
                    rhu(r1["crude_pct"], 2) if pd.notna(r1["crude_pct"]) else np.nan,
                    rhu(r1["std_pct"], 2), rhu(r1["aRR"], 3) if pd.notna(r1["aRR"]) else np.nan,
                    rhu(r1["aRR_lo"], 3) if pd.notna(r1["aRR_lo"]) else np.nan,
                    rhu(r1["aRR_hi"], 3) if pd.notna(r1["aRR_hi"]) else np.nan,
                    r1["p"],
                    rhu(r3["aRR"], 3) if pd.notna(r3["aRR"]) else np.nan,
                    rhu(r3["aRR_lo"], 3) if pd.notna(r3["aRR_lo"]) else np.nan,
                    rhu(r3["aRR_hi"], 3) if pd.notna(r3["aRR_hi"]) else np.nan,
                ))

            # Blood G5 exact crude rate (ROUND_HALF_UP!)
            bg5 = df_g[(df_g["defA_group"] == "G5_MostRecentS") & (df_g["culture_site"].str.upper() == "BLOOD")]
            n_bg, ev_bg = len(bg5), int(bg5["is_RI"].sum())
            cr_bg = rhu(100.0 * ev_bg / n_bg, 2) if n_bg > 0 else np.nan
            epi_rows.append((site_lbl, drug, "Blood_G5", "G5_BLOOD", n_bg, cr_bg, float(ev_bg), np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))

            # NEW Table S2B: G1-G5 Recency-Adjusted (4-knot RCS log_days_last_R) + Common Time-Support Overlap across G1/G3/G5!
            g1_rcs = fit_clustered_poisson_and_stdprob(df_g, drug, "defA_group", "G1_SingleR_NoLaterCulture", g_lvls, add_rcs_last_r=True)
            g3_rcs = fit_clustered_poisson_and_stdprob(df_g, drug, "defA_group", "G3_RepeatR_MostRecentR", g_lvls, add_rcs_last_r=True)
            q_lo = max(float(df_g.loc[df_g["defA_group"] == gg, "days_since_last_R"].quantile(0.05)) for gg in ("G1_SingleR_NoLaterCulture", "G3_RepeatR_MostRecentR", "G5_MostRecentS"))
            q_hi = min(float(df_g.loc[df_g["defA_group"] == gg, "days_since_last_R"].quantile(0.95)) for gg in ("G1_SingleR_NoLaterCulture", "G3_RepeatR_MostRecentR", "G5_MostRecentS"))
            df_ov = df_g[df_g["days_since_last_R"].between(q_lo, q_hi)].reset_index(drop=True)
            g1_ov = fit_clustered_poisson_and_stdprob(df_ov, drug, "defA_group", "G1_SingleR_NoLaterCulture", g_lvls, add_rcs_last_r=True)
            g3_ov = fit_clustered_poisson_and_stdprob(df_ov, drug, "defA_group", "G3_RepeatR_MostRecentR", g_lvls, add_rcs_last_r=True)
            s2b_rows.append((
                site_lbl, drug, len(df_g),
                rhu(g1_rcs["G5_MostRecentS"]["aRR"], 2), rhu(g1_rcs["G5_MostRecentS"]["aRR_lo"], 2), rhu(g1_rcs["G5_MostRecentS"]["aRR_hi"], 2),
                rhu(g3_rcs["G5_MostRecentS"]["aRR"], 2), rhu(g3_rcs["G5_MostRecentS"]["aRR_lo"], 2), rhu(g3_rcs["G5_MostRecentS"]["aRR_hi"], 2),
                f"{int(rhu(q_lo,0))}-{int(rhu(q_hi,0))}d", len(df_ov), rhu(100.0 * len(df_ov) / len(df_g), 1),
                rhu(g1_ov["G5_MostRecentS"]["aRR"], 2), rhu(g1_ov["G5_MostRecentS"]["aRR_lo"], 2), rhu(g1_ov["G5_MostRecentS"]["aRR_hi"], 2),
                rhu(g3_ov["G5_MostRecentS"]["aRR"], 2), rhu(g3_ov["G5_MostRecentS"]["aRR_lo"], 2), rhu(g3_ov["G5_MostRecentS"]["aRR_hi"], 2),
            ))

            # Figure 1A (MGB 5-knot RCS 15..1,095d with patient-clustered 95% CI via statsmodels GLM Binomial + long-interval N!)
            if site_key == "mgb":
                # Panel A only. Use the same prior-R orders for both setting-specific averages.
                df_tv_m = df_tv.loc[df_tv["max_lookback_days"] >= 1095].copy()
                sub_mask_tv = df_tv_m["days_since_last_R_any"].between(15, 1095)
                sub_p = df_tv_m.loc[sub_mask_tv].copy()
                logger.info("Figure 1A %s: long history=%d, no prior R=%d, curve and reference target=%d",
                            drug, len(df_tv_m), (df_tv_m["prior_time_bin"] == "No_prior_any").sum(), len(sub_p))
                same_abx, other_abx = model_tools.DRUG_ABX_MAP[drug]
                sub_p["log_d"] = np.log1p(sub_p["days_since_last_R_any"].astype(float))
                rcs_tf = HarrellRCS(df=4).fit(sub_p[["log_d"]])
                B_spl = rcs_tf.transform(sub_p[["log_d"]])
                spl_cols = [f"spl_{k}" for k in range(B_spl.shape[1])]
                for k, sc in enumerate(spl_cols):
                    sub_p[sc] = B_spl[:, k]
                sub_p["adi_imp"] = sub_p["adi_state_rank_mean"].fillna(sub_p["adi_state_rank_mean"].median())
                num_c = [same_abx, other_abx, "proc_90d_any", "proc_90d_mechvent", "proc_90d_cvc", "proc_90d_dialysis", "proc_90d_surgery", "nh_visit_90d", "adi_imp", "adi_missing"]
                X_c = pd.concat([
                    sub_p[spl_cols + num_c].fillna(0.0).astype(float),
                    pd.get_dummies(sub_p[["age_bin", "setting_2grp", "culture_site", "lookback_bin"]].astype(str), drop_first=True, dtype=float),
                ], axis=1)
                X_c_sm = sm.add_constant(X_c, has_constant="add")
                glm_bin = sm.GLM(sub_p["is_RI"].to_numpy(dtype=float), X_c_sm, family=sm.families.Binomial()).fit(
                    cov_type="cluster", cov_kwds={"groups": sub_p["patient_id"].astype(str).to_numpy()}, maxiter=100
                )
                beta = glm_bin.params.to_numpy(dtype=float)
                cov_b = glm_bin.cov_params().to_numpy(dtype=float)
                spl_pos = [X_c_sm.columns.get_loc(sc) for sc in spl_cols]

                # Care-setting-standardized no-prior-R reference risk on exact same sub_p distribution
                df_tv_m["adi_imp"] = df_tv_m["adi_state_rank_mean"].fillna(sub_p["adi_state_rank_mean"].median())
                X_tv_ref = pd.concat([
                    pd.get_dummies(df_tv_m[["prior_time_bin"]].astype(str), drop_first=False, dtype=float),
                    df_tv_m[num_c].fillna(0.0).astype(float),
                    pd.get_dummies(df_tv_m[["age_bin", "setting_2grp", "culture_site", "lookback_bin"]].astype(str), drop_first=True, dtype=float),
                ], axis=1)
                if "prior_time_bin_No_prior_any" in X_tv_ref.columns:
                    X_tv_ref = X_tv_ref.drop(columns=["prior_time_bin_No_prior_any"])
                ptb_cols = [c for c in X_tv_ref.columns if c.startswith("prior_time_bin_")]
                lr_ref = LogisticRegression(C=1e3, tol=1e-7, max_iter=2000, solver="lbfgs").fit(X_tv_ref.to_numpy(dtype=float), df_tv_m["is_RI"].to_numpy(dtype=int))
                X_sub_np = X_tv_ref.loc[sub_mask_tv].copy()
                assert X_sub_np.index.equals(sub_p.index) and sub_p["max_lookback_days"].min() >= 1095
                for pc in ptb_cols:
                    X_sub_np[pc] = 0.0
                p_np_all = lr_ref.predict_proba(X_sub_np.to_numpy(dtype=float))[:, 1]
                sub_set_tv = df_tv_m.loc[sub_mask_tv, "setting_2grp"].to_numpy()

                grid = np.concatenate([np.arange(15, 91, 5), np.arange(100, 366, 15), np.arange(390, 1081, 30), np.array([1095])])
                for s_val in ("Inpatient_or_Other", "Non_Inpatient_OP_ED_UC"):
                    base_std = 100.0 * float(p_np_all[sub_set_tv == s_val].mean())
                    m_set = (sub_p["setting_2grp"].to_numpy() == s_val)
                    n_long = int((m_set & (sub_p["days_since_last_R_any"].to_numpy() > 730)).sum())
                    sub_arr = X_c_sm.loc[m_set].to_numpy(dtype=float).copy()
                    for d_val in grid:
                        b_g = rcs_tf.transform(np.array([[np.log1p(float(d_val))]]))[0]
                        for k_i, col_p in enumerate(spl_pos):
                            sub_arr[:, col_p] = b_g[k_i]
                        eta = sub_arr @ beta
                        p_i = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
                        p_mean = float(p_i.mean())
                        # Delta-method SE of marginal standardized risk: grad = mean(p_i*(1-p_i)*X_i)
                        grad = ((p_i * (1.0 - p_i))[:, None] * sub_arr).mean(axis=0)
                        se_p = float(np.sqrt(max(0.0, float(grad @ cov_b @ grad))))
                        rcs_rows.append((
                            drug, s_val, int(d_val),
                            rhu(100.0 * p_mean, 2),
                            rhu(100.0 * max(0.0, p_mean - 1.96 * se_p), 2),
                            rhu(100.0 * min(1.0, p_mean + 1.96 * se_p), 2),
                            rhu(base_std, 2), n_long,
                        ))

    write_summary_csv(
        TABLE_DIR / "table_aux_epi_and_g1g5.csv",
        ["health_system", "antibiotic", "analysis_type", "stratum", "N_orders",
         "crude_pct", "adj_std_prob_pct", "aRR", "aRR_lo", "aRR_hi", "p_value",
         "aRR_G5_vs_G3", "aRR_G5_vs_G3_lo", "aRR_G5_vs_G3_hi"],
        epi_rows,
    )
    write_summary_csv(
        TABLE_DIR / "table_aux_mgb_rcs_curves.csv",
        ["antibiotic", "setting_2grp", "days", "adj_risk_pct", "adj_risk_lo", "adj_risk_hi", "baseline_no_prior_pct", "n_orders_gt730d"],
        rcs_rows,
    )
    write_summary_csv(
        TABLE_DIR / "table_s2b_g1g5_recency_overlap.csv",
        ["health_system", "antibiotic", "N_full",
         "G5_vs_G1_rcs_aRR", "G5_vs_G1_rcs_lo", "G5_vs_G1_rcs_hi",
         "G5_vs_G3_rcs_aRR", "G5_vs_G3_rcs_lo", "G5_vs_G3_rcs_hi",
         "common_support_days", "N_overlap", "pct_retained",
         "G5_vs_G1_ov_aRR", "G5_vs_G1_ov_lo", "G5_vs_G1_ov_hi",
         "G5_vs_G3_ov_aRR", "G5_vs_G3_ov_lo", "G5_vs_G3_ov_hi"],
        s2b_rows,
    )


def run_table4_step1_and_step2_and_dca(logger) -> None:
    logger.info("=== [5/6] Running Complete 2x2 Table 4 (Step 1 & Step 2 Side-by-Side) & [6/6] DCA Net Benefit (Table S9) ===")
    t4_rows, dca_rows = [], []

    def boot_rate(y: np.ndarray, pids: np.ndarray, B: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
        n = len(y)
        if n == 0:
            return np.nan, np.nan, np.nan
        pt = 100.0 * float(y.mean())
        order = np.argsort(pids, kind="mergesort")
        sp = pids[order]
        splits = np.flatnonzero(np.concatenate(([True], sp[1:] != sp[:-1], [True])))
        groups = [order[splits[i]:splits[i + 1]] for i in range(len(splits) - 1)]
        G = len(groups)
        rng = np.random.default_rng(seed)
        bs = np.empty(B, dtype=float)
        for b in range(B):
            idx = np.concatenate([groups[g] for g in rng.integers(0, G, size=G)])
            bs[b] = 100.0 * float(y[idx].mean())
        return rhu(pt, 2), rhu(float(np.percentile(bs, 2.5)), 2), rhu(float(np.percentile(bs, 97.5)), 2)

    def net_benefit(y: np.ndarray, p: np.ndarray, pt: float) -> float:
        pred_pos = (p >= pt)
        n = len(y)
        tp = float(np.sum(pred_pos & (y == 1)))
        fp = float(np.sum(pred_pos & (y == 0)))
        return (tp / n) - (fp / n) * (pt / (1.0 - pt))

    for s_idx, (site_key, _, site_lbl) in enumerate(SITES):
        for d_idx, drug in enumerate(CORE_DRUGS):
            dfp = pd.read_parquet(PRED_DIR / f"{site_key}_{drug}_preds.parquet")

            # 1) Table 4 & S8: OP/ED Urine complete 2x2 under Step 1 AND Step 2 (MGB OOF once)
            sub_u = dfp[(dfp["culture_site"].str.upper() == "URINE") & (dfp["setting_2grp"] == "Non_Inpatient_OP_ED_UC")].reset_index(drop=True)
            y_u, pid_u = sub_u["is_RI"].to_numpy(dtype=int), sub_u["patient_id"].to_numpy()
            n_sc = len(sub_u)
            stages_t4 = [("MGB_OOF_Unrecal", "p_M2_Full", "p_M_Recent_Plus_Process")] if site_key == "mgb" else [
                ("External_Step1_Intercept", "p_M2_Full_Step1", "p_M_Recent_Step1"),
                ("External_Step2_IntSlope", "p_M2_Full_Step2", "p_M_Recent_Step2"),
            ]
            for stg_lbl, c_m2, c_mr in stages_t4:
                pm2, pmr = sub_u[c_m2].to_numpy(), sub_u[c_mr].to_numpy()
                for th_lbl, th_v in [("<15%", 0.15), ("<20%", 0.20)]:
                    m2_l, mr_l = (pm2 < th_v), (pmr < th_v)
                    cells = [
                        ("Both_Low", m2_l & mr_l),
                        ("M2Only_Reclass_Low", m2_l & (~mr_l)),
                        ("CompOnly_Reclass_High", (~m2_l) & mr_l),
                        ("Both_High", (~m2_l) & (~mr_l)),
                        ("All_M2_Low", m2_l),
                        ("All_Comp_Low", mr_l),
                    ]
                    for c_i, (cn, mask) in enumerate(cells):
                        n_c = int(mask.sum())
                        ev_c = int(y_u[mask].sum()) if n_c > 0 else 0
                        pt, lo, hi = boot_rate(y_u[mask], pid_u[mask], B=1000, seed=4000 + s_idx * 100 + d_idx * 10 + c_i)
                        if n_c == 0:
                            flag = "N/A_zero"
                        elif (n_c < 10) and (ev_c == 0 or ev_c == n_c):
                            flag = "insufficient_degenerate"
                        elif n_c < 10:
                            flag = "sparse_n_lt_10"
                        else:
                            flag = "ok"
                        t4_rows.append((
                            site_lbl, drug, stg_lbl, th_lbl, cn, n_sc, n_c,
                            rhu(100.0 * n_c / n_sc, 2) if n_sc > 0 else np.nan,
                            ev_c, pt, lo, hi, flag,
                        ))

            # 2) Table S9: Decision Curve Analysis (5%-30% thresholds) on full evaluation cohorts
            y_all = dfp["is_RI"].to_numpy(dtype=int)
            prev = float(y_all.mean())
            dca_stages = [("MGB_OOF", "p_M_Recent_Plus_Process", "p_M2_Full", "p_M_Strong_Recent_FixedWin", "p_M_Strong_Full")] if site_key == "mgb" else [
                ("Step1_Intercept", "p_M_Recent_Step1", "p_M2_Full_Step1", "p_Strong_Base_Step1", "p_Strong_Full_Step1"),
                ("Step2_IntSlope", "p_M_Recent_Step2", "p_M2_Full_Step2", "p_Strong_Base_Step2", "p_Strong_Full_Step2"),
            ]
            for d_stg, c_mr, c_m2, c_sb, c_sf in dca_stages:
                for pt_pct in (5, 10, 15, 20, 25, 30):
                    pt = pt_pct / 100.0
                    nb_all = prev - (1.0 - prev) * (pt / (1.0 - pt))
                    nb_mr = net_benefit(y_all, dfp[c_mr].to_numpy(), pt)
                    nb_m2 = net_benefit(y_all, dfp[c_m2].to_numpy(), pt)
                    nb_sb = net_benefit(y_all, dfp[c_sb].to_numpy(), pt)
                    nb_sf = net_benefit(y_all, dfp[c_sf].to_numpy(), pt)
                    dca_rows.append((
                        site_lbl, drug, d_stg, pt_pct, len(y_all),
                        rhu(nb_all, 4), rhu(nb_mr, 4), rhu(nb_m2, 4), rhu(nb_m2 - nb_mr, 4),
                        rhu(nb_sb, 4), rhu(nb_sf, 4), rhu(nb_sf - nb_sb, 4),
                    ))

    write_summary_csv(
        TABLE_DIR / "table_aux_complete_2x2_step1_and_step2.csv",
        ["health_system", "antibiotic", "pred_source", "threshold", "paired_cell",
         "N_scope", "N_orders", "pct_of_scope", "n_RI", "obs_RI_pct", "obs_RI_ci_lo", "obs_RI_ci_hi", "sparsity_flag"],
        t4_rows,
    )
    write_summary_csv(
        TABLE_DIR / "table_s9_dca_net_benefit.csv",
        ["health_system", "antibiotic", "recal_stage", "threshold_pct", "N_orders",
         "NB_TreatAll", "NB_MRecent", "NB_M2Full", "dNB_PathB",
         "NB_StrongBase", "NB_StrongFull", "dNB_UniformStrong"],
        dca_rows,
    )


def main() -> None:
    t0 = time.time()
    logger = setup_logger("sensitivities", "sensitivities.log")
    run_s4a_and_s4c(logger)
    run_s4b_and_s10_era(logger)
    run_s5_mgb_all_cultures(logger)
    run_epi_fig1_and_g1g5_sensitivity(logger)
    run_table4_step1_and_step2_and_dca(logger)
    logger.info("Sensitivity analyses complete in %.1fs.", time.time() - t0)


if __name__ == "__main__":
    main()
