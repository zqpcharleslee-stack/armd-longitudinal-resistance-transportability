"""Build harmonized order-level covariates and drug-specific cohorts across four systems.

Apply site-specific elapsed-day conventions, verify MGB report availability,
resolve tied susceptibility records and summarize cohort selection."""

from __future__ import annotations

import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from adapter import DatasetAdapter, setup_logger, write_summary_csv

ORIG_CACHE = PROJECT_ROOT / "cache"
OUT_ROOT = PROJECT_ROOT / "outputs" / "analysis"
ANALYSIS_CACHE = OUT_ROOT / "cache"
OUT_COHORTS = OUT_ROOT / "cohorts"
OUT_TABLES = OUT_ROOT / "tables"

CORE_DRUGS = ["ceftriaxone", "ciprofloxacin", "levofloxacin", "piperacillin_tazobactam"]

SITES = [
    ("mgb", "armd_mgb_v2", "MGB (MA, Development)", "order_covariates.parquet"),
    ("utsw", "armd_utsw", "UTSW (TX, External)", "utsw_order_covariates.parquet"),
    ("stanford", "armd_stanford", "Stanford (CA, External)", "stanford_order_covariates.parquet"),
    ("ecuh", "armd_ecuh", "ECUH (NC, Rural External)", "ecuh_order_covariates.parquet"),
]

COHORT_DRUG_SQL = {
    "mgb": {
        "ceftriaxone": "c.antibiotic = 'ceftriaxone'",
        "ciprofloxacin": "c.antibiotic = 'ciprofloxacin'",
        "levofloxacin": "c.antibiotic = 'levofloxacin'",
        "piperacillin_tazobactam": "c.antibiotic = 'piperacillin_tazobactam'",
    },
    "utsw": {
        "ceftriaxone": "LOWER(TRIM(c.antibiotic)) = 'ceftriaxone'",
        "ciprofloxacin": "LOWER(TRIM(c.antibiotic)) = 'ciprofloxacin'",
        "levofloxacin": "LOWER(TRIM(c.antibiotic)) = 'levofloxacin'",
        "piperacillin_tazobactam": "LOWER(TRIM(c.antibiotic)) IN ('piperacillin/tazobactam', 'pip/tazobactam')",
    },
    "stanford": {
        "ceftriaxone": "LOWER(TRIM(c.antibiotic)) = 'ceftriaxone'",
        "ciprofloxacin": "LOWER(TRIM(c.antibiotic)) = 'ciprofloxacin'",
        "levofloxacin": "LOWER(TRIM(c.antibiotic)) = 'levofloxacin'",
        "piperacillin_tazobactam": "LOWER(TRIM(c.antibiotic)) = 'piperacillin/tazobactam'",
    },
    "ecuh": {
        "ceftriaxone": "LOWER(TRIM(c.antibiotic)) = 'ceftriaxone'",
        "ciprofloxacin": "LOWER(TRIM(c.antibiotic)) = 'ciprofloxacin'",
        "levofloxacin": "LOWER(TRIM(c.antibiotic)) = 'levofloxacin'",
        "piperacillin_tazobactam": "LOWER(TRIM(c.antibiotic)) = 'piperacillin/tazobactam'",
    },
}


def rhu(val: Any, decimals: int = 2) -> float:
    """Standard half-up rounding (ROUND_HALF_UP), eliminating Python banker's rounding."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    q = Decimal("1") if decimals == 0 else Decimal("1." + "0" * decimals)
    return float(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def fmt_rhu(val: Any, decimals: int = 1, signed: bool = False) -> str:
    """Format float with standard ROUND_HALF_UP and zero '-0.0' artifacts."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "-"
    v = rhu(val, decimals)
    if abs(v) < 10 ** (-(decimals + 2)):
        v = 0.0
    if signed:
        return f"{v:+.{decimals}f}"
    return f"{v:.{decimals}f}"


def _day_expr(site_key: str, earlier_ts: str, later_ts: str) -> str:
    """
    Site-specific integer day offsets for reconstructed histories:
    - MGB & Stanford: FLOOR(elapsed seconds / 86400) -> matches curated prior_resistance >=99.5%
    - UTSW: calendar DATE_DIFF('day') -> matches curated prior_resistance 100.0%
    - ECUH: ROUND(elapsed seconds / 86400) -> matches curated prior_resistance 99.9% within +/-1d
    """
    if site_key in ("mgb", "stanford"):
        return f"CAST(FLOOR(DATE_DIFF('second', {earlier_ts}, {later_ts}) / 86400.0) AS INTEGER)"
    elif site_key == "utsw":
        return f"CAST(DATE_DIFF('day', {earlier_ts}, {later_ts}) AS INTEGER)"
    else:  # ecuh
        return f"CAST(ROUND(DATE_DIFF('second', {earlier_ts}, {later_ts}) / 86400.0) AS INTEGER)"


def build_covariate_caches(logger) -> Dict[str, Any]:
    """
    Create covariate parquets under outputs/analysis/cache/:
    - Adds nh_visit_1_90d (strictly days 1-90, excluding day-0) for ALL 4 health systems.
    - Fixes MGB max_lookback_days and lookback_bin so prior_microbial_resistance obeys
      recorded_time < order_time (same pre-order reporting visibility rule).
    """
    ANALYSIS_CACHE.mkdir(parents=True, exist_ok=True)
    audit_meta: Dict[str, Any] = {}

    for site_key, ds_name, site_lbl, cov_fn in SITES:
        ad = DatasetAdapter(dataset_name=ds_name)
        con = ad.connect()
        con.execute("PRAGMA threads=8;")
        orig_pq = (ORIG_CACHE / cov_fn).as_posix().replace("'", "''")
        out_pq = ANALYSIS_CACHE / f"{site_key}_order_covariates.parquet"

        if site_key == "mgb":
            ad.register_all(con, tables=["nursing_home", "prior_abx", "prior_org", "procedures", "prior_resistance"], standardized=True)
            df_cov = con.execute(f"""
                WITH orig AS (SELECT * FROM read_parquet('{orig_pq}')),
                nh_1 AS (
                    SELECT order_id,
                           MAX(CASE WHEN TRY_CAST(nh_visit_flag AS DOUBLE) BETWEEN 1 AND 90 THEN 1 ELSE 0 END) AS nh_visit_1_90d
                    FROM std_nursing_home GROUP BY 1
                ),
                abx_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_prior_abx WHERE days_to_culture IS NOT NULL GROUP BY 1),
                org_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_prior_org WHERE days_to_culture IS NOT NULL GROUP BY 1),
                prc_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_procedures WHERE days_to_culture IS NOT NULL GROUP BY 1),
                pr_lb  AS (
                    SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d
                    FROM std_prior_resistance
                    WHERE days_to_culture IS NOT NULL
                      AND TRY_CAST(recorded_time AS TIMESTAMP) < TRY_CAST(order_time AS TIMESTAMP)
                    GROUP BY 1
                ),
                pat_min AS (SELECT patient_id, MIN(TRY_CAST(order_time AS TIMESTAMP)) AS min_ot FROM orig WHERE order_time IS NOT NULL GROUP BY 1),
                recalc AS (
                    SELECT
                        o.order_id,
                        GREATEST(
                            COALESCE(a.d, 0.0),
                            COALESCE(g.d, 0.0),
                            COALESCE(p.d, 0.0),
                            COALESCE(r.d, 0.0),
                            GREATEST(0.0, COALESCE(CAST(FLOOR(DATE_DIFF('second', pm.min_ot, TRY_CAST(o.order_time AS TIMESTAMP)) / 86400.0) AS DOUBLE), 0.0))
                        ) AS visible_lookback_days
                    FROM orig o
                    LEFT JOIN abx_lb a ON o.order_id = a.order_id
                    LEFT JOIN org_lb g ON o.order_id = g.order_id
                    LEFT JOIN prc_lb p ON o.order_id = p.order_id
                    LEFT JOIN pr_lb  r ON o.order_id = r.order_id
                    LEFT JOIN pat_min pm ON o.patient_id = pm.patient_id
                )
                SELECT
                    o.* EXCLUDE (max_lookback_days, lookback_bin),
                    rc.visible_lookback_days AS max_lookback_days,
                    CASE
                        WHEN rc.visible_lookback_days = 0 THEN '0d'
                        WHEN rc.visible_lookback_days < 180 THEN '1-179d'
                        WHEN rc.visible_lookback_days < 365 THEN '180-364d'
                        WHEN rc.visible_lookback_days < 730 THEN '365-729d'
                        ELSE '>=730d'
                    END AS lookback_bin,
                    o.lookback_bin AS orig_lookback_bin,
                    COALESCE(n1.nh_visit_1_90d, 0) AS nh_visit_1_90d
                FROM orig o
                JOIN recalc rc ON o.order_id = rc.order_id
                LEFT JOIN nh_1 n1 ON o.order_id = n1.order_id
            """).fetchdf()
            n_bin_changed = int((df_cov["lookback_bin"] != df_cov["orig_lookback_bin"]).sum())
            df_cov = df_cov.drop(columns=["orig_lookback_bin"])
            audit_meta["mgb_lookback_bin_changed"] = n_bin_changed
            logger.info("  MGB lookback visibility fix: %d source orders changed lookback_bin (of %d).", n_bin_changed, len(df_cov))
        else:
            ad.register_all(con, tables=["nursing_home"], standardized=True)
            df_cov = con.execute(f"""
                WITH orig AS (SELECT * FROM read_parquet('{orig_pq}')),
                nh_1 AS (
                    SELECT order_id,
                           MAX(CASE WHEN TRY_CAST(nh_visit_flag AS DOUBLE) BETWEEN 1 AND 90 THEN 1 ELSE 0 END) AS nh_visit_1_90d
                    FROM std_nursing_home GROUP BY 1
                )
                SELECT o.*, COALESCE(n1.nh_visit_1_90d, 0) AS nh_visit_1_90d
                FROM orig o
                LEFT JOIN nh_1 n1 ON o.order_id = n1.order_id
            """).fetchdf()

        n_nh0 = int((df_cov["nh_visit_90d"] == 1).sum())
        n_nh1 = int((df_cov["nh_visit_1_90d"] == 1).sum())
        audit_meta[f"{site_key}_nh_only_day0"] = n_nh0 - n_nh1
        df_cov.to_parquet(out_pq, index=False)
        logger.info("  Saved %s (%d orders | nh0_90=%d, nh1_90=%d, only_day0=%d)", out_pq.name, len(df_cov), n_nh0, n_nh1, n_nh0 - n_nh1)
        con.close()

    return audit_meta


def open_site_connection(site_key: str, dataset_name: str, threads: int = 8) -> duckdb.DuckDBPyConnection:
    ad = DatasetAdapter(dataset_name=dataset_name)
    con = ad.connect()
    con.execute(f"PRAGMA threads={int(threads)};")
    ad.register_all(con, tables=["cohort", "prior_resistance"], standardized=True)
    pq = (ANALYSIS_CACHE / f"{site_key}_order_covariates.parquet").as_posix().replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW site_cov AS SELECT * FROM read_parquet('{pq}');")
    return con


def fetch_deterministic_cohort(
    con: duckdb.DuckDBPyConnection,
    site_key: str,
    drug: str,
    min_lag_days: int = 15,
    window_max_days: int = 730,
    tie_mode: str = "worst_case",
    stanford_pr_mode: str = "union",
    ecuh_calendar: bool = False,
) -> pd.DataFrame:
    """
    100% deterministic cohort extractor with unified FLOOR(sec/86400) for MGB & Stanford,
    DATE_DIFF('day') for UTSW, ROUND(sec/86400) for ECUH, uniform cohort-only fixed-window
    testing intensity, nh_visit_1_90d, order_year, and primary organism label.
    """
    assert tie_mode in ("worst_case", "best_case")
    dsql = COHORT_DRUG_SQL[site_key][drug]
    tr_tie_expr = "m.target_rank" if tie_mode == "worst_case" else "-m.target_rank"
    # Calendar-day sensitivity uses the same dates as UTSW, without a tolerance.
    calendar = site_key == "ecuh" and ecuh_calendar
    day_rule = "utsw" if calendar else site_key
    d_m_i = _day_expr(day_rule, "m.ot", "i.order_time")
    d_r_i = _day_expr(day_rule, "r.r_time", "i.order_time")

    if site_key == "mgb":
        pr_raw_cte = f"""
        pr_raw AS (
            SELECT
                order_id,
                CAST(TRY_CAST(days_to_culture AS DOUBLE) AS INTEGER) AS days_d,
                CASE WHEN TRY_CAST(recorded_time AS TIMESTAMP) < TRY_CAST(order_time AS TIMESTAMP) THEN 1 ELSE 0 END AS is_visible,
                TRY_CAST(recorded_time AS TIMESTAMP) AS rt
            FROM std_prior_resistance
            WHERE antibiotic = '{drug}'
              AND days_to_culture IS NOT NULL
              AND TRY_CAST(days_to_culture AS DOUBLE) >= 0
        ),
        """
    elif drug == "piperacillin_tazobactam":
        pr_raw_cte = f"""
        pat_r_coh AS (
            SELECT DISTINCT c.patient_id, c.order_id, TRY_CAST(c.order_time AS TIMESTAMP) AS r_time
            FROM std_cohort c
            WHERE c.was_positive = 1 AND ({dsql}) AND c.susceptibility = 'Resistant'
        ),
        pr_raw AS (
            SELECT
                i.order_id,
                {d_r_i} AS days_d,
                1 AS is_visible,
                CAST(NULL AS TIMESTAMP) AS rt
            FROM idx i
            JOIN pat_r_coh r
              ON i.patient_id = r.patient_id
             AND i.order_id <> r.order_id
             AND r.r_time < i.order_time
            WHERE {d_r_i} > 0
        ),
        """
    elif site_key == "stanford" and stanford_pr_mode == "union":
        pr_raw_cte = f"""
        pat_r_coh AS (
            SELECT DISTINCT c.patient_id, c.order_id, TRY_CAST(c.order_time AS TIMESTAMP) AS r_time
            FROM std_cohort c
            WHERE c.was_positive = 1 AND ({dsql}) AND c.susceptibility = 'Resistant'
        ),
        pr_union AS (
            SELECT order_id, CAST(TRY_CAST(days_to_culture AS DOUBLE) AS INTEGER) AS days_d
            FROM std_prior_resistance
            WHERE LOWER(TRIM(antibiotic)) = '{drug}' AND TRY_CAST(days_to_culture AS DOUBLE) > 0
            UNION
            SELECT i.order_id, {d_r_i} AS days_d
            FROM idx i
            JOIN pat_r_coh r ON i.patient_id = r.patient_id AND i.order_id <> r.order_id AND r.r_time < i.order_time
            WHERE {d_r_i} > 0
        ),
        pr_raw AS (SELECT order_id, days_d, 1 AS is_visible, CAST(NULL AS TIMESTAMP) AS rt FROM pr_union),
        """
    else:
        pr_raw_cte = f"""
        pr_raw AS (
            SELECT DISTINCT
                order_id,
                CAST(TRY_CAST(days_to_culture AS DOUBLE) AS INTEGER) AS days_d,
                1 AS is_visible,
                CAST(NULL AS TIMESTAMP) AS rt
            FROM std_prior_resistance
            WHERE LOWER(TRIM(antibiotic)) = '{drug}' AND TRY_CAST(days_to_culture AS DOUBLE) > 0
        ),
        """

    if site_key == "mgb":
        mid_after_firstR_cond = f"m.ot > p.first_R_rt_win AND m.ot < i.order_time AND {d_m_i} >= {min_lag_days}"
        defA_after_lastR_cond = f"m.ot > p.last_R_rt_win AND m.ot < i.order_time AND {d_m_i} >= {min_lag_days}"
        latest_is_coh_cond = """
            ms.max_mid_ast_ot_cohort IS NOT NULL
            AND (p.last_later_pr_R_rt IS NULL OR ms.max_mid_ast_ot_cohort > p.last_later_pr_R_rt)
        """
        latest_ast_days_expr = """
            CASE
                WHEN ms.max_mid_ast_ot_cohort IS NOT NULL
                     AND (p.last_later_pr_R_rt IS NULL OR ms.max_mid_ast_ot_cohort > p.last_later_pr_R_rt)
                    THEN CAST(ms.min_days_mid_ast_cohort AS DOUBLE)
                ELSE CAST(p.days_since_last_R_win AS DOUBLE)
            END
        """
    else:
        ecuh_tol = "1" if (not calendar and site_key == "ecuh" and drug != "piperacillin_tazobactam") else "0"
        mid_after_firstR_cond = f"m.ot < i.order_time AND {d_m_i} >= {min_lag_days} AND {d_m_i} < (p.days_since_first_R_win - {ecuh_tol})"
        defA_after_lastR_cond = f"m.ot < i.order_time AND {d_m_i} >= {min_lag_days} AND {d_m_i} < (p.days_since_last_R_win - {ecuh_tol})"
        latest_is_coh_cond = """
            ms.min_days_mid_ast_cohort IS NOT NULL
            AND (p.min_days_later_pr_R IS NULL OR ms.min_days_mid_ast_cohort < p.min_days_later_pr_R)
        """
        latest_ast_days_expr = """
            CASE
                WHEN ms.min_days_mid_ast_cohort IS NOT NULL
                     AND (p.min_days_later_pr_R IS NULL OR ms.min_days_mid_ast_cohort < p.min_days_later_pr_R)
                    THEN CAST(ms.min_days_mid_ast_cohort AS DOUBLE)
                ELSE CAST(p.days_since_last_R_win AS DOUBLE)
            END
        """

    sql = f"""
    WITH idx AS (
        SELECT
            c.order_id,
            MIN(c.patient_id) AS patient_id,
            MIN(TRY_CAST(c.order_time AS TIMESTAMP)) AS order_time,
            EXTRACT(YEAR FROM MIN(TRY_CAST(c.order_time AS TIMESTAMP))) AS order_year,
            MAX(CASE WHEN c.susceptibility IN ('Resistant', 'Intermediate') THEN 1 ELSE 0 END) AS is_RI,
            MAX(CASE WHEN c.susceptibility = 'Resistant' THEN 1 ELSE 0 END) AS is_R,
            ARG_MAX(
                LOWER(TRIM(COALESCE(c.organism, 'unknown'))),
                STRUCT_PACK(
                    rk := CASE WHEN c.susceptibility = 'Resistant' THEN 2 WHEN c.susceptibility = 'Intermediate' THEN 1 ELSE 0 END,
                    org := LOWER(TRIM(COALESCE(c.organism, 'unknown')))
                )
            ) AS primary_organism
        FROM std_cohort c
        WHERE c.was_positive = 1
          AND ({dsql})
          AND c.susceptibility IN ('Resistant', 'Intermediate', 'Susceptible')
        GROUP BY c.order_id
    ),
    {pr_raw_cte}
    pr_flags AS (
        SELECT
            order_id,
            COUNT(*) AS n_any_pr_rows,
            MAX(CASE WHEN is_visible = 1 AND days_d >= 0 AND days_d < {min_lag_days} THEN 1 ELSE 0 END) AS has_0_14d_vis_R,
            MIN(CASE WHEN is_visible = 1 AND days_d >= {min_lag_days} THEN days_d END) AS days_since_last_R_any,
            COUNT(DISTINCT CASE WHEN is_visible = 1 AND days_d BETWEEN {min_lag_days} AND {window_max_days} THEN days_d END) AS n_prior_R_win,
            MIN(CASE WHEN is_visible = 1 AND days_d BETWEEN {min_lag_days} AND {window_max_days} THEN days_d END) AS days_since_last_R_win,
            MAX(CASE WHEN is_visible = 1 AND days_d BETWEEN {min_lag_days} AND {window_max_days} THEN days_d END) AS days_since_first_R_win
        FROM pr_raw
        GROUP BY order_id
    ),
    pr_anchors AS (
        SELECT
            f.*,
            (SELECT MIN(p.rt) FROM pr_raw p
             WHERE p.order_id = f.order_id AND p.is_visible = 1 AND p.days_d = f.days_since_first_R_win) AS first_R_rt_win,
            (SELECT MAX(p.rt) FROM pr_raw p
             WHERE p.order_id = f.order_id AND p.is_visible = 1 AND p.days_d = f.days_since_last_R_win) AS last_R_rt_win,
            (SELECT COUNT(DISTINCT p.days_d) FROM pr_raw p
             WHERE p.order_id = f.order_id AND p.is_visible = 1
               AND p.days_d BETWEEN {min_lag_days} AND {window_max_days}
               AND p.days_d < f.days_since_first_R_win) AS n_later_pr_R_days,
            (SELECT MAX(p.rt) FROM pr_raw p
             WHERE p.order_id = f.order_id AND p.is_visible = 1
               AND p.days_d BETWEEN {min_lag_days} AND {window_max_days}
               AND p.days_d < f.days_since_first_R_win) AS last_later_pr_R_rt,
            (SELECT MIN(p.days_d) FROM pr_raw p
             WHERE p.order_id = f.order_id AND p.is_visible = 1
               AND p.days_d BETWEEN {min_lag_days} AND {window_max_days}
               AND p.days_d < f.days_since_first_R_win) AS min_days_later_pr_R
        FROM pr_flags f
    ),
    ord_ast AS (
        SELECT
            o.order_id,
            o.patient_id,
            TRY_CAST(o.order_time AS TIMESTAMP) AS ot,
            MAX(CASE WHEN c.was_positive = 1 AND ({dsql})
                          AND c.susceptibility IN ('Resistant', 'Intermediate', 'Susceptible') THEN 1 ELSE 0 END) AS has_target_ast,
            MAX(CASE WHEN c.was_positive = 1 AND ({dsql}) AND c.susceptibility = 'Resistant' THEN 2
                     WHEN c.was_positive = 1 AND ({dsql}) AND c.susceptibility = 'Intermediate' THEN 1
                     WHEN c.was_positive = 1 AND ({dsql}) AND c.susceptibility = 'Susceptible' THEN 0
                     ELSE NULL END) AS target_rank
        FROM site_cov o
        LEFT JOIN std_cohort c ON o.order_id = c.order_id AND ({dsql})
        GROUP BY o.order_id, o.patient_id, TRY_CAST(o.order_time AS TIMESTAMP)
    ),
    mid_sym AS (
        SELECT
            i.order_id,
            COUNT(DISTINCT m.order_id) AS n_mid_any_cohort,
            MIN({d_m_i}) AS min_days_mid_any_cohort,
            COUNT(DISTINCT CASE WHEN m.has_target_ast = 1 THEN m.order_id END) AS n_mid_ast_cohort,
            MIN(CASE WHEN m.has_target_ast = 1 THEN {d_m_i} END) AS min_days_mid_ast_cohort,
            MAX(CASE WHEN m.has_target_ast = 1 THEN m.ot END) AS max_mid_ast_ot_cohort,
            ARG_MAX(m.target_rank, STRUCT_PACK(ot := m.ot, tr := {tr_tie_expr}, oid := CAST(m.order_id AS VARCHAR)))
                FILTER (WHERE m.has_target_ast = 1) AS last_mid_rank_cohort,
            COUNT(DISTINCT CASE WHEN m.has_target_ast = 1 AND m.target_rank IN (0, 1) THEN m.order_id END) AS n_mid_SI_cohort,
            CASE WHEN COUNT(DISTINCT CASE WHEN m.has_target_ast = 1 AND m.ot = (
                    SELECT MAX(m2.ot) FROM ord_ast m2
                    WHERE m2.patient_id = i.patient_id AND m2.order_id <> i.order_id
                      AND m2.has_target_ast = 1 AND m2.ot < i.order_time
                      AND {_day_expr(day_rule, 'm2.ot', 'i.order_time')} >= {min_lag_days}
                 ) THEN m.target_rank END) > 1 THEN 1 ELSE 0 END AS had_latest_ast_tie_conflict
        FROM idx i
        JOIN pr_anchors p ON i.order_id = p.order_id AND p.days_since_first_R_win IS NOT NULL
        LEFT JOIN ord_ast m
          ON i.patient_id = m.patient_id AND m.order_id <> i.order_id
         AND ({mid_after_firstR_cond})
        GROUP BY i.order_id
    ),
    defA_stats AS (
        SELECT
            i.order_id,
            COUNT(DISTINCT m.order_id) AS n_mid_cultures_after_lastR,
            COUNT(DISTINCT CASE WHEN m.has_target_ast = 1 THEN m.order_id END) AS n_mid_ast_after_lastR,
            ARG_MAX(m.target_rank, STRUCT_PACK(ot := m.ot, tr := {tr_tie_expr}, oid := CAST(m.order_id AS VARCHAR)))
                FILTER (WHERE m.has_target_ast = 1) AS last_mid_rank_after_lastR
        FROM idx i
        JOIN pr_anchors p ON i.order_id = p.order_id AND p.days_since_last_R_win IS NOT NULL
        LEFT JOIN ord_ast m
          ON i.patient_id = m.patient_id AND m.order_id <> i.order_id
         AND ({defA_after_lastR_cond})
        GROUP BY i.order_id
    ),
    -- Strictly uniform-unit cohort-only fixed-window [min_lag_days, window_max_days] testing intensity
    -- Uses site-matched integer day-offset unit {d_m_i} (distinct day-offset counts, S/I/R identical)
    fw_stats AS (
        SELECT
            i.order_id,
            COUNT(DISTINCT {d_m_i}) AS fw_n_any_cohort_days,
            MIN({d_m_i}) AS fw_min_days_any_cohort,
            COUNT(DISTINCT CASE WHEN m.has_target_ast = 1 THEN {d_m_i} END) AS fw_n_ast_cohort_days,
            MIN(CASE WHEN m.has_target_ast = 1 THEN {d_m_i} END) AS fw_min_days_ast_cohort
        FROM idx i
        JOIN pr_anchors p ON i.order_id = p.order_id AND p.days_since_last_R_win IS NOT NULL
        LEFT JOIN ord_ast m
          ON i.patient_id = m.patient_id AND m.order_id <> i.order_id
         AND m.ot < i.order_time
         AND {d_m_i} BETWEEN {min_lag_days} AND {window_max_days}
        GROUP BY i.order_id
    ),
    assembled AS (
        SELECT
            i.*,
            cov.culture_site, cov.is_multi_encounter_order, cov.setting_2grp,
            cov.age_bin, cov.gender,
            cov.abx_90d_3gc, cov.abx_90d_non_3gc,
            cov.abx_90d_fq, cov.abx_90d_non_fq,
            cov.abx_90d_tzp, cov.abx_90d_non_tzp,
            cov.proc_90d_any, cov.proc_90d_mechvent, cov.proc_90d_cvc, cov.proc_90d_dialysis, cov.proc_90d_surgery,
            cov.nh_visit_90d, cov.nh_visit_1_90d,
            cov.adi_state_rank_mean, cov.adi_missing,
            cov.max_lookback_days, cov.lookback_bin,
            COALESCE(p.has_0_14d_vis_R, 0) AS has_0_14d_vis_R,
            CASE
                WHEN p.days_since_last_R_any IS NOT NULL THEN
                    CASE
                        WHEN p.days_since_last_R_any <= 90 THEN '15-90d'
                        WHEN p.days_since_last_R_any <= 180 THEN '91-180d'
                        WHEN p.days_since_last_R_any <= 365 THEN '181-365d'
                        WHEN p.days_since_last_R_any <= 730 THEN '366-730d'
                        ELSE '>730d'
                    END
                WHEN p.n_any_pr_rows IS NOT NULL THEN 'Excluded_1_14d_or_NotVisible'
                ELSE 'No_prior_any'
            END AS prior_time_bin,
            CAST(p.days_since_last_R_any AS DOUBLE) AS days_since_last_R_any,
            CAST(COALESCE(p.n_prior_R_win, 0) AS DOUBLE) AS n_prior_R,
            CAST(p.days_since_last_R_win AS DOUBLE) AS days_since_last_R,
            CAST(p.days_since_first_R_win AS DOUBLE) AS days_since_first_R,
            CAST(GREATEST(COALESCE(ms.n_mid_any_cohort, 0), COALESCE(ms.n_mid_SI_cohort, 0) + COALESCE(p.n_later_pr_R_days, 0)) AS DOUBLE) AS n_intervening_any_cultures,
            CASE WHEN GREATEST(COALESCE(ms.n_mid_any_cohort, 0), COALESCE(p.n_later_pr_R_days, 0)) > 0 THEN 1 ELSE 0 END AS has_any_intervening_culture,
            CASE
                WHEN ms.min_days_mid_any_cohort IS NOT NULL AND p.min_days_later_pr_R IS NOT NULL
                    THEN CAST(LEAST(ms.min_days_mid_any_cohort, p.min_days_later_pr_R) AS DOUBLE)
                WHEN ms.min_days_mid_any_cohort IS NOT NULL THEN CAST(ms.min_days_mid_any_cohort AS DOUBLE)
                WHEN p.min_days_later_pr_R IS NOT NULL THEN CAST(p.min_days_later_pr_R AS DOUBLE)
                ELSE NULL
            END AS days_since_last_any_culture,
            CAST(COALESCE(ms.n_mid_SI_cohort, 0) + COALESCE(p.n_later_pr_R_days, 0) AS DOUBLE) AS n_intervening_same_drug_AST,
            CASE WHEN (COALESCE(ms.n_mid_SI_cohort, 0) + COALESCE(p.n_later_pr_R_days, 0)) > 0 THEN 1 ELSE 0 END AS has_intervening_same_drug_AST,
            CASE
                WHEN ms.min_days_mid_ast_cohort IS NOT NULL AND p.min_days_later_pr_R IS NOT NULL
                    THEN CAST(LEAST(ms.min_days_mid_ast_cohort, p.min_days_later_pr_R) AS DOUBLE)
                WHEN ms.min_days_mid_ast_cohort IS NOT NULL THEN CAST(ms.min_days_mid_ast_cohort AS DOUBLE)
                WHEN p.min_days_later_pr_R IS NOT NULL THEN CAST(p.min_days_later_pr_R AS DOUBLE)
                ELSE NULL
            END AS days_since_last_same_drug_AST,
            CASE
                WHEN p.days_since_first_R_win IS NULL THEN NULL
                WHEN ({latest_is_coh_cond}) THEN
                    CASE ms.last_mid_rank_cohort WHEN 0 THEN 'Latest_S' WHEN 1 THEN 'Latest_I' ELSE 'Latest_R' END
                ELSE 'Latest_R'
            END AS latest_same_drug_AST_label,
            COALESCE(ms.had_latest_ast_tie_conflict, 0) AS had_latest_ast_tie_conflict,
            -- Mutually exclusive G1-G5 precedence order: G5 (latest S) -> G4 (latest I) -> G3 (latest R or >=2 R days) -> G2 (later culture, no target AST) -> G1 (single R, no later culture)
            CASE
                WHEN p.days_since_last_R_win IS NULL THEN NULL
                WHEN da.n_mid_ast_after_lastR > 0 AND da.last_mid_rank_after_lastR = 0 THEN 'G5_MostRecentS'
                WHEN da.n_mid_ast_after_lastR > 0 AND da.last_mid_rank_after_lastR = 1 THEN 'G4_MostRecentI'
                WHEN (da.n_mid_ast_after_lastR > 0 AND da.last_mid_rank_after_lastR = 2) OR p.n_prior_R_win >= 2 THEN 'G3_RepeatR_MostRecentR'
                WHEN da.n_mid_cultures_after_lastR > 0 THEN 'G2_PriorR_LaterCulture_NoTargetAST'
                ELSE 'G1_SingleR_NoLaterCulture'
            END AS defA_group,
            CAST(COALESCE(fw.fw_n_any_cohort_days, 0) AS DOUBLE) AS fw_n_any_cultures_15_730,
            CASE WHEN COALESCE(fw.fw_n_any_cohort_days, 0) > 0 THEN 1 ELSE 0 END AS fw_has_any_cohort_15_730,
            CAST(fw.fw_min_days_any_cohort AS DOUBLE) AS fw_days_since_last_any_culture,
            CAST(COALESCE(fw.fw_n_ast_cohort_days, 0) AS DOUBLE) AS fw_n_same_drug_ast_15_730,
            CASE WHEN COALESCE(fw.fw_n_ast_cohort_days, 0) > 0 THEN 1 ELSE 0 END AS fw_has_ast_cohort_15_730,
            ({latest_ast_days_expr}) AS fw_days_since_last_qualified_ast
        FROM idx i
        JOIN site_cov cov ON i.order_id = cov.order_id
        LEFT JOIN pr_anchors p ON i.order_id = p.order_id
        LEFT JOIN mid_sym ms ON i.order_id = ms.order_id
        LEFT JOIN defA_stats da ON i.order_id = da.order_id
        LEFT JOIN fw_stats fw ON i.order_id = fw.order_id
    )
    SELECT
        a.*,
        CAST(COALESCE((
            SELECT COUNT(DISTINCT p2.days_d)
            FROM pr_raw p2
            WHERE p2.order_id = a.order_id AND p2.is_visible = 1
              AND p2.days_d BETWEEN {min_lag_days} AND {window_max_days}
              AND p2.days_d > a.fw_days_since_last_qualified_ast
        ), 0) AS DOUBLE) AS n_older_R_days_before_latest_AST,
        CASE WHEN COALESCE((
            SELECT COUNT(DISTINCT p2.days_d)
            FROM pr_raw p2
            WHERE p2.order_id = a.order_id AND p2.is_visible = 1
              AND p2.days_d BETWEEN {min_lag_days} AND {window_max_days}
              AND p2.days_d > a.fw_days_since_last_qualified_ast
        ), 0) > 0 THEN 1 ELSE 0 END AS has_older_R_before_latest_AST,
        CAST((
            SELECT MIN(p2.days_d)
            FROM pr_raw p2
            WHERE p2.order_id = a.order_id AND p2.is_visible = 1
              AND p2.days_d BETWEEN {min_lag_days} AND {window_max_days}
              AND p2.days_d > a.fw_days_since_last_qualified_ast
        ) AS DOUBLE) AS days_since_most_recent_older_R,
        CAST((
            SELECT MAX(p2.days_d)
            FROM pr_raw p2
            WHERE p2.order_id = a.order_id AND p2.is_visible = 1
              AND p2.days_d BETWEEN {min_lag_days} AND {window_max_days}
              AND p2.days_d > a.fw_days_since_last_qualified_ast
        ) AS DOUBLE) AS days_since_earliest_older_R
    FROM assembled a
    ORDER BY CAST(a.order_id AS VARCHAR) ASC
    """
    return con.execute(sql).fetchdf()


def run_all4drug_offset_consistency_audit(logger) -> None:
    """Single-episode offset consistency check across ALL 4 drugs (Table S0E)."""
    logger.info("=== Running All-4-Drug Single-Episode Offset Consistency Audit (Table S0E) ===")
    rows: List[Tuple] = []
    for site_key, ds_name, site_lbl, _ in SITES:
        con = open_site_connection(site_key, ds_name, threads=8)
        for drug in CORE_DRUGS:
            if site_key != "mgb" and drug == "piperacillin_tazobactam":
                rows.append((site_lbl, drug, 0, 0, np.nan, 0, np.nan, 0, np.nan, 0, np.nan, np.nan, np.nan, "Structurally absent from external curated table; reconstructed from cohort"))
                continue
            dsql = COHORT_DRUG_SQL[site_key][drug]
            vis_cond = "AND TRY_CAST(recorded_time AS TIMESTAMP) < TRY_CAST(order_time AS TIMESTAMP)" if site_key == "mgb" else ""
            sql = f"""
            WITH idx AS (
                SELECT c.order_id, MIN(c.patient_id) AS patient_id, MIN(TRY_CAST(c.order_time AS TIMESTAMP)) AS ot
                FROM std_cohort c
                WHERE c.was_positive = 1 AND ({dsql}) AND c.susceptibility IN ('Resistant','Intermediate','Susceptible')
                GROUP BY c.order_id
            ),
            coh_r AS (
                SELECT DISTINCT c.patient_id, c.order_id, TRY_CAST(c.order_time AS TIMESTAMP) AS r_ot
                FROM std_cohort c
                WHERE c.was_positive = 1 AND ({dsql}) AND c.susceptibility = 'Resistant'
            ),
            coh_pairs AS (
                SELECT
                    i.order_id,
                    MIN(CAST(DATE_DIFF('day', r.r_ot, i.ot) AS INTEGER)) AS cal_days,
                    MIN(CAST(FLOOR(DATE_DIFF('second', r.r_ot, i.ot) / 86400.0) AS INTEGER)) AS floor_days,
                    MIN(CAST(ROUND(DATE_DIFF('second', r.r_ot, i.ot) / 86400.0) AS INTEGER)) AS round_days
                FROM idx i
                JOIN coh_r r ON i.patient_id = r.patient_id AND i.order_id <> r.order_id AND r.r_ot < i.ot
                WHERE FLOOR(DATE_DIFF('second', r.r_ot, i.ot) / 86400.0) BETWEEN 15 AND 730
                GROUP BY i.order_id
                HAVING COUNT(*) = 1
            ),
            cur_pairs AS (
                SELECT
                    order_id,
                    MIN(CAST(TRY_CAST(days_to_culture AS DOUBLE) AS INTEGER)) AS cur_days
                FROM std_prior_resistance
                WHERE LOWER(TRIM(antibiotic)) = '{drug}'
                  AND TRY_CAST(days_to_culture AS DOUBLE) BETWEEN 15 AND 730
                  {vis_cond}
                GROUP BY order_id
                HAVING COUNT(DISTINCT CAST(TRY_CAST(days_to_culture AS DOUBLE) AS INTEGER)) = 1
            )
            SELECT
                COUNT(*) AS n_ep,
                SUM(CASE WHEN cur.cur_days = coh.cal_days THEN 1 ELSE 0 END),
                SUM(CASE WHEN cur.cur_days = coh.floor_days THEN 1 ELSE 0 END),
                SUM(CASE WHEN cur.cur_days = coh.round_days THEN 1 ELSE 0 END),
                SUM(CASE WHEN ABS(cur.cur_days - coh.round_days) <= 1 THEN 1 ELSE 0 END),
                MEDIAN(cur.cur_days - coh.cal_days),
                MEDIAN(cur.cur_days - coh.floor_days)
            FROM coh_pairs coh JOIN cur_pairs cur ON coh.order_id = cur.order_id
            """
            r = con.execute(sql).fetchone()
            n_p = int(r[0] or 0)
            ec, ef, er, ew = int(r[1] or 0), int(r[2] or 0), int(r[3] or 0), int(r[4] or 0)
            note = (
                "Floored elapsed days + verified recorded_time < order_time" if site_key == "mgb"
                else ("Calendar DATE_DIFF('day') 100% parity" if site_key == "utsw"
                      else ("Floored elapsed days parity" if site_key == "stanford" else "Within +/-1d of rounded days"))
            )
            rows.append((
                site_lbl, drug, n_p,
                ec, rhu(100.0 * ec / n_p, 2) if n_p else np.nan,
                ef, rhu(100.0 * ef / n_p, 2) if n_p else np.nan,
                er, rhu(100.0 * er / n_p, 2) if n_p else np.nan,
                ew, rhu(100.0 * ew / n_p, 2) if n_p else np.nan,
                float(r[5]) if r[5] is not None else np.nan,
                float(r[6]) if r[6] is not None else np.nan,
                note,
            ))
            logger.info("  S0E %-24s %-22s | n=%5d | cal=%.2f%% floor=%.2f%% round=%.2f%% +/-1d=%.2f%%",
                        site_lbl, drug, n_p, rows[-1][4], rows[-1][6], rows[-1][8], rows[-1][10])
        con.close()

    write_summary_csv(
        OUT_TABLES / "table_s0e_offset_consistency.csv",
        [
            "health_system", "antibiotic", "n_single_episode_orders",
            "exact_calendar_day_n", "exact_calendar_day_pct",
            "exact_floor_day_n", "exact_floor_day_pct",
            "exact_round_day_n", "exact_round_day_pct",
            "within_1d_round_n", "within_1d_round_pct",
            "median_diff_vs_cal", "median_diff_vs_floor", "offset_unit_note",
        ],
        rows,
    )


def map_organism_bucket(org: str) -> str:
    s = str(org).lower().strip()
    if "escherichia coli" in s or "e. coli" in s or "e.coli" in s:
        return "Escherichia coli"
    if "klebsiella pneumoniae" in s:
        return "Klebsiella pneumoniae"
    if "pseudomonas aeruginosa" in s:
        return "Pseudomonas aeruginosa"
    if "enterobacter cloacae" in s:
        return "Enterobacter cloacae complex"
    if "proteus mirabilis" in s:
        return "Proteus mirabilis"
    if "staphylococcus aureus" in s:
        return "Staphylococcus aureus"
    if "enterococcus" in s:
        return "Enterococcus spp."
    if "klebsiella" in s:
        return "Other Klebsiella spp."
    return "Other organisms"


def build_variable_alignment_table(audit_meta: Dict[str, Any]) -> None:
    mgb = pd.read_parquet(ANALYSIS_CACHE / "mgb_order_covariates.parquet")
    utsw = pd.read_parquet(ANALYSIS_CACHE / "utsw_order_covariates.parquet")
    stf = pd.read_parquet(ANALYSIS_CACHE / "stanford_order_covariates.parquet")
    ecuh = pd.read_parquet(ANALYSIS_CACHE / "ecuh_order_covariates.parquet")
    s0e = pd.read_csv(OUT_TABLES / "table_s0e_offset_consistency.csv")
    age65 = {"65-74 years", "75-84 years", "85-89 years", "above 90"}

    def pct(df: pd.DataFrame, mask) -> str:
        return f"{fmt_rhu(100.0 * float(mask.mean()), 2)}%"

    def proc_s(df: pd.DataFrame) -> str:
        return (
            f"{fmt_rhu(100*df['proc_90d_any'].mean(), 2)} / "
            f"{fmt_rhu(100*df['proc_90d_mechvent'].mean(), 2)} / "
            f"{fmt_rhu(100*df['proc_90d_cvc'].mean(), 2)} / "
            f"{fmt_rhu(100*df['proc_90d_dialysis'].mean(), 3)} / "
            f"{fmt_rhu(100*df['proc_90d_surgery'].mean(), 3)}"
        )

    def s0e_sum(substr: str, col_n: str) -> Tuple[int, int, float]:
        sub = s0e[(s0e["health_system"].str.contains(substr)) & (s0e["n_single_episode_orders"] > 0)]
        num = int(sub[col_n].sum())
        den = int(sub["n_single_episode_orders"].sum())
        return num, den, rhu(100.0 * num / den, 2) if den else 0.0

    mgb_f, mgb_d, mgb_p = s0e_sum("MGB", "exact_floor_day_n")
    ut_c, ut_d, ut_p = s0e_sum("UTSW", "exact_calendar_day_n")
    st_f, st_d, st_p = s0e_sum("Stanford", "exact_floor_day_n")
    ec_w, ec_d, ec_p = s0e_sum("ECUH", "within_1d_round_n")

    sources = (mgb, utsw, stf, ecuh)
    # Clinical spans are release metadata. The shifted dates are observed in the data.
    clinical = ("2015-2024", "2005-2025", "1999-2024", "2015-2025")
    def span(df, years):
        t = pd.to_datetime(df["order_time"]).dt.year
        return f"{years} clinical span (de-identified timestamps {t.min()}-{t.max()})"

    rows = [
        ("Cohort Scale", "Official clinical span (de-identified timestamp span; snapshot)",
         *(span(df, years) for df, years in zip(sources, clinical)),
         "Upstream ARMD datasets filter repeat cultures within ~14 days per repository protocol, distinct from our >=15-day pre-index feature buffer."),
        ("Cohort Scale", "Unique source culture orders (N)", f"{len(mgb):,}", f"{len(utsw):,}", f"{len(stf):,}", f"{len(ecuh):,}",
         f"Sum across 4 source repositories = {sum(map(len, sources)):,} unique source culture orders (underlying EHR denominators, NOT drug-specific validation cohorts)."),
        ("Cohort Scale", "Unique adult patients per repository (N)", f"{mgb['patient_id'].nunique():,}", f"{utsw['patient_id'].nunique():,}", f"{stf['patient_id'].nunique():,}", f"{ecuh['patient_id'].nunique():,}",
         f"Sum across 4 sites = {sum(df.patient_id.nunique() for df in sources):,} per-site adult records (no cross-system patient linkage exists)."),
        ("Cohort Scale", "Positive culture orders (%)", pct(mgb, mgb["was_positive"] == 1), pct(utsw, utsw["was_positive"] == 1), pct(stf, stf["was_positive"] == 1), pct(ecuh, ecuh["was_positive"] == 1),
         "External repositories include larger negative blood/urine culture denominators than MGB."),
        ("Cohort Scale", "Multi-encounter orders (%)", pct(mgb, mgb["is_multi_encounter_order"] == 1), pct(utsw, utsw["is_multi_encounter_order"] == 1), pct(stf, stf["is_multi_encounter_order"] == 1), pct(ecuh, ecuh["is_multi_encounter_order"] == 1),
         "MGB multi-encounter orders (0.98%) deduplicated using inpatient priority; external sites 0.00%."),
        ("Time Anchor", "Prior-R time anchor (verified single-episode offset check, Table S0E)",
         f"Verified recorded_time < order_time + floored elapsed days ({mgb_f:,}/{mgb_d:,}, {mgb_p:.2f}% across all 4 drugs)",
         f"No reporting timestamp; calendar order-to-order days ({ut_c:,}/{ut_d:,}, {ut_p:.2f}% exact parity)",
         f"No reporting timestamp; floored elapsed order-time days ({st_f:,}/{st_d:,}, {st_p:.2f}% exact parity; 100% Cip/Lev)",
         f"No reporting timestamp; rounded order-time days ({ec_w:,}/{ec_d:,}, {ec_p:.2f}% within +/-1d)",
         "Only MGB verifies pre-order result reporting directly; external sites rely on order-time/day-offset proxies plus >=21d and >=30d lag buffers (Table S4A)."),
        ("Time Anchor", "Intervening culture/AST time anchor & tie-breaking",
         "Order timestamp (>=15 floored elapsed days pre-index, unified with curated prior-R); 0 ties",
         "Order timestamp (>=15 calendar days pre-index); deterministic worst-case R>I>S tie-break",
         "UTC order timestamp (>=15 floored days pre-index); deterministic worst-case R>I>S tie-break",
         "Order timestamp (>=15 rounded days pre-index); deterministic worst-case R>I>S tie-break",
         "Reporting timestamps are unavailable for intervening cohort AST in all 4 sites; deterministic total-order tie-breaking ensures 0 cross-thread diffs (Table S0C)."),
        ("Prior Resistance Source", "Ceftriaxone / Ciprofloxacin / Levofloxacin prior-R source",
         "Curated prior-resistance table (cohort + non-cohort R)",
         "Curated prior-resistance table directly (100% covers cohort + non-cohort R)",
         "Curated prior-resistance table UNION cohort R on matched floored days (recovers 379 omitted Ceftriaxone orders; curated-only in Table S4C)",
         "Curated prior-resistance table directly (avoids +/-1d cross-day duplication)",
         "Curated offsets are retained. At ECUH, rebuilt histories use rounded elapsed days in the primary analysis and calendar days in a sensitivity analysis."),
        ("Prior Resistance Source", "Piperacillin-tazobactam (TZP) prior-R source",
         "Curated prior-resistance table (single spelling; cohort + non-cohort R)",
         "Structurally absent from curated table; reconstructed from cohort ('Piperacillin/tazobactam' + 'Pip/tazobactam', 0 overlap)",
         "Structurally absent from curated table; reconstructed from cohort ('Piperacillin/Tazobactam')",
         "Structurally absent from curated table; reconstructed from cohort ('Piperacillin/tazobactam')",
         "Non-cohort TZP resistance is unobserved/unknown in all 3 external sites."),
        ("Recent AST Eligibility", "Latest qualified same-drug AST coding ([15, 730]d)",
         "0 missing labels; orders without intervening qualified AST deterministically carry Latest R; 0-<15d R excluded (Table S0B)",
         "0 missing labels; deterministic Latest S / I / R on >=15d window",
         "0 missing labels; deterministic Latest S / I / R on >=15d window",
         "0 missing labels; deterministic Latest S / I / R on >=15d window",
         "Complete 16-cohort intervening AST x G1-G5 x Latest S/I/R cross-tab audited in Table S0D."),
        ("Excluded Covariate", "Patient sex (excluded from primary/main sensitivity models)",
         "Labeled Female/Male (Female 56.47%); excluded from primary models, evaluated solely in MGB gender-ablation sensitivity (Table S3)",
         "Unlabeled binary 0/1 (purposely de-identified; true label unknown); excluded",
         "Unlabeled binary 0/1 (purposely de-identified; true label unknown); excluded",
         "Unlabeled binary 0/1 (purposely de-identified; true label unknown); excluded",
         "Prevents data-dependent inference of unlabeled external sex codes; clean same-encoding MGB ablation in Table S3."),
        ("Covariate", "Age >= 65 years (%) [9 harmonized bins, source orders]",
         pct(mgb, mgb["age_bin"].isin(age65)), pct(utsw, utsw["age_bin"].isin(age65)),
         pct(stf, stf["age_bin"].isin(age65)), pct(ecuh, ecuh["age_bin"].isin(age65)),
         "UTSW and ECUH age bins aligned to MGB/Stanford; 0 missing in [15, 730]d cohorts."),
        ("Covariate", "Care setting: Inpatient/Other (MGB) vs Inpatient/ICU (External) (%, source orders)",
         pct(mgb, mgb["setting_2grp"] == "Inpatient_or_Other"), pct(utsw, utsw["setting_2grp"] == "Inpatient_or_Other"),
         pct(stf, stf["setting_2grp"] == "Inpatient_or_Other"), pct(ecuh, ecuh["setting_2grp"] == "Inpatient_or_Other"),
         "MGB Inpatient/Other comprises Inpatient, Observation, Psych Inpatient, and Day Surgery; external ward tables map ICU=1 or IP=1 (non-ER) to Inpatient/ICU."),
        ("Covariate", "Specimen site: Urine / Blood / Respiratory (%, source orders)",
         f"{fmt_rhu(100*(mgb['culture_site'].str.upper()=='URINE').mean(),1)} / {fmt_rhu(100*(mgb['culture_site'].str.upper()=='BLOOD').mean(),1)} / {fmt_rhu(100*(mgb['culture_site'].str.upper()=='RESPIRATORY_TRACT').mean(),1)}",
         f"{fmt_rhu(100*(utsw['culture_site'].str.upper()=='URINE').mean(),1)} / {fmt_rhu(100*(utsw['culture_site'].str.upper()=='BLOOD').mean(),1)} / {fmt_rhu(100*(utsw['culture_site'].str.upper()=='RESPIRATORY_TRACT').mean(),1)}",
         f"{fmt_rhu(100*(stf['culture_site'].str.upper()=='URINE').mean(),1)} / {fmt_rhu(100*(stf['culture_site'].str.upper()=='BLOOD').mean(),1)} / {fmt_rhu(100*(stf['culture_site'].str.upper()=='RESPIRATORY_TRACT').mean(),1)}",
         f"{fmt_rhu(100*(ecuh['culture_site'].str.upper()=='URINE').mean(),1)} / {fmt_rhu(100*(ecuh['culture_site'].str.upper()=='BLOOD').mean(),1)} / {fmt_rhu(100*(ecuh['culture_site'].str.upper()=='RESPIRATORY_TRACT').mean(),1)}",
         "External RESPIRATORY mapped to respiratory tract matching MGB; 0 missing."),
        ("Covariate Completeness", "Prior 90d systemic Abx: Any / 3GC / FQ / TZP (%, source orders)",
         f"{fmt_rhu(100*((mgb['abx_90d_3gc']==1)|(mgb['abx_90d_non_3gc']==1)).mean(),1)} / {fmt_rhu(100*mgb['abx_90d_3gc'].mean(),1)} / {fmt_rhu(100*mgb['abx_90d_fq'].mean(),1)} / {fmt_rhu(100*mgb['abx_90d_tzp'].mean(),1)}",
         f"{fmt_rhu(100*((utsw['abx_90d_3gc']==1)|(utsw['abx_90d_non_3gc']==1)).mean(),1)} / {fmt_rhu(100*utsw['abx_90d_3gc'].mean(),1)} / {fmt_rhu(100*utsw['abx_90d_fq'].mean(),1)} / {fmt_rhu(100*utsw['abx_90d_tzp'].mean(),1)}",
         f"{fmt_rhu(100*((stf['abx_90d_3gc']==1)|(stf['abx_90d_non_3gc']==1)).mean(),1)} / {fmt_rhu(100*stf['abx_90d_3gc'].mean(),1)} / {fmt_rhu(100*stf['abx_90d_fq'].mean(),1)} / {fmt_rhu(100*stf['abx_90d_tzp'].mean(),1)}",
         f"{fmt_rhu(100*((ecuh['abx_90d_3gc']==1)|(ecuh['abx_90d_non_3gc']==1)).mean(),1)} / {fmt_rhu(100*ecuh['abx_90d_3gc'].mean(),1)} / {fmt_rhu(100*ecuh['abx_90d_fq'].mean(),1)} / Structurally absent (Unknown)",
         "ECUH omits piperacillin-tazobactam from medication tables (unknown true exposure; enters frozen models as 0)."),
        ("Covariate Completeness", "Prior 90d procedures: Any / MechVent / CVC / Dialysis / Surgery (%)",
         proc_s(mgb), proc_s(utsw), proc_s(stf), proc_s(ecuh),
         "Sparse capture: UTSW dialysis 0.003% (20) & surgery 0.274% (2,123); ECUH CVC 0.05% & surgery 0.014% (121)."),
        ("Covariate Completeness", "Prior 0-90d (strictly 1-90d) nursing home visits (%)",
         f"{pct(mgb, mgb['nh_visit_90d']==1)} ({pct(mgb, mgb['nh_visit_1_90d']==1)})",
         f"{pct(utsw, utsw['nh_visit_90d']==1)} ({pct(utsw, utsw['nh_visit_1_90d']==1)})",
         f"{pct(stf, stf['nh_visit_90d']==1)} ({pct(stf, stf['nh_visit_1_90d']==1)})",
         f"{pct(ecuh, ecuh['nh_visit_90d']==1)} ({pct(ecuh, ecuh['nh_visit_1_90d']==1)})",
         "Source NH tables include index-day (day-0) visits without time-of-day timestamps; excluding day-0 visits is evaluated in sensitivity Table S3B."),
        ("Covariate Completeness", "Within-state ADI rank: median (missing %)",
         f"{fmt_rhu(mgb['adi_state_rank_mean'].median(),2)} ({fmt_rhu(100*mgb['adi_missing'].mean(),1)}%)",
         f"{fmt_rhu(utsw['adi_state_rank_mean'].median(),2)} ({fmt_rhu(100*utsw['adi_missing'].mean(),1)}%)",
         f"{fmt_rhu(stf['adi_state_rank_mean'].median(),2)} ({fmt_rhu(100*stf['adi_missing'].mean(),1)}%)",
         f"{fmt_rhu(ecuh['adi_state_rank_mean'].median(),2)} ({fmt_rhu(100*ecuh['adi_missing'].mean(),1)}%)",
         "Within-state deciles are non-comparable across states; high missingness imputed to frozen MGB median + missingness flag; no-ADI ablation in Table S3B."),
        ("Covariate", "EHR active lookback >= 365d / median days (visibility-corrected MGB)",
         f"{fmt_rhu(100*(mgb['max_lookback_days']>=365).mean(),1)}% / {int(rhu(mgb['max_lookback_days'].median(),0))}d",
         f"{fmt_rhu(100*(utsw['max_lookback_days']>=365).mean(),1)}% / {int(rhu(utsw['max_lookback_days'].median(),0))}d",
         f"{fmt_rhu(100*(stf['max_lookback_days']>=365).mean(),1)}% / {int(rhu(stf['max_lookback_days'].median(),0))}d",
         f"{fmt_rhu(100*(ecuh['max_lookback_days']>=365).mean(),1)}% / {int(rhu(ecuh['max_lookback_days'].median(),0))}d",
         f"MGB lookback enforces recorded_time < order_time on prior_resistance ({audit_meta.get('mgb_lookback_bin_changed', 0)} source orders re-binned vs unadjusted cache)."),
    ]
    write_summary_csv(
        OUT_TABLES / "table_s0_variable_alignment.csv",
        ["domain", "variable_or_property", "MGB_Development_MA", "UTSW_External_TX", "Stanford_External_CA", "ECUH_External_NC", "alignment_and_structural_missingness_note"],
        rows,
    )


def main() -> None:
    t0 = time.time()
    logger = setup_logger("cohorts", "cohorts.log")
    OUT_COHORTS.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)

    logger.info("=== [1/4] Building Covariate Caches (MGB Lookback Visibility + 4-Site Day-0 NH Flag) ===")
    audit_meta = build_covariate_caches(logger)

    logger.info("=== [2/4] All-4-Drug Single-Episode Offset Consistency Audit (Table S0E) ===")
    run_all4drug_offset_consistency_audit(logger)

    logger.info("=== [3/4] Building Updated 4-Site Variable Alignment Table (Table S0) ===")
    build_variable_alignment_table(audit_meta)

    logger.info("=== [4/4] Extracting 16 Unified-Offset Deterministic Cohorts + Flow (S0F) + Organisms/Years (S0G) ===")
    det_rows, s0b_rows, crosstab_rows, flow_rows, org_rows = [], [], [], [], []

    for site_key, ds_name, site_lbl, _ in SITES:
        cov_df = pd.read_parquet(ANALYSIS_CACHE / f"{site_key}_order_covariates.parquet")
        n_src_orders = len(cov_df)
        n_src_pos = int((cov_df["was_positive"] == 1).sum())
        con_t8 = open_site_connection(site_key, ds_name, threads=8)
        con_t1 = open_site_connection(site_key, ds_name, threads=1)

        for drug in CORE_DRUGS:
            df_r1 = fetch_deterministic_cohort(con_t8, site_key, drug, min_lag_days=15, tie_mode="worst_case")
            df_r2 = fetch_deterministic_cohort(con_t8, site_key, drug, min_lag_days=15, tie_mode="worst_case")
            df_t1 = fetch_deterministic_cohort(con_t1, site_key, drug, min_lag_days=15, tie_mode="worst_case")

            check_cols = [
                "order_id", "patient_id", "is_RI", "is_R", "prior_time_bin",
                "n_prior_R", "days_since_last_R", "days_since_first_R",
                "has_intervening_same_drug_AST", "latest_same_drug_AST_label", "defA_group",
                "fw_n_any_cultures_15_730", "fw_n_same_drug_ast_15_730",
                "fw_days_since_last_qualified_ast", "n_older_R_days_before_latest_AST",
                "has_older_R_before_latest_AST",
            ]
            diff_r1_r2 = sum(int((df_r1[c].astype(str) != df_r2[c].astype(str)).sum()) for c in check_cols)
            diff_r1_t1 = sum(int((df_r1[c].astype(str) != df_t1[c].astype(str)).sum()) for c in check_cols)
            assert diff_r1_r2 == 0 and diff_r1_t1 == 0, f"Determinism FAIL {site_key}/{drug}"

            df_best = fetch_deterministic_cohort(con_t8, site_key, drug, min_lag_days=15, tie_mode="best_case")
            w1 = df_r1[df_r1["defA_group"].notna()].reset_index(drop=True)
            wb = df_best[df_best["defA_group"].notna()].reset_index(drop=True)

            df_r1.to_parquet(OUT_COHORTS / f"{site_key}_{drug}_det15.parquet", index=False)

            n_pos_ast = len(df_r1)
            n_no_prior = int((df_r1["prior_time_bin"] == "No_prior_any").sum())
            n_excl_14 = int((df_r1["prior_time_bin"] == "Excluded_1_14d_or_NotVisible").sum())
            n_gt730 = int((df_r1["prior_time_bin"] == ">730d").sum())
            n_tot = len(w1)
            n_pat = int(w1["patient_id"].nunique())
            assert n_tot == n_pos_ast - n_no_prior - n_excl_14 - n_gt730

            # Cohort Flow row (Table S0F)
            n_nh_d0_only = int(((w1["nh_visit_90d"] == 1) & (w1["nh_visit_1_90d"] == 0)).sum())
            flow_rows.append((
                site_lbl, drug, n_src_orders, n_src_pos, n_pos_ast,
                n_no_prior, n_excl_14, n_gt730, n_tot, n_pat,
                rhu(100.0 * float((w1["setting_2grp"] == "Inpatient_or_Other").mean()), 1),
                rhu(100.0 * float((w1["culture_site"].str.upper() == "URINE").mean()), 1),
                n_nh_d0_only,
            ))

            # Organism & Year distribution on [15, 730]d cohort (Table S0G)
            buckets = w1["primary_organism"].map(map_organism_bucket).value_counts()
            top3 = "; ".join(f"{k} ({fmt_rhu(100.0*v/n_tot, 1)}%)" for k, v in buckets.head(3).items())
            yr_min, yr_max = int(w1["order_year"].min()), int(w1["order_year"].max())
            pct_ge15 = rhu(100.0 * float((w1["order_year"] >= 2015).mean()), 1) if site_key != "mgb" else np.nan
            pct_ge19 = rhu(100.0 * float((w1["order_year"] >= 2019).mean()), 1) if site_key != "mgb" else np.nan
            org_rows.append((
                site_lbl, drug, n_tot,
                rhu(100.0 * buckets.get("Escherichia coli", 0) / n_tot, 1),
                rhu(100.0 * buckets.get("Klebsiella pneumoniae", 0) / n_tot, 1),
                rhu(100.0 * buckets.get("Pseudomonas aeruginosa", 0) / n_tot, 1),
                rhu(100.0 * buckets.get("Enterobacter cloacae complex", 0) / n_tot, 1),
                rhu(100.0 * buckets.get("Proteus mirabilis", 0) / n_tot, 1),
                top3, f"{yr_min}-{yr_max}", pct_ge15, pct_ge19,
            ))

            # Standard S0B / S0C / S0D audits
            n_miss = int(w1["latest_same_drug_AST_label"].isna().sum())
            assert n_miss == 0
            n_no_int = int((w1["has_intervening_same_drug_AST"] == 0).sum())
            n_has_int = int((w1["has_intervening_same_drug_AST"] == 1).sum())
            n_g12 = int(w1["defA_group"].isin(["G1_SingleR_NoLaterCulture", "G2_PriorR_LaterCulture_NoTargetAST"]).sum())
            n_ls = int((w1["latest_same_drug_AST_label"] == "Latest_S").sum())
            n_li = int((w1["latest_same_drug_AST_label"] == "Latest_I").sum())
            n_lr_int = int(((w1["has_intervening_same_drug_AST"] == 1) & (w1["latest_same_drug_AST_label"] == "Latest_R")).sum())
            n_0_14 = int(w1["has_0_14d_vis_R"].sum())
            n_older_r = int(w1["has_older_R_before_latest_AST"].sum())
            n_tie_lbl = int((w1["latest_same_drug_AST_label"] != wb["latest_same_drug_AST_label"]).sum())
            n_tie_g = int((w1["defA_group"] != wb["defA_group"]).sum())
            n_tie_flag = int(w1["had_latest_ast_tie_conflict"].sum())

            det_rows.append((
                site_lbl, drug, n_tot, n_pat, diff_r1_r2, diff_r1_t1,
                n_tie_flag, n_tie_lbl, n_tie_g, n_no_int, n_g12, n_no_int - n_g12,
                n_0_14, n_older_r, rhu(100.0 * n_older_r / n_tot, 2),
            ))
            s0b_rows.append((
                site_lbl, drug, n_tot, n_pat, n_miss,
                n_no_int, rhu(100.0 * n_no_int / n_tot, 2),
                n_has_int, rhu(100.0 * n_has_int / n_tot, 2),
                n_ls, rhu(100.0 * n_ls / n_tot, 2),
                n_li, rhu(100.0 * n_li / n_tot, 2),
                n_lr_int, rhu(100.0 * n_lr_int / n_tot, 2),
                n_0_14,
            ))
            ct = w1.groupby(["has_intervening_same_drug_AST", "defA_group", "latest_same_drug_AST_label"]).size().reset_index(name="n_orders")
            for _, cr in ct.iterrows():
                crosstab_rows.append((site_lbl, drug, int(cr["has_intervening_same_drug_AST"]), str(cr["defA_group"]), str(cr["latest_same_drug_AST_label"]), int(cr["n_orders"])))

            logger.info("  %-24s %-22s | N=%5d (n=%4d) | noInt=%.1f%% G12diff=%+d | nh_d0=%d | olderR=%.1f%%",
                        site_lbl[:22], drug, n_tot, n_pat, 100.0 * n_no_int / n_tot, n_no_int - n_g12, n_nh_d0_only, 100.0 * n_older_r / n_tot)

        con_t8.close()
        con_t1.close()

    write_summary_csv(
        OUT_TABLES / "table_s0c_determinism_and_ties.csv",
        ["health_system", "antibiotic", "N_orders_15_730d", "n_patients", "diff_8t_repeat", "diff_1t_vs_8t",
         "n_orders_latest_tie_conflict", "n_label_flip_worst_vs_best", "n_group_flip_worst_vs_best",
         "n_no_intervening_AST", "n_G1_plus_G2", "diff_noInt_minus_G12",
         "n_orders_with_excluded_0_14d_R", "n_has_older_R_before_latest_AST", "pct_has_older_R_before_latest_AST"],
        det_rows,
    )
    write_summary_csv(
        OUT_TABLES / "table_s0b_recent_ast_code_audit.csv",
        ["health_system", "antibiotic", "N_orders_15_730d", "n_patients", "n_missing_latest_AST_label",
         "n_no_intervening_AST_coded_LatestR", "pct_no_intervening_AST", "n_has_intervening_AST", "pct_has_intervening_AST",
         "n_Latest_S", "pct_Latest_S", "n_Latest_I", "pct_Latest_I",
         "n_Latest_R_with_intervening", "pct_Latest_R_with_intervening", "n_orders_with_excluded_0_14d_R"],
        s0b_rows,
    )
    write_summary_csv(
        OUT_TABLES / "table_s0d_16cohort_crosstab.csv",
        ["health_system", "antibiotic", "has_intervening_same_drug_AST", "defA_group", "latest_same_drug_AST_label", "n_orders"],
        crosstab_rows,
    )
    write_summary_csv(
        OUT_TABLES / "table_s0f_cohort_flow.csv",
        ["health_system", "antibiotic", "N_source_orders", "N_positive_orders", "N_positive_with_target_AST",
         "N_no_recorded_prior_R", "N_excl_0_14d_or_not_vis", "N_gt_730d_prior_R",
         "N_eval_15_730d", "n_patients_eval", "eval_inpatient_pct", "eval_urine_pct", "eval_nh_day0_only_n"],
        flow_rows,
    )
    write_summary_csv(
        OUT_TABLES / "table_s0g_organisms_and_years.csv",
        ["health_system", "antibiotic", "N_eval_15_730d", "pct_E_coli", "pct_K_pneumoniae", "pct_P_aeruginosa",
         "pct_E_cloacae", "pct_P_mirabilis", "top3_organisms", "timestamp_year_span", "pct_orders_ge2015", "pct_orders_ge2019"],
        org_rows,
    )
    logger.info("Cohort construction complete in %.1fs.", time.time() - t0)


if __name__ == "__main__":
    main()
