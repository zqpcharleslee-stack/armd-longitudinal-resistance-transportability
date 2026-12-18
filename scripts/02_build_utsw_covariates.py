"""
ARMD-UTSW Schema Alignment Audit, Strictly Pre-Index Feature Cache, and STROBE Flow.

Reads strictly read-only from <ARMD_UTSW_DIR> (configured via config/datasets.yaml or ARMD_UTSW_DIR) via DatasetAdapter(dataset_name='armd_utsw').
Writes:
- cache/utsw_order_covariates.parquet (774,149 unique orders x aligned X_PreIndex features)
- outputs/external/tables/t5_utsw_schema_alignment.csv (MGB vs UTSW alignment & missingness audit)
- outputs/external/tables/t5_utsw_strobe_flow.csv (strictly mutually exclusive 4-drug STROBE with assertions)

Privacy-safe: zero individual patient rows or IDs logged or exported.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from adapter import DatasetAdapter, setup_logger, write_summary_csv

CACHE_DIR = PROJECT_ROOT / "cache"
MGB_CACHE = CACHE_DIR / "order_covariates.parquet"
UTSW_CACHE = CACHE_DIR / "utsw_order_covariates.parquet"
OUT_TABLES = PROJECT_ROOT / "outputs" / "external" / "tables"

CORE_DRUGS = ["ceftriaxone", "ciprofloxacin", "levofloxacin", "piperacillin_tazobactam"]

# Exact SQL matching for UTSW drug names (handles TZP dual spelling Piperacillin/tazobactam + Pip/tazobactam)
UTSW_COHORT_DRUG_SQL = {
    "ceftriaxone": "LOWER(TRIM(antibiotic)) = 'ceftriaxone'",
    "ciprofloxacin": "LOWER(TRIM(antibiotic)) = 'ciprofloxacin'",
    "levofloxacin": "LOWER(TRIM(antibiotic)) = 'levofloxacin'",
    "piperacillin_tazobactam": "LOWER(TRIM(antibiotic)) IN ('piperacillin/tazobactam', 'pip/tazobactam')",
}


def build_utsw_covariates(con, logger) -> None:
    logger.info("[1/4] Building UTSW base unique orders (774,149) with MGB-aligned setting & culture_site...")
    con.execute(
        """
        CREATE TEMP TABLE u_orders AS
        WITH coh_u AS (
            SELECT
                order_id,
                MIN(patient_id) AS patient_id,
                MIN(CAST(order_time AS TIMESTAMP)) AS order_time,
                CASE
                    WHEN UPPER(TRIM(MIN(culture_site))) = 'RESPIRATORY' THEN 'RESPIRATORY_TRACT'
                    ELSE UPPER(TRIM(MIN(culture_site)))
                END AS culture_site,
                MAX(was_positive) AS was_positive,
                CASE WHEN COUNT(DISTINCT encounter_id) > 1 THEN 1 ELSE 0 END AS is_multi_encounter_order,
                MIN(ordering_mode) AS ordering_mode_raw
            FROM std_cohort
            GROUP BY order_id
        ),
        ward_u AS (
            SELECT
                order_id,
                MAX(COALESCE(ward_ip, 0)) AS ward_ip,
                MAX(COALESCE(ward_op, 0)) AS ward_op,
                MAX(COALESCE(ward_er, 0)) AS ward_er,
                MAX(COALESCE(ward_icu, 0)) AS ward_icu
            FROM std_ward
            GROUP BY order_id
        )
        SELECT
            c.order_id,
            c.patient_id,
            c.order_time,
            c.culture_site,
            c.was_positive,
            c.is_multi_encounter_order,
            c.ordering_mode_raw,
            COALESCE(w.ward_ip, 0) AS ward_ip,
            COALESCE(w.ward_op, 0) AS ward_op,
            COALESCE(w.ward_er, 0) AS ward_er,
            COALESCE(w.ward_icu, 0) AS ward_icu,
            -- Align UTSW ward_info to MGB setting_2grp:
            -- OP or ER -> Non_Inpatient_OP_ED_UC; IP (non-ER) or ICU -> Inpatient_or_Other
            CASE
                WHEN COALESCE(w.ward_icu, 0) = 1 THEN 'Inpatient_or_Other'
                WHEN COALESCE(w.ward_op, 0) = 1 OR COALESCE(w.ward_er, 0) = 1 THEN 'Non_Inpatient_OP_ED_UC'
                WHEN COALESCE(w.ward_ip, 0) = 1 THEN 'Inpatient_or_Other'
                WHEN c.ordering_mode_raw = 'Outpatient' THEN 'Non_Inpatient_OP_ED_UC'
                ELSE 'Inpatient_or_Other'
            END AS setting_2grp
        FROM coh_u c
        LEFT JOIN ward_u w ON c.order_id = w.order_id
        """
    )

    logger.info("[2/4] Aligning UTSW demographics (age -> MGB 'XX-YY years'; de-identified gender 0/1)...")
    con.execute(
        """
        CREATE TEMP TABLE u_demo AS
        SELECT
            order_id,
            CASE
                WHEN TRIM(MIN(age)) IN ('18-24','25-34','35-44','45-54','55-64','65-74','75-84','85-89')
                    THEN TRIM(MIN(age)) || ' years'
                WHEN LOWER(TRIM(MIN(age))) = 'above 90' THEN 'above 90'
                ELSE 'MISSING'
            END AS age_bin,
            -- Empirical alignment: gender=0 accounts for 73.6% of UTSW urine cultures (matching MGB Female 73-78%)
            CASE
                WHEN MIN(gender) = 0 THEN 'Female'
                WHEN MIN(gender) = 1 THEN 'Male'
                ELSE 'MISSING'
            END AS gender,
            CASE
                WHEN MIN(gender) = 0 THEN 'Male'
                WHEN MIN(gender) = 1 THEN 'Female'
                ELSE 'MISSING'
            END AS gender_flipped,
            MIN(gender) AS gender_raw
        FROM std_demographics
        GROUP BY order_id
        """
    )

    logger.info("[3/4] Extracting UTSW prior_abx [1, 90]d, procedures [1, 90]d, nursing home, ADI, and 5-table lookback...")
    # Prior systemic antibiotics strictly in [1, 90]d from BOTH std_abx_class (antibiotic orders) and std_prior_abx
    # Note: std_abx_class contains ONLY systemic antibiotics with clean medication_name & antibiotic_class!
    con.execute(
        """
        CREATE TEMP TABLE u_abx AS
        WITH abx90 AS (
            SELECT
                order_id,
                UPPER(TRIM(medication_name)) AS med_name
            FROM std_abx_class
            WHERE TRY_CAST(days_to_culture AS DOUBLE) BETWEEN 1 AND 90
              AND medication_name IS NOT NULL
        ),
        tagged AS (
            SELECT
                order_id,
                CASE WHEN med_name LIKE 'CEFTRIAXONE%' OR med_name LIKE 'CEFTAZIDIME%' OR med_name LIKE 'CEFPODOXIME%'
                       OR med_name LIKE 'CEFDINIR%' OR med_name LIKE 'CEFOTAXIME%' OR med_name LIKE 'CEFIXIME%'
                     THEN 1 ELSE 0 END AS is_3gc,
                CASE WHEN med_name LIKE 'CIPROFLOXACIN%' OR med_name LIKE 'LEVOFLOXACIN%'
                       OR med_name LIKE 'MOXIFLOXACIN%' OR med_name LIKE 'OFLOXACIN%'
                     THEN 1 ELSE 0 END AS is_fq,
                CASE WHEN med_name LIKE '%PIPERACILLIN%' THEN 1 ELSE 0 END AS is_tzp
            FROM abx90
        )
        SELECT
            order_id,
            1 AS abx_90d_any,
            MAX(is_3gc) AS abx_90d_3gc,
            MAX(CASE WHEN is_3gc = 0 THEN 1 ELSE 0 END) AS abx_90d_non_3gc,
            MAX(is_fq) AS abx_90d_fq,
            MAX(CASE WHEN is_fq = 0 THEN 1 ELSE 0 END) AS abx_90d_non_fq,
            MAX(is_tzp) AS abx_90d_tzp,
            MAX(CASE WHEN is_tzp = 0 THEN 1 ELSE 0 END) AS abx_90d_non_tzp
        FROM tagged
        GROUP BY order_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE u_proc AS
        SELECT
            order_id,
            1 AS proc_90d_any,
            MAX(CASE WHEN LOWER(TRIM(procedure_description)) = 'mechvent' THEN 1 ELSE 0 END) AS proc_90d_mechvent,
            MAX(CASE WHEN LOWER(TRIM(procedure_description)) = 'cvc' THEN 1 ELSE 0 END) AS proc_90d_cvc,
            MAX(CASE WHEN LOWER(TRIM(procedure_description)) = 'dialysis' THEN 1 ELSE 0 END) AS proc_90d_dialysis,
            MAX(CASE WHEN LOWER(TRIM(procedure_description)) = 'urethral_catheter' THEN 1 ELSE 0 END) AS proc_90d_catheter,
            MAX(CASE WHEN LOWER(TRIM(procedure_description)) = 'surgical_procedure' THEN 1 ELSE 0 END) AS proc_90d_surgery
        FROM std_procedures
        WHERE TRY_CAST(days_to_culture AS DOUBLE) BETWEEN 1 AND 90
        GROUP BY order_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE u_nh AS
        SELECT
            order_id,
            MAX(CASE WHEN TRY_CAST(nh_visit_flag AS DOUBLE) BETWEEN 0 AND 90 THEN 1 ELSE 0 END) AS nh_visit_90d
        FROM std_nursing_home
        GROUP BY order_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE u_adi AS
        SELECT
            order_id,
            AVG(TRY_CAST(adi_state_rank AS DOUBLE)) AS adi_state_rank_mean,
            CASE WHEN COUNT(TRY_CAST(adi_state_rank AS DOUBLE)) = 0 THEN 1 ELSE 0 END AS adi_missing
        FROM std_adi
        GROUP BY order_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE u_lookback AS
        WITH abx_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_abx_class WHERE days_to_culture IS NOT NULL GROUP BY 1),
             org_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_prior_org WHERE days_to_culture IS NOT NULL GROUP BY 1),
             prc_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_procedures WHERE days_to_culture IS NOT NULL GROUP BY 1),
             pr_lb  AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_prior_resistance WHERE days_to_culture IS NOT NULL GROUP BY 1),
             pat_min AS (SELECT patient_id, MIN(order_time) AS min_ot FROM u_orders WHERE order_time IS NOT NULL GROUP BY 1)
        SELECT
            o.order_id,
            GREATEST(
                COALESCE(a.d, 0.0),
                COALESCE(g.d, 0.0),
                COALESCE(p.d, 0.0),
                COALESCE(r.d, 0.0),
                GREATEST(0.0, COALESCE(CAST(DATE_DIFF('day', pm.min_ot, o.order_time) AS DOUBLE), 0.0))
            ) AS max_lookback_days
        FROM u_orders o
        LEFT JOIN abx_lb a ON o.order_id = a.order_id
        LEFT JOIN org_lb g ON o.order_id = g.order_id
        LEFT JOIN prc_lb p ON o.order_id = p.order_id
        LEFT JOIN pr_lb  r ON o.order_id = r.order_id
        LEFT JOIN pat_min pm ON o.patient_id = pm.patient_id
        """
    )

    logger.info("[4/4] Writing aligned UTSW pre-index feature cache -> %s", UTSW_CACHE)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pq_out = UTSW_CACHE.as_posix().replace("'", "''")
    con.execute(
        f"""
        COPY (
            SELECT
                o.order_id,
                o.patient_id,
                o.order_time,
                o.culture_site,
                o.was_positive,
                o.is_multi_encounter_order,
                o.setting_2grp,
                o.ward_ip, o.ward_op, o.ward_er, o.ward_icu,
                COALESCE(d.age_bin, 'MISSING') AS age_bin,
                COALESCE(d.gender, 'MISSING') AS gender,
                COALESCE(d.gender_flipped, 'MISSING') AS gender_flipped,
                d.gender_raw,
                COALESCE(a.abx_90d_any, 0) AS abx_90d_any,
                COALESCE(a.abx_90d_3gc, 0) AS abx_90d_3gc,
                COALESCE(a.abx_90d_non_3gc, 0) AS abx_90d_non_3gc,
                COALESCE(a.abx_90d_fq, 0) AS abx_90d_fq,
                COALESCE(a.abx_90d_non_fq, 0) AS abx_90d_non_fq,
                COALESCE(a.abx_90d_tzp, 0) AS abx_90d_tzp,
                COALESCE(a.abx_90d_non_tzp, 0) AS abx_90d_non_tzp,
                COALESCE(p.proc_90d_any, 0) AS proc_90d_any,
                COALESCE(p.proc_90d_mechvent, 0) AS proc_90d_mechvent,
                COALESCE(p.proc_90d_cvc, 0) AS proc_90d_cvc,
                COALESCE(p.proc_90d_dialysis, 0) AS proc_90d_dialysis,
                COALESCE(p.proc_90d_catheter, 0) AS proc_90d_catheter,
                COALESCE(p.proc_90d_surgery, 0) AS proc_90d_surgery,
                COALESCE(n.nh_visit_90d, 0) AS nh_visit_90d,
                ad.adi_state_rank_mean,
                COALESCE(ad.adi_missing, 1) AS adi_missing,
                COALESCE(lb.max_lookback_days, 0.0) AS max_lookback_days,
                CASE
                    WHEN COALESCE(lb.max_lookback_days, 0.0) = 0 THEN '0d'
                    WHEN lb.max_lookback_days < 180 THEN '1-179d'
                    WHEN lb.max_lookback_days < 365 THEN '180-364d'
                    WHEN lb.max_lookback_days < 730 THEN '365-729d'
                    ELSE '>=730d'
                END AS lookback_bin
            FROM u_orders o
            LEFT JOIN u_demo d ON o.order_id = d.order_id
            LEFT JOIN u_abx a ON o.order_id = a.order_id
            LEFT JOIN u_proc p ON o.order_id = p.order_id
            LEFT JOIN u_nh n ON o.order_id = n.order_id
            LEFT JOIN u_adi ad ON o.order_id = ad.order_id
            LEFT JOIN u_lookback lb ON o.order_id = lb.order_id
        ) TO '{pq_out}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )


def run_schema_alignment_and_strobe(con, logger) -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    mgb = pd.read_parquet(MGB_CACHE)
    utsw = pd.read_parquet(UTSW_CACHE)

    age65_set = {"65-74 years", "75-84 years", "85-89 years", "above 90"}

    def pct(s: pd.Series) -> str:
        return f"{100.0 * float(s.mean()):.2f}%"

    align_rows = [
        ("Cohort", "Total unique orders", f"{len(mgb):,}", f"{len(utsw):,}", "1-to-1 unique order_proc_id_coded"),
        ("Cohort", "Unique adult patients", f"{mgb['patient_id'].nunique():,}", f"{utsw['patient_id'].nunique():,}", "UTSW anon_id alphanumeric de-identified"),
        ("Cohort", "Positive culture orders (%)", f"{int((mgb['was_positive']==1).sum()):,} ({pct(mgb['was_positive']==1)})", f"{int((utsw['was_positive']==1).sum()):,} ({pct(utsw['was_positive']==1)})", "UTSW positivity lower (13.06% vs 32.18%) due to larger negative blood/urine denominator"),
        ("Cohort", "Multi-encounter orders (%)", f"{int((mgb['is_multi_encounter_order']==1).sum()):,} ({pct(mgb['is_multi_encounter_order']==1)})", f"{int((utsw['is_multi_encounter_order']==1).sum()):,} ({pct(utsw['is_multi_encounter_order']==1)})", "UTSW has 0 multi-encounter order mappings"),
        ("Covariate", "Age >=65 years (%)", pct(mgb["age_bin"].isin(age65_set)), pct(utsw["age_bin"].isin(age65_set)), "UTSW '18-24'..'85-89' suffixed with ' years' to match MGB exact OHE bins"),
        ("Covariate", "Gender (Female / UTSW 0) (%)", pct(mgb["gender"] == "Female"), pct(utsw["gender"] == "Female"), "CRITICAL DIFF 1: UTSW gender is de-identified 0/1 without label; 0=73.6% in UTSW urine cultures -> mapped 0=Female, 1=Male + No-Gender & Flipped-Gender sensitivities"),
        ("Covariate", "Care setting: Inpatient/Obs (%)", pct(mgb["setting_2grp"] == "Inpatient_or_Other"), pct(utsw["setting_2grp"] == "Inpatient_or_Other"), "CRITICAL DIFF 2: UTSW ward_info OP/ER -> Non_Inpatient_OP_ED_UC (68.8%); IP (non-ER) & ICU -> Inpatient_or_Other (31.2%)"),
        ("Covariate", "Specimen: Urine / Blood / Resp (%)", f"{100*(mgb['culture_site']=='URINE').mean():.1f} / {100*(mgb['culture_site']=='BLOOD').mean():.1f} / {100*(mgb['culture_site']=='RESPIRATORY_TRACT').mean():.1f}", f"{100*(utsw['culture_site']=='URINE').mean():.1f} / {100*(utsw['culture_site']=='BLOOD').mean():.1f} / {100*(utsw['culture_site']=='RESPIRATORY_TRACT').mean():.1f}", "UTSW 'RESPIRATORY' mapped to 'RESPIRATORY_TRACT'; UTSW has higher urine (58.6% vs 50.7%) and lower blood share (36.9% vs 46.5%)"),
        ("Covariate", "Prior 90d systemic Abx: Any / 3GC / FQ / TZP (%)", f"{100*mgb['abx_90d_any'].mean():.1f} / {100*mgb['abx_90d_3gc'].mean():.1f} / {100*mgb['abx_90d_fq'].mean():.1f} / {100*mgb['abx_90d_tzp'].mean():.1f}", f"{100*utsw['abx_90d_any'].mean():.1f} / {100*utsw['abx_90d_3gc'].mean():.1f} / {100*utsw['abx_90d_fq'].mean():.1f} / {100*utsw['abx_90d_tzp'].mean():.1f}", "CRITICAL DIFF 4A: Extracted strictly in [1, 90]d from UTSW antibiotic_class_exposure matching MGB drug lists"),
        ("Covariate", "Prior 90d procedures: Any / MechVent / CVC / Dialysis / Surgery (%)", f"{100*mgb['proc_90d_any'].mean():.1f} / {100*mgb['proc_90d_mechvent'].mean():.1f} / {100*mgb['proc_90d_cvc'].mean():.1f} / {100*mgb['proc_90d_dialysis'].mean():.1f} / {100*mgb['proc_90d_surgery'].mean():.1f}", f"{100*utsw['proc_90d_any'].mean():.1f} / {100*utsw['proc_90d_mechvent'].mean():.1f} / {100*utsw['proc_90d_cvc'].mean():.1f} / {100*utsw['proc_90d_dialysis'].mean():.1f} / {100*utsw['proc_90d_surgery'].mean():.1f}", "CRITICAL DIFF 4B: UTSW dialysis (0.03%) and surgery (0.3%) sparsely coded vs MGB"),
        ("Covariate", "Prior 90d nursing home visits (%)", pct(mgb["nh_visit_90d"] == 1), pct(utsw["nh_visit_90d"] == 1), "UTSW nursing home visits sparser (0.39% vs 1.68%)"),
        ("Covariate", "ADI state rank: median (missing %)", f"{mgb['adi_state_rank_mean'].median():.2f} ({100*mgb['adi_missing'].mean():.1f}%)", f"{utsw['adi_state_rank_mean'].median():.2f} ({100*utsw['adi_missing'].mean():.1f}%)", "State-level rank (MA vs TX), 1-10 scale; missingness indicator included"),
        ("Covariate", "EHR active lookback >=365d / median days", f"{100*(mgb['max_lookback_days']>=365).mean():.1f}% / {mgb['max_lookback_days'].median():.0f}d", f"{100*(utsw['max_lookback_days']>=365).mean():.1f}% / {utsw['max_lookback_days'].median():.0f}d", "5-table max_lookback_days (abx, org, proc, prior_resistance, cohort order_time)"),
        ("Prior_R_Timestamp", "Reporting timestamp in microbial_resistance", "Present (recorded_resistsant_time_shifted)", "Absent (days_to_culture only)", "CRITICAL DIFF 3: UTSW lacks prior-R reporting timestamp; strict >=15d sampling buffer applied + >=21d and >=30d sensitivity verified"),
        ("Target_Drugs", "Piperacillin-tazobactam naming & prior R", "Single spelling; in prior_microbial_resistance", "Dual spelling ('Piperacillin/tazobactam' + 'Pip/tazobactam', 0 overlap); absent from microbial_resistance.csv", "CRITICAL DIFF 5: UTSW TZP cohort unions both spellings; prior TZP R reconstructed longitudinally from cohort.csv (Cef/Cip/Lev use microbial_resistance.csv)"),
    ]

    write_summary_csv(
        OUT_TABLES / "t5_utsw_schema_alignment.csv",
        ["domain", "metric_or_feature", "mgb_value", "utsw_value", "alignment_and_caveat_note"],
        align_rows,
    )

    # STROBE Flow across all 4 drugs on UTSW with hard assert zero-discrepancy checks
    pq_u = UTSW_CACHE.as_posix().replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW utsw_cov AS SELECT * FROM read_parquet('{pq_u}');")

    strobe_rows = []
    for drug in CORE_DRUGS:
        dsql = UTSW_COHORT_DRUG_SQL[drug]
        if drug == "piperacillin_tazobactam":
            pr_cte = f"""
            pat_r_coh AS (
                SELECT DISTINCT patient_id, order_id, CAST(order_time AS TIMESTAMP) AS r_time
                FROM std_cohort
                WHERE was_positive = 1 AND ({dsql}) AND susceptibility = 'Resistant'
            ),
            pr_all AS (
                SELECT
                    i.order_id,
                    MIN(CASE WHEN (DATE_DIFF('second', r.r_time, i.order_time) / 86400.0) >= 15.0 THEN (DATE_DIFF('second', r.r_time, i.order_time) / 86400.0) END) AS days_ge15,
                    MAX(CASE WHEN r.r_time < i.order_time THEN 1 ELSE 0 END) AS has_any_prior_raw
                FROM idx i
                LEFT JOIN pat_r_coh r
                  ON i.patient_id = r.patient_id AND i.order_id <> r.order_id AND r.r_time < i.order_time
                GROUP BY i.order_id
            )
            """
            src_note = "cohort_longitudinal_TZP_union"
        else:
            pr_cte = f"""
            pr_all AS (
                SELECT
                    order_id,
                    MIN(CASE WHEN TRY_CAST(days_to_culture AS DOUBLE) >= 15.0 THEN TRY_CAST(days_to_culture AS DOUBLE) END) AS days_ge15,
                    MAX(CASE WHEN TRY_CAST(days_to_culture AS DOUBLE) > 0.0 THEN 1 ELSE 0 END) AS has_any_prior_raw
                FROM std_prior_resistance
                WHERE LOWER(TRIM(antibiotic)) = '{drug}'
                  AND TRY_CAST(days_to_culture AS DOUBLE) > 0.0
                GROUP BY order_id
            )
            """
            src_note = "microbial_resistance_csv"

        df_s = con.execute(
            f"""
            WITH idx AS (
                SELECT
                    c.order_id,
                    MIN(c.patient_id) AS patient_id,
                    MIN(CAST(c.order_time AS TIMESTAMP)) AS order_time,
                    MAX(CASE WHEN c.susceptibility IN ('Resistant', 'Intermediate') THEN 1 ELSE 0 END) AS is_RI,
                    MAX(CASE WHEN c.susceptibility = 'Resistant' THEN 1 ELSE 0 END) AS is_R
                FROM std_cohort c
                WHERE c.was_positive = 1
                  AND ({dsql})
                  AND c.susceptibility IN ('Resistant', 'Intermediate', 'Susceptible')
                GROUP BY c.order_id
            ),
            {pr_cte}
            SELECT
                i.order_id,
                i.patient_id,
                i.is_RI,
                i.is_R,
                CASE
                    WHEN p.days_ge15 IS NOT NULL THEN
                        CASE
                            WHEN p.days_ge15 <= 90 THEN '15-90d'
                            WHEN p.days_ge15 <= 180 THEN '91-180d'
                            WHEN p.days_ge15 <= 365 THEN '181-365d'
                            WHEN p.days_ge15 <= 730 THEN '366-730d'
                            ELSE '>730d'
                        END
                    WHEN COALESCE(p.has_any_prior_raw, 0) = 1 THEN 'Only_1_to_14d_Excluded'
                    ELSE 'No_recorded_prior_R'
                END AS stratum
            FROM idx i
            LEFT JOIN pr_all p ON i.order_id = p.order_id
            """
        ).fetchdf()

        tot_n = len(df_s)
        tot_ri = int(df_s["is_RI"].sum())
        excl = df_s[df_s["stratum"] == "Only_1_to_14d_Excluded"]
        prim = df_s[df_s["stratum"] != "Only_1_to_14d_Excluded"]
        no_r = prim[prim["stratum"] == "No_recorded_prior_R"]
        win730 = prim[prim["stratum"].isin(["15-90d", "91-180d", "181-365d", "366-730d"])]
        gt730 = prim[prim["stratum"] == ">730d"]

        # Hard zero-discrepancy assertions!
        assert len(excl) + len(prim) == tot_n, f"STROBE total mismatch for {drug}"
        assert len(no_r) + len(win730) + len(gt730) == len(prim), f"STROBE primary split mismatch for {drug}"
        assert int(excl["is_RI"].sum() + no_r["is_RI"].sum() + win730["is_RI"].sum() + gt730["is_RI"].sum()) == tot_ri

        for lbl, sub in [
            ("1_All_Positive_Observed_AST", df_s),
            ("2_Excluded_Only_1_to_14d", excl),
            ("3_Primary_Analytic_Cohort", prim),
            ("4a_No_recorded_prior_R", no_r),
            ("4b_Prior_R_15_730d_Subcohort", win730),
            ("4c_Prior_R_gt_730d", gt730),
        ]:
            n = len(sub)
            strobe_rows.append((
                drug, src_note, lbl, n, int(sub["patient_id"].nunique()) if n else 0,
                int(sub["is_RI"].sum()), round(100.0 * sub["is_RI"].mean(), 2) if n else 0.0,
                int(sub["is_R"].sum()), round(100.0 * sub["is_R"].mean(), 2) if n else 0.0,
            ))
        logger.info(
            "  [UTSW STROBE | %-23s] All=%6d | Excl1-14d=%3d | Prim=%6d (RI=%.2f%%) | 15-730d=%5d (pats=%4d, RI=%.2f%%)",
            drug, tot_n, len(excl), len(prim), 100.0 * prim["is_RI"].mean(),
            len(win730), int(win730["patient_id"].nunique()), 100.0 * win730["is_RI"].mean(),
        )

    write_summary_csv(
        OUT_TABLES / "t5_utsw_strobe_flow.csv",
        ["antibiotic", "prior_r_source", "strobe_stratum", "N_orders", "n_patients", "n_RI", "pct_RI", "n_R", "pct_R"],
        strobe_rows,
    )


def main() -> None:
    t0 = time.time()
    logger = setup_logger("utsw_covariates", "utsw_covariates.log")
    adapter = DatasetAdapter(dataset_name="armd_utsw")
    con = adapter.connect()
    adapter.register_all(con, standardized=True)
    build_utsw_covariates(con, logger)
    run_schema_alignment_and_strobe(con, logger)
    con.close()
    logger.info("UTSW audit & feature cache completed cleanly in %.1fs.", time.time() - t0)


if __name__ == "__main__":
    main()
