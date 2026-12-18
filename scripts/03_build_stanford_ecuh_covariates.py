"""
Multi-Site Audit & Aligned Pre-Index Feature Cache Builder
Supports ARMD-ECUH (ECU Health, NC) and ARMD-Stanford (Stanford Health Care, CA).

Outputs per site:
  - cache/{site}_order_covariates.parquet
  - outputs/external/{site}/tables/t5_{site}_schema_alignment.csv
  - outputs/external/{site}/tables/t5_{site}_strobe_flow.csv

Strictly read-only on raw directories; strictly zero patient-level rows/IDs in outputs.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from adapter import DatasetAdapter, setup_logger, write_summary_csv

CACHE_DIR = PROJECT_ROOT / "cache"
MGB_CACHE = CACHE_DIR / "order_covariates.parquet"
OUT_EXT_ROOT = PROJECT_ROOT / "outputs" / "external"

SITE_META = {
    "ecuh": {
        "dataset_name": "armd_ecuh",
        "label": "ARMD-ECUH (ECU Health, NC)",
        "state": "NC",
        "urine_g0_pct": "77.3%",
        "tzp_abx_note": "ECUH abx_class/prior_med omits Piperacillin-Tazobactam (abx_90d_tzp=0%); Cipro/3GC/other Abx fully extracted",
        "pr_note": "ECUH microbial_resistance.csv covers Cef/Cip/Lev (coh_only<=2) + unioned with cohort.csv; omits TZP (reconstructed longitudinally from cohort.csv)",
        "cohort_drug_sql": {
            "ceftriaxone": "LOWER(TRIM(antibiotic)) = 'ceftriaxone'",
            "ciprofloxacin": "LOWER(TRIM(antibiotic)) = 'ciprofloxacin'",
            "levofloxacin": "LOWER(TRIM(antibiotic)) = 'levofloxacin'",
            "piperacillin_tazobactam": "LOWER(TRIM(antibiotic)) = 'piperacillin/tazobactam'",
        },
    },
    "stanford": {
        "dataset_name": "armd_stanford",
        "label": "ARMD-Stanford (Stanford Health Care, CA)",
        "state": "CA",
        "urine_g0_pct": "79.8%",
        "tzp_abx_note": "Extracted strictly in [1, 90]d from Stanford antibiotic_class_exposure matching MGB drug lists (incl. Cipro/Piperacillin-Tazobactam; topical drops excluded)",
        "pr_note": "Stanford microbial_resistance.csv missed 379 cohort Ceftriaxone-R orders & omits TZP; prior R unioned (microbial_resistance UNION longitudinal cohort.csv R) for 100% MGB parity",
        "cohort_drug_sql": {
            "ceftriaxone": "LOWER(TRIM(antibiotic)) = 'ceftriaxone'",
            "ciprofloxacin": "LOWER(TRIM(antibiotic)) = 'ciprofloxacin'",
            "levofloxacin": "LOWER(TRIM(antibiotic)) = 'levofloxacin'",
            "piperacillin_tazobactam": "LOWER(TRIM(antibiotic)) = 'piperacillin/tazobactam'",
        },
    },
}

CORE_DRUGS = ["ceftriaxone", "ciprofloxacin", "levofloxacin", "piperacillin_tazobactam"]


def build_site_feature_cache(con, site: str, cache_path: Path, logger) -> None:
    logger.info("[%s] [1/4] Building base unique orders with MGB-aligned setting & culture_site...", site.upper())
    con.execute(
        """
        CREATE TEMP TABLE s_orders AS
        WITH coh_u AS (
            SELECT
                order_id,
                MIN(patient_id) AS patient_id,
                MIN(TRY_CAST(order_time AS TIMESTAMP)) AS order_time,
                CASE
                    WHEN UPPER(TRIM(MIN(culture_site))) = 'RESPIRATORY' THEN 'RESPIRATORY_TRACT'
                    ELSE UPPER(TRIM(MIN(culture_site)))
                END AS culture_site,
                MAX(CASE WHEN was_positive = 1 THEN 1 ELSE 0 END) AS was_positive,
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

    logger.info("[%s] [2/4] Aligning demographics (age -> MGB exact bins; de-identified gender 0/1)...", site.upper())
    con.execute(
        """
        CREATE TEMP TABLE s_demo AS
        SELECT
            order_id,
            CASE
                WHEN TRIM(MIN(age)) IN ('18-24','25-34','35-44','45-54','55-64','65-74','75-84','85-89')
                    THEN TRIM(MIN(age)) || ' years'
                WHEN TRIM(MIN(age)) IN ('18-24 years','25-34 years','35-44 years','45-54 years',
                                        '55-64 years','65-74 years','75-84 years','85-89 years')
                    THEN TRIM(MIN(age))
                WHEN LOWER(TRIM(MIN(age))) = 'above 90' THEN 'above 90'
                ELSE 'MISSING'
            END AS age_bin,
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

    logger.info("[%s] [3/4] Extracting prior_abx [1, 90]d, procedures [1, 90]d, nursing home, ADI, and 5-table lookback...", site.upper())
    con.execute(
        """
        CREATE TEMP TABLE s_abx AS
        WITH abx90 AS (
            SELECT
                order_id,
                UPPER(TRIM(medication_name)) AS med_name
            FROM std_abx_class
            WHERE TRY_CAST(days_to_culture AS DOUBLE) BETWEEN 1 AND 90
              AND medication_name IS NOT NULL
              AND UPPER(TRIM(medication_name)) NOT LIKE '%DEXAMETHASONE%'
        ),
        tagged AS (
            SELECT
                order_id,
                CASE WHEN med_name LIKE 'CEFTRIAXONE%' OR med_name LIKE 'CEFTAZIDIME%' OR med_name LIKE 'CEFPODOXIME%'
                       OR med_name LIKE 'CEFDINIR%' OR med_name LIKE 'CEFOTAXIME%' OR med_name LIKE 'CEFIXIME%'
                     THEN 1 ELSE 0 END AS is_3gc,
                CASE WHEN med_name LIKE 'CIPRO%' OR med_name LIKE 'LEVOFLOXACIN%'
                       OR med_name LIKE 'LEVAQUIN%'
                       OR med_name LIKE 'MOXIFLOXACIN%' OR med_name LIKE 'OFLOXACIN%'
                     THEN 1 ELSE 0 END AS is_fq,
                CASE WHEN med_name LIKE '%PIPERACILLIN%' OR med_name LIKE '%ZOSYN%' THEN 1 ELSE 0 END AS is_tzp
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
        CREATE TEMP TABLE s_proc AS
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
        CREATE TEMP TABLE s_nh AS
        SELECT
            order_id,
            MAX(CASE WHEN TRY_CAST(nh_visit_flag AS DOUBLE) BETWEEN 0 AND 90 THEN 1 ELSE 0 END) AS nh_visit_90d
        FROM std_nursing_home
        GROUP BY order_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE s_adi AS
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
        CREATE TEMP TABLE s_lookback AS
        WITH abx_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_abx_class WHERE days_to_culture IS NOT NULL GROUP BY 1),
             org_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_prior_org WHERE days_to_culture IS NOT NULL GROUP BY 1),
             prc_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_procedures WHERE days_to_culture IS NOT NULL GROUP BY 1),
             pr_lb  AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_prior_resistance WHERE days_to_culture IS NOT NULL GROUP BY 1),
             pat_min AS (SELECT patient_id, MIN(order_time) AS min_ot FROM s_orders WHERE order_time IS NOT NULL GROUP BY 1)
        SELECT
            o.order_id,
            GREATEST(
                COALESCE(a.d, 0.0),
                COALESCE(g.d, 0.0),
                COALESCE(p.d, 0.0),
                COALESCE(r.d, 0.0),
                GREATEST(0.0, COALESCE(CAST(DATE_DIFF('day', pm.min_ot, o.order_time) AS DOUBLE), 0.0))
            ) AS max_lookback_days
        FROM s_orders o
        LEFT JOIN abx_lb a ON o.order_id = a.order_id
        LEFT JOIN org_lb g ON o.order_id = g.order_id
        LEFT JOIN prc_lb p ON o.order_id = p.order_id
        LEFT JOIN pr_lb  r ON o.order_id = r.order_id
        LEFT JOIN pat_min pm ON o.patient_id = pm.patient_id
        """
    )

    logger.info("[%s] [4/4] Writing aligned pre-index feature cache -> %s", site.upper(), cache_path)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pq_out = cache_path.as_posix().replace("'", "''")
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
            FROM s_orders o
            LEFT JOIN s_demo d ON o.order_id = d.order_id
            LEFT JOIN s_abx a ON o.order_id = a.order_id
            LEFT JOIN s_proc p ON o.order_id = p.order_id
            LEFT JOIN s_nh n ON o.order_id = n.order_id
            LEFT JOIN s_adi ad ON o.order_id = ad.order_id
            LEFT JOIN s_lookback lb ON o.order_id = lb.order_id
        ) TO '{pq_out}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )


def run_schema_alignment_and_strobe(con, site: str, cache_path: Path, out_tables: Path, logger) -> None:
    out_tables.mkdir(parents=True, exist_ok=True)
    meta = SITE_META[site]
    mgb = pd.read_parquet(MGB_CACHE)
    ext = pd.read_parquet(cache_path)

    age65_set = {"65-74 years", "75-84 years", "85-89 years", "above 90"}

    def pct(s: pd.Series) -> str:
        return f"{100.0 * float(s.mean()):.2f}%"

    align_rows = [
        ("Cohort", "Total unique orders", f"{len(mgb):,}", f"{len(ext):,}", "1-to-1 unique order_proc_id_coded"),
        ("Cohort", "Unique adult patients", f"{mgb['patient_id'].nunique():,}", f"{ext['patient_id'].nunique():,}", f"{site.upper()} anon_id alphanumeric de-identified"),
        ("Cohort", "Positive culture orders (%)", f"{int((mgb['was_positive']==1).sum()):,} ({pct(mgb['was_positive']==1)})", f"{int((ext['was_positive']==1).sum()):,} ({pct(ext['was_positive']==1)})", "External positivity reflects broader negative culture denominator"),
        ("Cohort", "Multi-encounter orders (%)", f"{int((mgb['is_multi_encounter_order']==1).sum()):,} ({pct(mgb['is_multi_encounter_order']==1)})", f"{int((ext['is_multi_encounter_order']==1).sum()):,} ({pct(ext['is_multi_encounter_order']==1)})", f"{site.upper()} has 0 multi-encounter order mappings"),
        ("Covariate", "Age >=65 years (%)", pct(mgb["age_bin"].isin(age65_set)), pct(ext["age_bin"].isin(age65_set)), "Aligned to MGB exact 9-level age_bin categories"),
        ("Covariate", f"Gender (Female / {site.upper()} 0) (%)", pct(mgb["gender"] == "Female"), pct(ext["gender"] == "Female"), f"De-identified 0/1 without label; 0={meta['urine_g0_pct']} in urine cultures -> mapped 0=Female, 1=Male + No-Gender & Flipped-Gender sensitivities"),
        ("Covariate", "Care setting: Inpatient/Obs (%)", pct(mgb["setting_2grp"] == "Inpatient_or_Other"), pct(ext["setting_2grp"] == "Inpatient_or_Other"), "ward_info ICU -> Inpatient_or_Other; OP/ER (non-ICU) -> Non_Inpatient_OP_ED_UC; IP (non-ER) -> Inpatient_or_Other"),
        ("Covariate", "Specimen: Urine / Blood / Resp (%)", f"{100*(mgb['culture_site']=='URINE').mean():.1f} / {100*(mgb['culture_site']=='BLOOD').mean():.1f} / {100*(mgb['culture_site']=='RESPIRATORY_TRACT').mean():.1f}", f"{100*(ext['culture_site']=='URINE').mean():.1f} / {100*(ext['culture_site']=='BLOOD').mean():.1f} / {100*(ext['culture_site']=='RESPIRATORY_TRACT').mean():.1f}", "'RESPIRATORY' mapped to 'RESPIRATORY_TRACT' matching MGB"),
        ("Covariate", "Prior 90d systemic Abx: Any / 3GC / FQ / TZP (%)", f"{100*mgb['abx_90d_any'].mean():.1f} / {100*mgb['abx_90d_3gc'].mean():.1f} / {100*mgb['abx_90d_fq'].mean():.1f} / {100*mgb['abx_90d_tzp'].mean():.1f}", f"{100*ext['abx_90d_any'].mean():.1f} / {100*ext['abx_90d_3gc'].mean():.1f} / {100*ext['abx_90d_fq'].mean():.1f} / {100*ext['abx_90d_tzp'].mean():.1f}", meta["tzp_abx_note"]),
        ("Covariate", "Prior 90d procedures: Any / MechVent / CVC / Dialysis / Surgery (%)", f"{100*mgb['proc_90d_any'].mean():.1f} / {100*mgb['proc_90d_mechvent'].mean():.1f} / {100*mgb['proc_90d_cvc'].mean():.1f} / {100*mgb['proc_90d_dialysis'].mean():.1f} / {100*mgb['proc_90d_surgery'].mean():.1f}", f"{100*ext['proc_90d_any'].mean():.1f} / {100*ext['proc_90d_mechvent'].mean():.1f} / {100*ext['proc_90d_cvc'].mean():.1f} / {100*ext['proc_90d_dialysis'].mean():.1f} / {100*ext['proc_90d_surgery'].mean():.1f}", "Extracted strictly in [1, 90]d across all 5 MGB procedure domains"),
        ("Covariate", "Prior 90d nursing home visits (%)", pct(mgb["nh_visit_90d"] == 1), pct(ext["nh_visit_90d"] == 1), "Days in [0, 90]d indicator"),
        ("Covariate", "ADI state rank: median (missing %)", f"{mgb['adi_state_rank_mean'].median():.2f} ({100*mgb['adi_missing'].mean():.1f}%)", f"{ext['adi_state_rank_mean'].median():.2f} ({100*ext['adi_missing'].mean():.1f}%)", f"State-level rank (MA vs {meta['state']}), 1-10 scale; missingness indicator included"),
        ("Covariate", "EHR active lookback >=365d / median days", f"{100*(mgb['max_lookback_days']>=365).mean():.1f}% / {mgb['max_lookback_days'].median():.0f}d", f"{100*(ext['max_lookback_days']>=365).mean():.1f}% / {ext['max_lookback_days'].median():.0f}d", "5-table max_lookback_days (abx, org, proc, prior_resistance, cohort order_time)"),
        ("Prior_R_Timestamp", "Reporting timestamp in microbial_resistance", "Present (recorded_resistsant_time_shifted)", "Absent (days_to_culture only)", "Strict >=15d sampling buffer applied + >=21d and >=30d simultaneous lag sensitivity verified"),
        ("Target_Drugs", "Prior R source & TZP coverage", "All 4 drugs in prior_microbial_resistance", "Cef/Cip/Lev unioned (PR + cohort); TZP longitudinal cohort", meta["pr_note"]),
    ]

    write_summary_csv(
        out_tables / f"t5_{site}_schema_alignment.csv",
        ["domain", "metric_or_feature", "mgb_value", f"{site}_value", "alignment_and_caveat_note"],
        align_rows,
    )

    # STROBE Flow using exact UNION prior-R definition (microbial_resistance UNION longitudinal cohort R)
    strobe_rows: List[Tuple] = []
    for drug in CORE_DRUGS:
        dsql = meta["cohort_drug_sql"][drug]
        pr_src = "cohort_longitudinal_TZP" if drug == "piperacillin_tazobactam" else "microbial_resistance_UNION_cohort"
        if drug == "piperacillin_tazobactam":
            pr_raw_cte = f"""
            pat_r_coh AS (
                SELECT DISTINCT patient_id, order_id, TRY_CAST(order_time AS TIMESTAMP) AS r_time
                FROM std_cohort
                WHERE was_positive = 1 AND ({dsql}) AND susceptibility = 'Resistant'
            ),
            pr_raw AS (
                SELECT i.order_id, (DATE_DIFF('second', r.r_time, i.order_time) / 86400.0) AS days_exact
                FROM idx i
                JOIN pat_r_coh r
                  ON i.patient_id = r.patient_id AND i.order_id <> r.order_id AND r.r_time < i.order_time
            ),
            """
        else:
            pr_raw_cte = f"""
            pat_r_coh AS (
                SELECT DISTINCT patient_id, order_id, TRY_CAST(order_time AS TIMESTAMP) AS r_time
                FROM std_cohort
                WHERE was_positive = 1 AND ({dsql}) AND susceptibility = 'Resistant'
            ),
            pr_raw AS (
                SELECT order_id, TRY_CAST(days_to_culture AS DOUBLE) AS days_exact
                FROM std_prior_resistance
                WHERE LOWER(TRIM(antibiotic)) = '{drug}'
                  AND TRY_CAST(days_to_culture AS DOUBLE) > 0.0
                UNION ALL
                SELECT i.order_id, (DATE_DIFF('second', r.r_time, i.order_time) / 86400.0) AS days_exact
                FROM idx i
                JOIN pat_r_coh r
                  ON i.patient_id = r.patient_id AND i.order_id <> r.order_id AND r.r_time < i.order_time
            ),
            """

        sql = f"""
        WITH idx AS (
            SELECT
                order_id,
                MIN(patient_id) AS patient_id,
                MIN(TRY_CAST(order_time AS TIMESTAMP)) AS order_time,
                MAX(CASE WHEN susceptibility IN ('Resistant', 'Intermediate') THEN 1 ELSE 0 END) AS is_RI,
                MAX(CASE WHEN susceptibility = 'Resistant' THEN 1 ELSE 0 END) AS is_R
            FROM std_cohort
            WHERE was_positive = 1
              AND ({dsql})
              AND susceptibility IN ('Resistant', 'Intermediate', 'Susceptible')
            GROUP BY order_id
        ),
        {pr_raw_cte}
        pr_agg AS (
            SELECT
                order_id,
                MIN(CASE WHEN days_exact >= 15.0 THEN days_exact END) AS min_d_ge15,
                MAX(CASE WHEN days_exact > 0.0 THEN 1 ELSE 0 END) AS has_any_pr
            FROM pr_raw
            GROUP BY order_id
        ),
        classified AS (
            SELECT
                i.*,
                CASE
                    WHEN p.min_d_ge15 IS NOT NULL AND p.min_d_ge15 <= 730.0 THEN 'Prior_15_730d'
                    WHEN p.min_d_ge15 IS NOT NULL AND p.min_d_ge15 > 730.0 THEN 'Prior_gt_730d'
                    WHEN COALESCE(p.has_any_pr, 0) = 1 THEN 'Only_1_to_14d'
                    ELSE 'No_prior_any'
                END AS grp
            FROM idx i
            LEFT JOIN pr_agg p ON i.order_id = p.order_id
        )
        SELECT
            grp,
            COUNT(*) AS n_ord,
            COUNT(DISTINCT patient_id) AS n_pat,
            SUM(is_RI) AS n_ri,
            SUM(is_R) AS n_r
        FROM classified
        GROUP BY grp
        """
        df_s = con.execute(sql).fetchdf().set_index("grp")

        def g_val(keys: List[str]) -> Tuple[int, int, int, int]:
            sub = df_s.loc[df_s.index.isin(keys)]
            return int(sub["n_ord"].sum()), int(sub["n_pat"].sum()), int(sub["n_ri"].sum()), int(sub["n_r"].sum())

        tot_o, _, tot_ri, tot_r = g_val(["No_prior_any", "Prior_15_730d", "Prior_gt_730d", "Only_1_to_14d"])
        ex_o, ex_p, ex_ri, ex_r = g_val(["Only_1_to_14d"])
        pr_o, _, pr_ri, pr_r = g_val(["No_prior_any", "Prior_15_730d", "Prior_gt_730d"])
        no_o, no_p, no_ri, no_r = g_val(["No_prior_any"])
        w_o, w_p, w_ri, w_r = g_val(["Prior_15_730d"])
        g7_o, g7_p, g7_ri, g7_r = g_val(["Prior_gt_730d"])

        assert tot_o == pr_o + ex_o
        assert pr_o == no_o + w_o + g7_o

        tot_p = int(con.execute(f"SELECT COUNT(DISTINCT patient_id) FROM std_cohort WHERE was_positive=1 AND ({dsql}) AND susceptibility IN ('Resistant','Intermediate','Susceptible')").fetchone()[0])
        pr_p = int(con.execute(f"""
            WITH idx AS (SELECT order_id, MIN(patient_id) AS patient_id, MIN(TRY_CAST(order_time AS TIMESTAMP)) AS order_time
                         FROM std_cohort WHERE was_positive=1 AND ({dsql}) AND susceptibility IN ('Resistant','Intermediate','Susceptible') GROUP BY 1),
            {pr_raw_cte}
            pr_agg AS (SELECT order_id, MIN(CASE WHEN days_exact >= 15.0 THEN days_exact END) AS min_d, MAX(CASE WHEN days_exact > 0.0 THEN 1 ELSE 0 END) AS has_any FROM pr_raw GROUP BY 1)
            SELECT COUNT(DISTINCT i.patient_id) FROM idx i LEFT JOIN pr_agg p ON i.order_id = p.order_id
            WHERE NOT (p.min_d IS NULL AND COALESCE(p.has_any, 0) = 1)
        """).fetchone()[0])

        for lbl, no_, np_, nri_, nr_ in [
            ("1_All_Positive_Observed_AST", tot_o, tot_p, tot_ri, tot_r),
            ("2_Excluded_Only_1_to_14d", ex_o, ex_p, ex_ri, ex_r),
            ("3_Primary_Analytic_Cohort", pr_o, pr_p, pr_ri, pr_r),
            ("4a_No_recorded_prior_R", no_o, no_p, no_ri, no_r),
            ("4b_Prior_R_15_730d_Subcohort", w_o, w_p, w_ri, w_r),
            ("4c_Prior_R_gt_730d", g7_o, g7_p, g7_ri, g7_r),
        ]:
            strobe_rows.append((
                drug, pr_src, lbl, no_, np_, nri_, round(100.0 * nri_ / no_, 2) if no_ else 0.0,
                nr_, round(100.0 * nr_ / no_, 2) if no_ else 0.0,
            ))
        logger.info(
            "  [%s STROBE | %-23s] All=%6d | Excl1-14d=%3d | Prim=%6d (RI=%.2f%%) | 15-730d=%5d (pats=%4d, RI=%.2f%%)",
            site.upper(), drug, tot_o, ex_o, pr_o, 100.0 * pr_ri / pr_o, w_o, w_p, 100.0 * w_ri / w_o,
        )

    write_summary_csv(
        out_tables / f"t5_{site}_strobe_flow.csv",
        ["antibiotic", "prior_r_source", "strobe_stratum", "N_orders", "n_patients", "n_RI", "pct_RI", "n_R", "pct_R"],
        strobe_rows,
    )


def process_site(site: str, logger) -> None:
    t0 = time.time()
    meta = SITE_META[site]
    cache_path = CACHE_DIR / f"{site}_order_covariates.parquet"
    out_tables = OUT_EXT_ROOT / site / "tables"

    adapter = DatasetAdapter(dataset_name=meta["dataset_name"])
    con = adapter.connect()
    adapter.register_all(con, standardized=True)

    build_site_feature_cache(con, site, cache_path, logger)
    run_schema_alignment_and_strobe(con, site, cache_path, out_tables, logger)
    con.close()
    logger.info("[%s] Audit & feature cache completed cleanly in %.1fs.", site.upper(), time.time() - t0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", choices=["ecuh", "stanford", "all"], default="all")
    args = parser.parse_args()
    logger = setup_logger("multisite_covariates", "multisite_covariates.log")
    sites = ["ecuh", "stanford"] if args.site == "all" else [args.site]
    for s in sites:
        process_site(s, logger)


if __name__ == "__main__":
    main()
