"""
Full EHR Covariate Feature Engineering & QC (ARMD-MGB v2.0.0)
Builds a deduplicated order-level Parquet cache (cache/order_covariates.parquet)
and a privacy-safe aggregate QC table (outputs/mgb/tables/t0_covariate_qc_summary.csv).

Key bias-prevention & data-cleaning safeguards:
1. Deduplicates multi-encounter orders (~0.98%) at order_proc_id_coded (inpatient priority),
   flagging is_multi_encounter_order for Sensitivity #6.
2. Computes Quan (2005) 31-domain Elixhauser directly from deduplicated (order_id, ICD10),
   eliminating both AHRQ CCSR duplication and the upstream corrupted 'Congestive heart failure'
   category bug discovered in quality control.
3. Extracts prior_abx strictly in [1, 90] days (excluding day-0 same-day empiric therapy)
   split into drug-class-specific same-class vs other-class exposure.
4. Extracts prior_procedures in [1, 90] days (5 procedure types + cumulative days),
   nursing_home_visits (90d & 154d), ADI state rank (deduplicated mean + missing indicator),
   and 5-table max_lookback_days.
5. Extracts labs strictly at Period_Day = 14 (avoiding 3x fan-out) with hgb / 1000 -> g/dL,
   vitals with Fahrenheit -> Celsius conversion, and P0.5-P99.5 Winsorization.

Strictly PhysioNet DUA compliant: Parquet cache stays local; zero IDs exported to outputs/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter import (
    PROJECT_ROOT,
    DatasetAdapter,
    setup_logger,
    write_summary_csv,
)

CACHE_DIR = PROJECT_ROOT / "cache"
TABLES_DIR = PROJECT_ROOT / "outputs" / "mgb" / "tables"

# Standard Quan (2005) ICD-10 Elixhauser Comorbidity SQL Mapping (31 domains)
QUAN_ELIXHAUSER_SQL = """
CASE
    -- 1. Congestive heart failure
    WHEN icd LIKE 'I50%' OR icd IN ('I09.9','I11.0','I13.0','I13.2','I25.5','I42.0','I42.5','I42.6','I42.7','I42.8','I42.9','I43.0','I43.1','I43.2','I43.8','P29.0') THEN 'chf'
    -- 2. Cardiac arrhythmias
    WHEN icd LIKE 'I47%' OR icd LIKE 'I48%' OR icd LIKE 'I49%' OR icd IN ('I44.1','I44.2','I44.3','I45.6','I45.9','R00.0','R00.1','R00.8','T82.1','Z45.0','Z95.0') THEN 'arrhythmia'
    -- 3. Valvular disease
    WHEN icd LIKE 'I05%' OR icd LIKE 'I06%' OR icd LIKE 'I07%' OR icd LIKE 'I08%' OR icd LIKE 'I34%' OR icd LIKE 'I35%' OR icd LIKE 'I36%' OR icd LIKE 'I37%' OR icd LIKE 'I38%' OR icd LIKE 'I39%' OR icd IN ('A52.0','I09.1','I09.8','Q23.0','Q23.1','Q23.2','Q23.3','Z95.2','Z95.3','Z95.4') THEN 'valvular'
    -- 4. Pulmonary circulation disorders
    WHEN icd LIKE 'I26%' OR icd LIKE 'I27%' OR icd IN ('I28.0','I28.8','I28.9') THEN 'pulm_circ'
    -- 5. Peripheral vascular disorders
    WHEN icd LIKE 'I70%' OR icd LIKE 'I71%' OR icd IN ('I73.1','I73.8','I73.9','I77.1','I79.0','I79.2','K55.1','K55.8','K55.9','Z95.8','Z95.9') THEN 'pvd'
    -- 6. Hypertension, uncomplicated
    WHEN icd LIKE 'I10%' THEN 'htn_uncomp'
    -- 7. Hypertension, complicated
    WHEN icd LIKE 'I11%' OR icd LIKE 'I12%' OR icd LIKE 'I13%' OR icd LIKE 'I15%' THEN 'htn_comp'
    -- 8. Paralysis
    WHEN icd LIKE 'G81%' OR icd LIKE 'G82%' OR icd IN ('G04.1','G11.4','G80.1','G80.2','G83.0','G83.1','G83.2','G83.3','G83.4','G83.9') THEN 'paralysis'
    -- 9. Other neurological disorders
    WHEN icd LIKE 'G10%' OR icd LIKE 'G11%' OR icd LIKE 'G12%' OR icd LIKE 'G13%' OR icd LIKE 'G20%' OR icd LIKE 'G21%' OR icd LIKE 'G22%' OR icd LIKE 'G35%' OR icd LIKE 'G36%' OR icd LIKE 'G37%' OR icd LIKE 'G40%' OR icd LIKE 'G41%' OR icd IN ('G25.4','G25.5','G31.2','G31.8','G31.9','G32.0','G93.1','G93.4','R47.0','R56.0','R56.8','R56.9') THEN 'neuro_other'
    -- 10. Chronic pulmonary disease
    WHEN icd LIKE 'J40%' OR icd LIKE 'J41%' OR icd LIKE 'J42%' OR icd LIKE 'J43%' OR icd LIKE 'J44%' OR icd LIKE 'J45%' OR icd LIKE 'J46%' OR icd LIKE 'J47%' OR icd LIKE 'J60%' OR icd LIKE 'J61%' OR icd LIKE 'J62%' OR icd LIKE 'J63%' OR icd LIKE 'J64%' OR icd LIKE 'J65%' OR icd LIKE 'J66%' OR icd LIKE 'J67%' OR icd IN ('I27.8','I27.9','J68.4','J70.1','J70.3') THEN 'cpd'
    -- 11. Diabetes, uncomplicated
    WHEN icd LIKE 'E10.0%' OR icd LIKE 'E10.1%' OR icd LIKE 'E10.9%' OR icd LIKE 'E11.0%' OR icd LIKE 'E11.1%' OR icd LIKE 'E11.9%' OR icd LIKE 'E12.0%' OR icd LIKE 'E12.1%' OR icd LIKE 'E12.9%' OR icd LIKE 'E13.0%' OR icd LIKE 'E13.1%' OR icd LIKE 'E13.9%' OR icd LIKE 'E14.0%' OR icd LIKE 'E14.1%' OR icd LIKE 'E14.9%' THEN 'dm_uncomp'
    -- 12. Diabetes, complicated
    WHEN icd LIKE 'E10.2%' OR icd LIKE 'E10.3%' OR icd LIKE 'E10.4%' OR icd LIKE 'E10.5%' OR icd LIKE 'E10.6%' OR icd LIKE 'E10.7%' OR icd LIKE 'E10.8%'
      OR icd LIKE 'E11.2%' OR icd LIKE 'E11.3%' OR icd LIKE 'E11.4%' OR icd LIKE 'E11.5%' OR icd LIKE 'E11.6%' OR icd LIKE 'E11.7%' OR icd LIKE 'E11.8%'
      OR icd LIKE 'E12.2%' OR icd LIKE 'E12.3%' OR icd LIKE 'E12.4%' OR icd LIKE 'E12.5%' OR icd LIKE 'E12.6%' OR icd LIKE 'E12.7%' OR icd LIKE 'E12.8%'
      OR icd LIKE 'E13.2%' OR icd LIKE 'E13.3%' OR icd LIKE 'E13.4%' OR icd LIKE 'E13.5%' OR icd LIKE 'E13.6%' OR icd LIKE 'E13.7%' OR icd LIKE 'E13.8%'
      OR icd LIKE 'E14.2%' OR icd LIKE 'E14.3%' OR icd LIKE 'E14.4%' OR icd LIKE 'E14.5%' OR icd LIKE 'E14.6%' OR icd LIKE 'E14.7%' OR icd LIKE 'E14.8%' THEN 'dm_comp'
    -- 13. Hypothyroidism
    WHEN icd LIKE 'E00%' OR icd LIKE 'E01%' OR icd LIKE 'E02%' OR icd LIKE 'E03%' OR icd LIKE 'E89.0%' THEN 'hypothyroid'
    -- 14. Renal failure
    WHEN icd LIKE 'N18%' OR icd LIKE 'N19%' OR icd IN ('I12.0','I13.1','I13.10','I13.11','I13.2','N25.0','Z49.0','Z49.1','Z49.2','Z94.0','Z99.2') THEN 'renal'
    -- 15. Liver disease
    WHEN icd LIKE 'B18%' OR icd LIKE 'I85%' OR icd LIKE 'K70%' OR icd LIKE 'K72%' OR icd LIKE 'K73%' OR icd LIKE 'K74%' OR icd LIKE 'K76%' OR icd IN ('I86.4','I98.2','K71.1','K71.3','K71.4','K71.5','K71.7','Z94.4') THEN 'liver'
    -- 16. Peptic ulcer disease excluding bleeding
    WHEN icd LIKE 'K25.7%' OR icd LIKE 'K25.9%' OR icd LIKE 'K26.7%' OR icd LIKE 'K26.9%' OR icd LIKE 'K27.7%' OR icd LIKE 'K27.9%' OR icd LIKE 'K28.7%' OR icd LIKE 'K28.9%' THEN 'pud'
    -- 17. AIDS/HIV
    WHEN icd LIKE 'B20%' OR icd LIKE 'B21%' OR icd LIKE 'B22%' OR icd LIKE 'B24%' THEN 'hiv'
    -- 18. Lymphoma
    WHEN icd LIKE 'C81%' OR icd LIKE 'C82%' OR icd LIKE 'C83%' OR icd LIKE 'C84%' OR icd LIKE 'C85%' OR icd LIKE 'C88%' OR icd LIKE 'C96%' OR icd LIKE 'C90.0%' OR icd LIKE 'C90.2%' THEN 'lymphoma'
    -- 19. Metastatic cancer
    WHEN icd LIKE 'C77%' OR icd LIKE 'C78%' OR icd LIKE 'C79%' OR icd LIKE 'C80%' THEN 'mets'
    -- 20. Solid tumor without metastasis
    WHEN (icd >= 'C00' AND icd < 'C27') OR (icd >= 'C30' AND icd < 'C35') OR (icd >= 'C37' AND icd < 'C42') OR icd LIKE 'C43%' OR (icd >= 'C45' AND icd < 'C59') OR (icd >= 'C60' AND icd < 'C77') OR icd LIKE 'C97%' THEN 'solid_tumor'
    -- 21. Rheumatoid arthritis / collagen vascular
    WHEN icd LIKE 'L94.0%' OR icd LIKE 'L94.1%' OR icd LIKE 'L94.3%' OR icd LIKE 'M05%' OR icd LIKE 'M06%' OR icd LIKE 'M08%' OR icd LIKE 'M12.0%' OR icd LIKE 'M12.3%' OR icd LIKE 'M30%' OR icd LIKE 'M31%' OR icd LIKE 'M32%' OR icd LIKE 'M33%' OR icd LIKE 'M34%' OR icd LIKE 'M35%' OR icd LIKE 'M45%' OR icd LIKE 'M46.1%' OR icd LIKE 'M46.8%' OR icd LIKE 'M46.9%' THEN 'rheum'
    -- 22. Coagulopathy
    WHEN icd LIKE 'D65%' OR icd LIKE 'D66%' OR icd LIKE 'D67%' OR icd LIKE 'D68%' OR icd LIKE 'D69.1%' OR icd LIKE 'D69.3%' OR icd LIKE 'D69.4%' OR icd LIKE 'D69.5%' OR icd LIKE 'D69.6%' THEN 'coag'
    -- 23. Obesity
    WHEN icd LIKE 'E66%' THEN 'obesity'
    -- 24. Weight loss
    WHEN icd LIKE 'E40%' OR icd LIKE 'E41%' OR icd LIKE 'E42%' OR icd LIKE 'E43%' OR icd LIKE 'E44%' OR icd LIKE 'E45%' OR icd LIKE 'E46%' OR icd LIKE 'R63.4%' OR icd LIKE 'R64%' THEN 'wt_loss'
    -- 25. Fluid and electrolyte disorders
    WHEN icd LIKE 'E22.2%' OR icd LIKE 'E86%' OR icd LIKE 'E87%' THEN 'fluid_elec'
    -- 26. Blood loss anemia
    WHEN icd LIKE 'D50.0%' THEN 'anemia_loss'
    -- 27. Deficiency anemia
    WHEN icd LIKE 'D50.8%' OR icd LIKE 'D50.9%' OR icd LIKE 'D51%' OR icd LIKE 'D52%' OR icd LIKE 'D53%' THEN 'anemia_def'
    -- 28. Alcohol abuse
    WHEN icd LIKE 'F10%' OR icd LIKE 'E52%' OR icd LIKE 'G62.1%' OR icd LIKE 'I42.6%' OR icd LIKE 'K29.2%' OR icd LIKE 'K70.0%' OR icd LIKE 'K70.3%' OR icd LIKE 'K70.9%' OR icd LIKE 'T51%' OR icd LIKE 'Z50.2%' OR icd LIKE 'Z71.4%' OR icd LIKE 'Z72.1%' THEN 'alcohol'
    -- 29. Drug abuse
    WHEN icd LIKE 'F11%' OR icd LIKE 'F12%' OR icd LIKE 'F13%' OR icd LIKE 'F14%' OR icd LIKE 'F15%' OR icd LIKE 'F16%' OR icd LIKE 'F18%' OR icd LIKE 'F19%' OR icd LIKE 'Z71.5%' OR icd LIKE 'Z72.2%' THEN 'drug_abuse'
    -- 30. Psychoses
    WHEN icd LIKE 'F20%' OR icd LIKE 'F22%' OR icd LIKE 'F23%' OR icd LIKE 'F24%' OR icd LIKE 'F25%' OR icd LIKE 'F28%' OR icd LIKE 'F29%' OR icd LIKE 'F30.2%' OR icd LIKE 'F31.2%' OR icd LIKE 'F31.5%' THEN 'psychoses'
    -- 31. Depression
    WHEN icd LIKE 'F20.4%' OR icd LIKE 'F31.3%' OR icd LIKE 'F31.4%' OR icd LIKE 'F31.5%' OR icd LIKE 'F32%' OR icd LIKE 'F33%' OR icd LIKE 'F34.1%' OR icd LIKE 'F41.2%' OR icd LIKE 'F43.2%' THEN 'depression'
    ELSE NULL
END
"""


def build_order_covariates() -> None:
    t0 = time.time()
    logger = setup_logger("mgb_covariates", "mgb_covariates.log")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    adapter = DatasetAdapter()
    logger.info(
        "Starting MGB Feature Engineering | dataset=%s | seed=%d",
        adapter.dataset_name,
        adapter.random_seed,
    )
    con = adapter.connect()
    adapter.register_all(con, standardized=True)

    # 1. Base deduplicated orders (353,603 unique order_id)
    logger.info("[1/7] Building base deduplicated order table (inpatient priority for multi-encounter orders)...")
    con.execute(
        """
        CREATE TEMP TABLE fe_orders AS
        SELECT
            order_id,
            MIN(patient_id) AS patient_id,
            MIN(CAST(order_time AS TIMESTAMP)) AS order_time,
            MIN(culture_site) AS culture_site,
            MAX(was_positive) AS was_positive,
            CASE WHEN COUNT(DISTINCT encounter_id) > 1 THEN 1 ELSE 0 END AS is_multi_encounter_order,
            CASE
                WHEN MAX(CASE WHEN ordering_mode IN ('Inpatient', 'Psych Inpatient', 'Surgery Admit') THEN 1 ELSE 0 END) = 1
                    THEN 'Inpatient'
                WHEN MAX(CASE WHEN ordering_mode IN ('Outpatient', 'Emergency', 'Urgent Care', 'ED Observation') THEN 1 ELSE 0 END) = 1
                    THEN 'Non_Inpatient_OP_ED_UC'
                ELSE 'Other_Obs_DaySurg'
            END AS setting_3grp,
            CASE
                WHEN MAX(CASE WHEN ordering_mode IN ('Inpatient', 'Psych Inpatient', 'Surgery Admit') THEN 1 ELSE 0 END) = 1
                    THEN 'Inpatient_or_Other'
                WHEN MAX(CASE WHEN ordering_mode IN ('Outpatient', 'Emergency', 'Urgent Care', 'ED Observation') THEN 1 ELSE 0 END) = 1
                    THEN 'Non_Inpatient_OP_ED_UC'
                ELSE 'Inpatient_or_Other'
            END AS setting_2grp,
            -- Fine ordering mode with inpatient priority
            CASE
                WHEN MAX(CASE WHEN ordering_mode = 'Inpatient' THEN 1 ELSE 0 END) = 1 THEN 'Inpatient'
                ELSE MIN(ordering_mode)
            END AS ordering_mode_fine
        FROM std_cohort
        GROUP BY order_id
        """
    )

    # 2. Demographics
    logger.info("[2/7] Aggregating demographics...")
    con.execute(
        """
        CREATE TEMP TABLE fe_demo AS
        SELECT
            order_id,
            COALESCE(MIN(age), 'MISSING') AS age_bin,
            COALESCE(MIN(gender), 'MISSING') AS gender
        FROM std_demographics
        GROUP BY order_id
        """
    )

    # 3. Quan (2005) ICD-10 Elixhauser Comorbidities (deduplicated from 29.75M rows)
    logger.info("[3/7] Computing deduplicated Quan (2005) 31-domain ICD-10 Elixhauser comorbidities...")
    con.execute(
        f"""
        CREATE TEMP TABLE fe_elix AS
        WITH uniq_icd AS (
            SELECT DISTINCT order_id, UPPER(TRIM(icd10)) AS icd
            FROM std_comorbidity
            WHERE icd10 IS NOT NULL
        ),
        mapped AS (
            SELECT DISTINCT order_id, ({QUAN_ELIXHAUSER_SQL}) AS elix_domain
            FROM uniq_icd
        )
        SELECT
            order_id,
            COUNT(DISTINCT elix_domain) AS elix_count,
            MAX(CASE WHEN elix_domain = 'chf' THEN 1 ELSE 0 END) AS elix_chf,
            MAX(CASE WHEN elix_domain = 'renal' THEN 1 ELSE 0 END) AS elix_renal,
            MAX(CASE WHEN elix_domain IN ('dm_uncomp', 'dm_comp') THEN 1 ELSE 0 END) AS elix_dm,
            MAX(CASE WHEN elix_domain IN ('solid_tumor', 'mets', 'lymphoma') THEN 1 ELSE 0 END) AS elix_cancer,
            MAX(CASE WHEN elix_domain = 'liver' THEN 1 ELSE 0 END) AS elix_liver,
            MAX(CASE WHEN elix_domain = 'cpd' THEN 1 ELSE 0 END) AS elix_cpd,
            MAX(CASE WHEN elix_domain IN ('htn_uncomp', 'htn_comp') THEN 1 ELSE 0 END) AS elix_htn,
            MAX(CASE WHEN elix_domain = 'coag' THEN 1 ELSE 0 END) AS elix_coag,
            MAX(CASE WHEN elix_domain = 'fluid_elec' THEN 1 ELSE 0 END) AS elix_fluid_elec
        FROM mapped
        WHERE elix_domain IS NOT NULL
        GROUP BY order_id
        """
    )

    # 4. Prior antibiotics strictly in [1, 90] days (same-class vs other-class per target drug)
    logger.info("[4/7] Extracting prior_abx exposure strictly in [1, 90] days...")
    con.execute(
        """
        CREATE TEMP TABLE fe_abx AS
        WITH abx90 AS (
            SELECT
                order_id,
                UPPER(TRIM(medication_name)) AS med_name
            FROM std_prior_abx
            WHERE TRY_CAST(days_to_culture AS DOUBLE) BETWEEN 1 AND 90
              AND medication_name IS NOT NULL
        ),
        tagged AS (
            SELECT
                order_id,
                CASE WHEN med_name IN ('CEFTRIAXONE','CEFTAZIDIME','CEFPODOXIME','CEFDINIR','CEFOTAXIME','CEFIXIME') THEN 1 ELSE 0 END AS is_3gc,
                CASE WHEN med_name IN ('CIPROFLOXACIN','LEVOFLOXACIN','MOXIFLOXACIN','OFLOXACIN') THEN 1 ELSE 0 END AS is_fq,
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

    # 5. Procedures [1, 90]d, Nursing Home, ADI, and 5-table max_lookback_days
    logger.info("[5/7] Aggregating procedures [1, 90]d, nursing home visits, ADI, and max_lookback_days...")
    con.execute(
        """
        CREATE TEMP TABLE fe_proc AS
        SELECT
            order_id,
            1 AS proc_90d_any,
            MAX(CASE WHEN procedure_description = 'mechvent' THEN 1 ELSE 0 END) AS proc_90d_mechvent,
            MAX(CASE WHEN procedure_description = 'cvc' THEN 1 ELSE 0 END) AS proc_90d_cvc,
            MAX(CASE WHEN procedure_description = 'dialysis' THEN 1 ELSE 0 END) AS proc_90d_dialysis,
            MAX(CASE WHEN procedure_description = 'urethral_catheter' THEN 1 ELSE 0 END) AS proc_90d_catheter,
            MAX(CASE WHEN procedure_description = 'surgical_procedure' THEN 1 ELSE 0 END) AS proc_90d_surgery,
            COUNT(DISTINCT CAST(TRY_CAST(days_to_culture AS DOUBLE) AS INTEGER)) AS proc_90d_cum_days
        FROM std_procedures
        WHERE TRY_CAST(days_to_culture AS DOUBLE) BETWEEN 1 AND 90
        GROUP BY order_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE fe_nh AS
        SELECT
            order_id,
            MAX(CASE WHEN TRY_CAST(nh_visit_flag AS DOUBLE) BETWEEN 0 AND 90 THEN 1 ELSE 0 END) AS nh_visit_90d,
            MAX(CASE WHEN TRY_CAST(nh_visit_flag AS DOUBLE) BETWEEN 0 AND 154 THEN 1 ELSE 0 END) AS nh_visit_154d
        FROM std_nursing_home
        GROUP BY order_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE fe_adi AS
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
        CREATE TEMP TABLE fe_lookback AS
        WITH abx_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_prior_abx WHERE days_to_culture IS NOT NULL GROUP BY 1),
             org_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_prior_org WHERE days_to_culture IS NOT NULL GROUP BY 1),
             prc_lb AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_procedures WHERE days_to_culture IS NOT NULL GROUP BY 1),
             pr_lb  AS (SELECT order_id, MAX(TRY_CAST(days_to_culture AS DOUBLE)) AS d FROM std_prior_resistance WHERE days_to_culture IS NOT NULL GROUP BY 1),
             pat_min AS (SELECT patient_id, MIN(order_time) AS min_ot FROM fe_orders WHERE order_time IS NOT NULL GROUP BY 1)
        SELECT
            o.order_id,
            GREATEST(
                COALESCE(a.d, 0.0),
                COALESCE(g.d, 0.0),
                COALESCE(p.d, 0.0),
                COALESCE(r.d, 0.0),
                GREATEST(0.0, COALESCE(CAST(DATE_DIFF('day', pm.min_ot, o.order_time) AS DOUBLE), 0.0))
            ) AS max_lookback_days
        FROM fe_orders o
        LEFT JOIN abx_lb a ON o.order_id = a.order_id
        LEFT JOIN org_lb g ON o.order_id = g.order_id
        LEFT JOIN prc_lb p ON o.order_id = p.order_id
        LEFT JOIN pr_lb  r ON o.order_id = r.order_id
        LEFT JOIN pat_min pm ON o.patient_id = pm.patient_id
        """
    )

    # 6. Labs (Period_Day = 14 ONLY, hgb / 1000 -> g/dL) & Vitals (Fahrenheit -> Celsius)
    logger.info("[6/7] Extracting Period_Day=14 labs (hgb/1000) and vitals (F->C) with P0.5-P99.5 Winsorization...")
    con.execute(
        """
        CREATE TEMP TABLE fe_labs_raw AS
        SELECT
            order_id,
            AVG(TRY_CAST(median_wbc AS DOUBLE)) AS lab_wbc,
            AVG(TRY_CAST(median_hgb AS DOUBLE)) / 1000.0 AS lab_hgb_gdl,
            AVG(TRY_CAST(median_plt AS DOUBLE)) AS lab_plt,
            AVG(TRY_CAST(median_na AS DOUBLE)) AS lab_na,
            AVG(TRY_CAST(median_cr AS DOUBLE)) AS lab_cr,
            AVG(TRY_CAST(median_bun AS DOUBLE)) AS lab_bun,
            AVG(TRY_CAST(median_lactate AS DOUBLE)) AS lab_lactate
        FROM std_labs
        WHERE TRY_CAST(period_day AS INTEGER) = 14
        GROUP BY order_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE fe_vitals_raw AS
        SELECT
            order_id,
            AVG(TRY_CAST(median_heartrate AS DOUBLE)) AS vit_hr,
            AVG(TRY_CAST(median_resprate AS DOUBLE)) AS vit_rr,
            (AVG(TRY_CAST(median_temp AS DOUBLE)) - 32.0) * 5.0 / 9.0 AS vit_temp_c,
            AVG(TRY_CAST(median_sysbp AS DOUBLE)) AS vit_sbp,
            AVG(TRY_CAST(median_diasbp AS DOUBLE)) AS vit_dbp
        FROM std_vitals
        GROUP BY order_id
        """
    )

    # 7. Join all into unified order-level dataframe, Winsorize continuous labs/vitals at P0.5-P99.5, save Parquet
    logger.info("[7/7] Joining all covariates, applying P0.5-P99.5 Winsorization, and writing Parquet cache...")
    df = con.execute(
        """
        SELECT
            o.order_id,
            o.patient_id,
            o.order_time,
            o.culture_site,
            o.was_positive,
            o.is_multi_encounter_order,
            o.setting_3grp,
            o.setting_2grp,
            o.ordering_mode_fine,
            COALESCE(d.age_bin, 'MISSING') AS age_bin,
            COALESCE(d.gender, 'MISSING') AS gender,
            COALESCE(e.elix_count, 0) AS elix_count,
            COALESCE(e.elix_chf, 0) AS elix_chf,
            COALESCE(e.elix_renal, 0) AS elix_renal,
            COALESCE(e.elix_dm, 0) AS elix_dm,
            COALESCE(e.elix_cancer, 0) AS elix_cancer,
            COALESCE(e.elix_liver, 0) AS elix_liver,
            COALESCE(e.elix_cpd, 0) AS elix_cpd,
            COALESCE(e.elix_htn, 0) AS elix_htn,
            COALESCE(e.elix_coag, 0) AS elix_coag,
            COALESCE(e.elix_fluid_elec, 0) AS elix_fluid_elec,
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
            COALESCE(p.proc_90d_cum_days, 0) AS proc_90d_cum_days,
            COALESCE(nh.nh_visit_90d, 0) AS nh_visit_90d,
            COALESCE(nh.nh_visit_154d, 0) AS nh_visit_154d,
            ad.adi_state_rank_mean,
            COALESCE(ad.adi_missing, 1) AS adi_missing,
            lb.max_lookback_days,
            CASE
                WHEN lb.max_lookback_days = 0 THEN '0d'
                WHEN lb.max_lookback_days BETWEEN 1 AND 179 THEN '1-179d'
                WHEN lb.max_lookback_days BETWEEN 180 AND 364 THEN '180-364d'
                WHEN lb.max_lookback_days BETWEEN 365 AND 729 THEN '365-729d'
                ELSE '>=730d'
            END AS lookback_bin,
            l.lab_wbc,
            l.lab_hgb_gdl,
            l.lab_plt,
            l.lab_na,
            l.lab_cr,
            l.lab_bun,
            l.lab_lactate,
            v.vit_hr,
            v.vit_rr,
            v.vit_temp_c,
            v.vit_sbp,
            v.vit_dbp
        FROM fe_orders o
        LEFT JOIN fe_demo d ON o.order_id = d.order_id
        LEFT JOIN fe_elix e ON o.order_id = e.order_id
        LEFT JOIN fe_abx a ON o.order_id = a.order_id
        LEFT JOIN fe_proc p ON o.order_id = p.order_id
        LEFT JOIN fe_nh nh ON o.order_id = nh.order_id
        LEFT JOIN fe_adi ad ON o.order_id = ad.order_id
        LEFT JOIN fe_lookback lb ON o.order_id = lb.order_id
        LEFT JOIN fe_labs_raw l ON o.order_id = l.order_id
        LEFT JOIN fe_vitals_raw v ON o.order_id = v.order_id
        """
    ).fetchdf()

    # Hard uniqueness assertion
    assert len(df) == 353603, f"Expected 353603 unique orders, got {len(df)}"
    assert df["order_id"].nunique() == len(df), "Duplicate order_id detected in fe table!"

    # Winsorize continuous labs & vitals at P0.5 - P99.5
    cont_lv_cols = [
        "lab_wbc", "lab_hgb_gdl", "lab_plt", "lab_na", "lab_cr", "lab_bun", "lab_lactate",
        "vit_hr", "vit_rr", "vit_temp_c", "vit_sbp", "vit_dbp",
    ]
    qc_rows: List[Tuple] = []
    for col in cont_lv_cols:
        s = df[col].dropna()
        p005, p995 = float(s.quantile(0.005)), float(s.quantile(0.995))
        raw_min, raw_max = float(s.min()), float(s.max())
        df[col] = df[col].clip(lower=p005, upper=p995)
        s_w = df[col].dropna()
        qc_rows.append(
            (
                col, "continuous_winsorized", len(df), int(df[col].isna().sum()),
                round(100.0 * df[col].isna().mean(), 2),
                round(raw_min, 3), round(raw_max, 3),
                round(p005, 3), round(float(s_w.median()), 3), round(p995, 3),
                round(float(s_w.mean()), 3),
            )
        )

    # Also log summary QC for key binary/numeric covariates (zero IDs!)
    binary_or_num_qc = [
        "was_positive", "is_multi_encounter_order",
        "elix_count", "elix_chf", "elix_renal", "elix_dm", "elix_cancer", "elix_liver", "elix_cpd", "elix_htn",
        "abx_90d_any", "abx_90d_3gc", "abx_90d_fq", "abx_90d_tzp",
        "proc_90d_any", "proc_90d_mechvent", "proc_90d_cvc", "proc_90d_dialysis", "proc_90d_catheter", "proc_90d_surgery",
        "nh_visit_90d", "nh_visit_154d", "adi_state_rank_mean", "adi_missing", "max_lookback_days",
    ]
    for col in binary_or_num_qc:
        s = df[col].dropna()
        qc_rows.append(
            (
                col, "covariate", len(df), int(df[col].isna().sum()),
                round(100.0 * df[col].isna().mean(), 2),
                round(float(s.min()), 3), round(float(s.max()), 3),
                round(float(s.quantile(0.25)), 3), round(float(s.median()), 3), round(float(s.quantile(0.75)), 3),
                round(float(s.mean()), 4),
            )
        )

    parquet_path = CACHE_DIR / "order_covariates.parquet"
    df.to_parquet(parquet_path, index=False)
    logger.info("  Wrote local Parquet cache: %s (%.1f MB, %d rows, %d cols)",
                parquet_path.name, parquet_path.stat().st_size / (1024 * 1024), len(df), df.shape[1])

    write_summary_csv(
        TABLES_DIR / "t0_covariate_qc_summary.csv",
        [
            "feature", "feature_type", "n_orders", "n_missing", "missing_pct",
            "min_raw", "max_raw", "p005_or_p25", "median", "p995_or_p75", "mean_or_prevalence",
        ],
        qc_rows,
    )

    con.close()
    logger.info("MGB Feature Engineering completed in %.1f seconds.", time.time() - t0)


if __name__ == "__main__":
    build_order_covariates()
