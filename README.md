# Resistance history and prediction of non-susceptibility

Four US systems, four antibiotics and two paired comparisons. We report 16 models. The historical workflow also creates four archive-only models. Neither prior nor current organism identity enters the prediction models. External evaluation precedes local recalibration. The subgroup with a susceptible latest result in Table S8 uses existing frozen fixed-window scores.

## Data and environment

Obtain access to each dataset under its own terms. Keep source files read-only. Use Python 3.12.10 and install the packages in `requirements.txt` in a clean environment. Run the workflow in a private working copy on a machine authorized to process the data.

| Source | Role | Directory override | Default under data/ |
|---|---|---|---|
| [ARMD-MGB v2.0.0](https://doi.org/10.13026/1smb-ts67) | Development and patient-grouped cross-validation | ARMD_MGB_DIR | armd_mgb_v2 |
| [ARMD-UTSW](https://doi.org/10.5061/dryad.0rxwdbsd5) | External evaluation | ARMD_UTSW_DIR | armd_utsw |
| [ARMD-Stanford](https://doi.org/10.5061/dryad.jq2bvq8kp) | External evaluation | ARMD_STANFORD_DIR | armd_stanford |
| [ARMD-ECUH](https://doi.org/10.5061/dryad.7sqv9s55x) | External evaluation | ARMD_ECUH_DIR | armd_ecuh |

Each override points to the directory containing the CSV files named in `config/datasets.yaml`. Retain the source headers and filenames. DuckDB sessions use UTC. The reference run used one BLAS thread and the DuckDB thread settings in the scripts.

## Run in order from the repository root

```sh
python -m pip install -r requirements.txt
python scripts/01_build_mgb_covariates.py
python scripts/02_build_utsw_covariates.py
python scripts/03_build_stanford_ecuh_covariates.py --site ecuh
python scripts/03_build_stanford_ecuh_covariates.py --site stanford
python scripts/04_build_deterministic_4site_cohorts.py
python scripts/05_train_frozen_models_and_recalibration.py
python scripts/06_sensitivities_dca_2x2_and_epi.py
python scripts/08_g5.py outputs/analysis
python scripts/09_g5_figures.py
python scripts/11_ecuh_day_sensitivity.py
python scripts/10_supplement.py
```

Keep the working directories private. Use a fresh copy for each run. Analysis outputs are under outputs/analysis/. Intermediate table identifiers describe analysis steps. Use the display map below to locate the published results. Script 09 imports 07. Run script 11 before script 10. It reads the ECUH source files and uses the local fits from script 05 to check a calendar-day alternative. Script 10 reads only aggregate tables and finished figures and builds the supplementary Word document. It uses python-docx 1.2.0. Word pagination can vary by installation.

## Current display map

| Publication | Input under outputs/analysis/tables or source |
|---|---|
| Table 1 and Tables S1–S3 | Variable alignment, cohort flow, test coding and composition (s0, s0f, s0b, s0g). Table S1 includes fixed descriptions of this release and checks the source summaries. |
| Table 2, Table S4 and Figure 2 | table_main_zerorefit_pathB.csv and table_main_zerorefit_strong.csv |
| Table 3, Table S5 and Figure 3 | Original scores, table_s1b_recalibration.csv and table_aux_cal_bins.csv |
| Figure 1 | table_aux_mgb_rcs_curves.csv (MGB with at least 1,095 days of history) |
| Table S6 and Figure S2 | table_aux_epi_and_g1g5.csv and table_s2b_g1g5_recency_overlap.csv |
| Table S7 | Lag, strict resistance, calendar restrictions, predictor omissions and ECUH day definitions (s4a, s4b, s10, s3b, ecuh_day_sensitivity.csv) |
| Table S8 | Table_S8.csv from script 08 with 10,000 patient-level resamples |
| Table S9 | table_s7b_model_parameters.csv and script 05 |
| Figure S1 | table_s0f_cohort_flow.csv |

Script 09 writes five figures in PNG, SVG and PDF under outputs/figures_g5. Script 10 creates outputs/Supplementary_Material_G5.docx. Study dates, data availability descriptions and interpretation of the sensitivity analyses refer to this study snapshot. Review all descriptive text before using another release. The analysis also retains earlier sensitivity and threshold outputs for audit. Those files are not additional submission exhibits.

## Statistical checks

For the primary and fixed-window comparisons, script 05 draws 10,000 patient-clustered bootstrap samples per drug and system, both before and after each local update. The paired models share all draws. Each sampled patient's multiplicity weights every order from that patient. AUROC uses the weighted Mann–Whitney statistic with half credit for ties. Percentile intervals hold the evaluated predictions fixed. The two-sided tail estimate is twice the smaller tail count plus the add-one correction, computed as `min(1, 2*(min(k_le_0, k_ge_0)+1)/(B+1))`. Holm adjustment uses unrounded values within each family of 12 external pairs, separately by metric, comparison and calibration stage.

The lag and strict-resistance intervals in Table S7A use 1,000 patient-level draws. The calendar-period and predictor-omission summaries are descriptive point estimates. The post hoc G5 comparisons in Table S8 use 10,000 draws for pointwise intervals without Holm adjustment. MGB predictions are out of fold. Applying full-development fits to their own training orders cannot recover these estimates.

The primary analysis keeps the supplied ECUH resistance offsets, rounds reconstructed intervals to the nearest elapsed day, and applies a one-day tolerance when ordering intervening tests relative to curated resistance. Script 11 recomputes ECUH features using calendar days with no tolerance, leaving other systems and the MGB fits unchanged. It recalculates external Holm adjustments by substituting the four alternative ECUH results for the original ones. The G5 subset in this check is descriptive. Only load trusted local fits. Hash matching checks integrity but does not establish provenance.

Script 01 also prepares several MGB variables for data checks. Elixhauser measures, laboratory values and vital signs do not enter the reported models.

## Frozen models and access

The primary pair uses M_Recent_Plus_Process and M2_Full. The fixed-window pair uses M_Strong_Recent_FixedWin and M_Strong_Full. The file map in models/MODEL_MAP.md links the 16 reported fits and four additional archive-only fits to models/sha256_manifest.txt. The archive-only fits are used by earlier comparisons in scripts 05 and 06. Check SHA-256 before loading any trusted original model. Import model_transformers from scripts/ when loading objects. Original model access is governed by the data agreements.

Script 05 writes a manifest for local fits. Keep the supplied model filenames when using the frozen files. The checksums cover the original serialized objects, including their training metadata. The primary comparator has no spline. Retrained objects omit a legacy metadata field and can have different hashes. Compare the study counts, fitted parameters, predictions and reported metrics when retraining. Do not commit caches, patient-level data, parameter exports, model files or readouts from the restricted workflow.

## License

The MIT license in `LICENSE` applies only to the source code. Access to data and use or sharing of derived artifacts remain subject to the relevant agreements. No rights to patient records, fitted models or parameter files are granted here.
