"""Fit drug-specific models at MGB and evaluate frozen pipelines at external sites.

Compute paired metrics and patient-grouped recalibration estimates.
Retain full precision for P values through Holm adjustment."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from adapter import setup_logger, write_summary_csv
from model_transformers import HarrellRCS

cohort_spec = importlib.util.spec_from_file_location("cohort_tools", PROJECT_ROOT / "scripts" / "04_build_deterministic_4site_cohorts.py")
cohort_tools = importlib.util.module_from_spec(cohort_spec)
cohort_spec.loader.exec_module(cohort_tools)
rhu = cohort_tools.rhu

OUT_ROOT = PROJECT_ROOT / "outputs" / "analysis"
COHORT_DIR = OUT_ROOT / "cohorts"
MODEL_DIR = OUT_ROOT / "frozen_models"
PRED_DIR = OUT_ROOT / "preds"
TABLE_DIR = OUT_ROOT / "tables"

CORE_DRUGS = ["ceftriaxone", "ciprofloxacin", "levofloxacin", "piperacillin_tazobactam"]
DRUG_ABX_MAP = {
    "ceftriaxone": ("abx_90d_3gc", "abx_90d_non_3gc"),
    "ciprofloxacin": ("abx_90d_fq", "abx_90d_non_fq"),
    "levofloxacin": ("abx_90d_fq", "abx_90d_non_fq"),
    "piperacillin_tazobactam": ("abx_90d_tzp", "abx_90d_non_tzp"),
}
SITES = [
    ("mgb", "MGB (MA, Internal CV)"),
    ("utsw", "UTSW (TX, External)"),
    ("stanford", "Stanford (CA, External)"),
    ("ecuh", "ECUH (NC, Rural External)"),
]
MODELS_ALL = (
    "M1_History_Plus_Process",
    "M_Recent_Plus_Process",
    "M2_Full",
    "M_Strong_Recent_FixedWin",
    "M_Strong_Full",
)


def prepare_frame(df: pd.DataFrame, nh_col: str = "nh_visit_90d") -> pd.DataFrame:
    w = df.copy()
    w["nh_use"] = w[nh_col].fillna(0).astype(float)
    w["log_days_last_R"] = np.log1p(np.clip(w["days_since_last_R"].astype(float), 0.0, None))
    w["log_n_prior_R"] = np.log1p(np.clip(w["n_prior_R"].astype(float), 0.0, None))
    w["has_any_intervening_culture"] = w["has_any_intervening_culture"].fillna(0).astype(float)
    w["log_n_any"] = np.log1p(np.clip(w["n_intervening_any_cultures"].fillna(0).astype(float), 0.0, None))
    w["log_days_any_cond"] = w["has_any_intervening_culture"] * np.log1p(
        np.clip(w["days_since_last_any_culture"].fillna(0).astype(float), 0.0, None)
    )
    w["has_intervening_same_drug_AST"] = w["has_intervening_same_drug_AST"].fillna(0).astype(float)
    w["log_n_ast"] = np.log1p(np.clip(w["n_intervening_same_drug_AST"].fillna(0).astype(float), 0.0, None))
    w["log_days_ast_cond"] = w["has_intervening_same_drug_AST"] * np.log1p(
        np.clip(w["days_since_last_same_drug_AST"].fillna(0).astype(float), 0.0, None)
    )

    # Strictly uniform-unit cohort-only fixed-window testing intensity (S/I/R identical)
    w["fw_has_any"] = w["fw_has_any_cohort_15_730"].fillna(0).astype(float)
    w["fw_log_n_any"] = np.log1p(np.clip(w["fw_n_any_cultures_15_730"].fillna(0).astype(float), 0.0, None))
    w["fw_log_days_any_cond"] = w["fw_has_any"] * np.log1p(
        np.clip(w["fw_days_since_last_any_culture"].fillna(0).astype(float), 0.0, None)
    )
    w["fw_has_ast"] = w["fw_has_ast_cohort_15_730"].fillna(0).astype(float)
    w["fw_log_n_ast"] = np.log1p(np.clip(w["fw_n_same_drug_ast_15_730"].fillna(0).astype(float), 0.0, None))
    w["fw_log_days_latest_ast"] = np.log1p(np.clip(w["fw_days_since_last_qualified_ast"].astype(float), 0.0, None))

    # Earlier-day-offset prior resistance (linear log terms)
    w["has_older_R"] = w["has_older_R_before_latest_AST"].fillna(0).astype(float)
    w["log_n_older_R"] = np.log1p(np.clip(w["n_older_R_days_before_latest_AST"].fillna(0).astype(float), 0.0, None))
    w["log_days_older_R_cond"] = w["has_older_R"] * np.log1p(
        np.clip(w["days_since_most_recent_older_R"].fillna(0).astype(float), 0.0, None)
    )

    for c in ["age_bin", "setting_2grp", "culture_site", "lookback_bin", "latest_same_drug_AST_label", "gender"]:
        if c in w.columns:
            w[c] = w[c].astype(str)
    return w


def build_pipeline(
    drug: str,
    mode: str,
    include_gender: bool = False,
    include_adi: bool = True,
    seed: int = 42,
) -> Tuple[Pipeline, List[str]]:
    same_abx, other_abx = DRUG_ABX_MAP[drug]
    pre_num = [
        same_abx, other_abx,
        "proc_90d_any", "proc_90d_mechvent", "proc_90d_cvc", "proc_90d_dialysis", "proc_90d_surgery",
        "nh_use",
    ] + (["adi_state_rank_mean", "adi_missing"] if include_adi else [])
    pre_cat = ["age_bin", "setting_2grp", "culture_site", "lookback_bin"] + (["gender"] if include_gender else [])

    tfs = [
        ("pre_num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), pre_num),
        ("pre_cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), pre_cat),
    ]
    used = list(pre_num) + list(pre_cat)

    if mode in ("M1_History_Plus_Process", "M_Recent_Plus_Process", "M2_Full"):
        p_full = [
            "log_n_any", "log_days_any_cond", "has_any_intervening_culture",
            "log_n_ast", "log_days_ast_cond", "has_intervening_same_drug_AST",
        ]
        tfs.append(("p_full", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), p_full))
        used += p_full
        if mode in ("M1_History_Plus_Process", "M2_Full"):
            tfs.append(("rcs_last_r", Pipeline([("imp", SimpleImputer(strategy="median")), ("rcs", HarrellRCS(df=3)), ("sc", StandardScaler())]), ["log_days_last_R"]))
            tfs.append(("n_prior_r", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["log_n_prior_R"]))
            used += ["log_days_last_R", "log_n_prior_R"]
        if mode in ("M_Recent_Plus_Process", "M2_Full"):
            tfs.append(("latest_ast_lbl", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), ["latest_same_drug_AST_label"]))
            used += ["latest_same_drug_AST_label"]
    elif mode in ("M_Strong_Recent_FixedWin", "M_Strong_Full"):
        fw_cols = ["fw_has_any", "fw_log_n_any", "fw_log_days_any_cond", "fw_has_ast", "fw_log_n_ast"]
        tfs.append(("fw_proc", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), fw_cols))
        tfs.append(("latest_ast_lbl", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), ["latest_same_drug_AST_label"]))
        tfs.append(("rcs_latest_ast", Pipeline([("imp", SimpleImputer(strategy="median")), ("rcs", HarrellRCS(df=3)), ("sc", StandardScaler())]), ["fw_log_days_latest_ast"]))
        used += fw_cols + ["latest_same_drug_AST_label", "fw_log_days_latest_ast"]
        if mode == "M_Strong_Full":
            older_cols = ["has_older_R", "log_n_older_R", "log_days_older_R_cond"]
            tfs.append(("older_r", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), older_cols))
            used += older_cols
    else:
        raise ValueError(f"Unknown mode: {mode}")

    pipe = Pipeline([
        ("prep", ColumnTransformer(tfs, remainder="drop")),
        ("clf", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=seed)),
    ])
    return pipe, used


def assert_zero_unknown_ohe(pipe: Pipeline, X: pd.DataFrame, ctx: str) -> None:
    prep = pipe.named_steps["prep"]
    for name, trans, cols in prep.transformers_:
        if isinstance(trans, OneHotEncoder):
            for c, cats in zip(cols, trans.categories_):
                unk = set(X[c].astype(str).unique()) - set(map(str, cats))
                assert len(unk) == 0, f"[{ctx}] Unknown OHE category in {name}.{c}: {unk}"


def extract_model_parameters(drug: str, mode: str, pipe: Pipeline) -> List[Tuple]:
    """Extract full intercept, standardized L2 coefficients, and 4-knot RCS knot locations (TRIPOD+AI Item 22)."""
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    rows: List[Tuple] = [(drug, mode, "Intercept", "intercept", rhu(float(clf.intercept_[0]), 5), "")]

    # Collect feature names and knot metadata manually across transformers
    feat_names: List[Tuple[str, str, str]] = []
    for tname, trans, cols in prep.transformers_:
        if tname == "remainder":
            continue
        if isinstance(trans, OneHotEncoder):
            for c, cats in zip(cols, trans.categories_):
                # drop='first' drops cats[0]
                for cat in cats[1:]:
                    feat_names.append((tname, f"{c}={cat} (ref={cats[0]})", ""))
        elif isinstance(trans, Pipeline):
            if "rcs" in trans.named_steps:
                rcs_obj = trans.named_steps["rcs"]
                knots_log = [float(k) for k in rcs_obj.knots_]
                knots_days = [rhu(np.expm1(k), 1) for k in knots_log]
                kn_note = f"4-knot log1p(d)={[rhu(k,3) for k in knots_log]}; days={knots_days}"
                for k_i in range(rcs_obj.df):
                    feat_names.append((tname, f"{cols[0]}_rcs_basis_{k_i+1}", kn_note if k_i == 0 else ""))
            else:
                for c in cols:
                    feat_names.append((tname, c, "standardized (z-score)"))
        else:
            for c in cols:
                feat_names.append((tname, c, ""))

    coefs = clf.coef_[0]
    assert len(feat_names) == len(coefs), f"Param count mismatch {drug}/{mode}: {len(feat_names)} vs {len(coefs)}"
    for (blk, fn, note), cv in zip(feat_names, coefs):
        rows.append((drug, mode, blk, fn, rhu(float(cv), 5), note))
    return rows


def compute_calibration_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    lp = logit(p_c)

    def neg_ll_int(a: float) -> float:
        pr = np.clip(expit(a + lp), 1e-12, 1.0 - 1e-12)
        return -float(np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr)))

    citl = float(minimize_scalar(neg_ll_int, bounds=(-10.0, 10.0), method="bounded").x)
    lr = LogisticRegression(C=1e9, max_iter=500, solver="lbfgs")
    lr.fit(lp.reshape(-1, 1), y)
    slope = float(lr.coef_[0, 0])

    q = pd.qcut(pd.Series(p_c).rank(method="first"), q=n_bins, labels=False)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        m = (q == b).to_numpy()
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(float(y[m].mean()) - float(p_c[m].mean()))
    return {"citl": citl, "slope": slope, "ece": float(ece)}


def compute_decile_bins(y: np.ndarray, p: np.ndarray, site_lbl: str, drug: str, stage: str) -> List[Tuple]:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    q = pd.qcut(pd.Series(p_c).rank(method="first"), q=10, labels=False)
    rows = []
    for b in range(10):
        m = (q == b).to_numpy()
        rows.append((site_lbl, drug, stage, b + 1, int(m.sum()), float(p_c[m].mean()), float(y[m].mean())))
    return rows


def cluster_bootstrap_paired_and_abs(
    y: np.ndarray, p_base: np.ndarray, p_full: np.ndarray, pids: np.ndarray,
    B: int = 1000, seed: int = 42, compute_cal_boot: bool = True,
) -> Dict[str, float]:
    y = np.asarray(y, dtype=int)
    p_base = np.asarray(p_base, dtype=float)
    p_full = np.asarray(p_full, dtype=float)
    pids = np.asarray(pids)

    auc_b0 = float(roc_auc_score(y, p_base))
    auc_f0 = float(roc_auc_score(y, p_full))
    br_b0 = float(brier_score_loss(y, p_base))
    br_f0 = float(brier_score_loss(y, p_full))
    cal0 = compute_calibration_metrics(y, p_full)
    d_auc0, d_br0 = auc_f0 - auc_b0, br_f0 - br_b0

    # Each draw samples patients in sorted order. Use their multiplicities as
    # weights for all their orders, with the same weights for both models.
    patients, index = np.unique(pids, return_inverse=True)
    G = len(patients)
    rng = np.random.default_rng(seed)
    pos = index[y == 1]
    neg = index[y == 0]

    def auc_plan(score):
        # Weighted Mann-Whitney statistic, giving half credit to ties.
        order = np.argsort(score[y == 0])
        sorted_neg = score[y == 0][order]
        return (neg[order], np.searchsorted(sorted_neg, score[y == 1], side="left"),
                np.searchsorted(sorted_neg, score[y == 1], side="right"))

    def auc(plan, weights, wp, denominator):
        sorted_index, left, right = plan
        cum = np.zeros((len(weights), len(neg)+1), dtype=np.int64)
        np.cumsum(weights[:, sorted_index], axis=1, out=cum[:, 1:])
        return ((cum[:, left]+cum[:, right])*wp).sum(axis=1)/(2*denominator)

    plans = [auc_plan(p) for p in (p_base, p_full)]
    loss = np.stack([np.bincount(index, weights=(p-y)**2) for p in (p_base,p_full)])
    counts = np.bincount(index)
    lp = logit(np.clip(p_full, 1e-6, 1.0 - 1e-6))
    boot_auc_b, boot_auc_f, boot_br_b, boot_br_f = np.empty((4, B))
    boot_citl, boot_slope = np.full(B, cal0["citl"]), np.full(B, cal0["slope"])
    for start in range(0, B, 64):
        m = min(64, B-start)
        sl = slice(start, start+m)
        ids = rng.integers(0, G, size=(m,G)) + G*np.arange(m)[:, None]
        weights = np.bincount(ids.ravel(), minlength=m*G).reshape(m,G)
        wp = weights[:, pos]
        n = weights @ counts
        npos = wp.sum(axis=1)
        denom = npos*(n-npos)
        if (denom == 0).any():
            raise ValueError("Single-class bootstrap draw: AUROC undefined")
        boot_auc_b[sl], boot_auc_f[sl] = (auc(plan,weights,wp,denom) for plan in plans)
        boot_br_b[sl], boot_br_f[sl] = (weights @ loss.T).T/n
        if not compute_cal_boot:
            continue

        # Newton updates for the calibration slope and the offset-only intercept.
        w = weights[:, index].astype(float)
        b0, b1 = boot_citl[sl].copy(), boot_slope[sl]
        for _ in range(10):
            pr = expit(b0[:,None] + b1[:,None]*lp)
            v = w*pr*(1-pr)
            residual = w*(y-pr)
            g0, g1 = residual.sum(axis=1), residual @ lp
            h00, h01, h11 = v.sum(axis=1), v @ lp, v @ (lp*lp)
            det = h00*h11-h01*h01
            if (det < 1e-12).any():
                raise ArithmeticError("Singular calibration bootstrap fit")
            db0, db1 = (h11*g0-h01*g1)/det, (h00*g1-h01*g0)/det
            b0 += db0
            b1 += db1
            if max(abs(db0).max(), abs(db1).max()) < 1e-6:
                break
        a = boot_citl[sl]
        for _ in range(8):
            pr = expit(a[:,None]+lp)
            step = (w*(y-pr)).sum(axis=1)/(w*pr*(1-pr)).sum(axis=1)
            a += step
            if abs(step).max() < 1e-6:
                break
    boot_d_auc = boot_auc_f - boot_auc_b
    boot_d_br = boot_br_f - boot_br_b
    if not all(np.isfinite(x).all() for x in (boot_d_auc,boot_d_br,boot_slope,boot_citl)):
        raise ArithmeticError("Nonfinite bootstrap statistic")

    def p_two_sided(arr: np.ndarray) -> float:
        return float(min(1.0, 2.0 * (min(int(np.sum(arr >= 0.0)), int(np.sum(arr <= 0.0))) + 1) / (B + 1)))

    return {
        "base_auroc": auc_b0, "base_auroc_lo": float(np.percentile(boot_auc_b, 2.5)), "base_auroc_hi": float(np.percentile(boot_auc_b, 97.5)),
        "full_auroc": auc_f0, "full_auroc_lo": float(np.percentile(boot_auc_f, 2.5)), "full_auroc_hi": float(np.percentile(boot_auc_f, 97.5)),
        "full_brier": br_f0, "full_brier_lo": float(np.percentile(boot_br_f, 2.5)), "full_brier_hi": float(np.percentile(boot_br_f, 97.5)),
        "dAUROC": d_auc0, "dAUROC_lo": float(np.percentile(boot_d_auc, 2.5)), "dAUROC_hi": float(np.percentile(boot_d_auc, 97.5)), "dAUROC_p": p_two_sided(boot_d_auc),
        "dBrier": d_br0, "dBrier_lo": float(np.percentile(boot_d_br, 2.5)), "dBrier_hi": float(np.percentile(boot_d_br, 97.5)), "dBrier_p": p_two_sided(boot_d_br),
        "citl": cal0["citl"], "citl_lo": float(np.percentile(boot_citl, 2.5)), "citl_hi": float(np.percentile(boot_citl, 97.5)),
        "slope": cal0["slope"], "slope_lo": float(np.percentile(boot_slope, 2.5)), "slope_hi": float(np.percentile(boot_slope, 97.5)),
        "ece": cal0["ece"],
    }


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, float(pvals[idx]) * (m - rank)))
        adj[idx] = running_max
    return [float(x) for x in adj]


def local_tripod_recal_cv(y: np.ndarray, p_frozen: np.ndarray, pids: np.ndarray, step: int, seed: int = 42) -> np.ndarray:
    lp = logit(np.clip(p_frozen, 1e-6, 1.0 - 1e-6))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros_like(p_frozen, dtype=float)
    for tr_i, va_i in cv.split(lp.reshape(-1, 1), y, groups=pids):
        if step == 1:
            def nll(a: float) -> float:
                pr = np.clip(expit(a + lp[tr_i]), 1e-12, 1.0 - 1e-12)
                return -float(np.sum(y[tr_i] * np.log(pr) + (1 - y[tr_i]) * np.log(1 - pr)))
            a_hat = float(minimize_scalar(nll, bounds=(-10.0, 10.0), method="bounded").x)
            oof[va_i] = expit(a_hat + lp[va_i])
        else:
            lr = LogisticRegression(C=1e9, max_iter=500, solver="lbfgs")
            lr.fit(lp[tr_i].reshape(-1, 1), y[tr_i])
            oof[va_i] = lr.predict_proba(lp[va_i].reshape(-1, 1))[:, 1]
    return oof


def main() -> None:
    t0 = time.time()
    logger = setup_logger("models", "models.log")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Train & persist 20 frozen models (16 reported, 4 archive-only) on MGB + OOF CV + full parameter table
    logger.info("=== [1/4] Training 20 Gender-Free Frozen Models + Full Parameter Manifest ===")
    frozen_models: Dict[Tuple[str, str], Tuple[Pipeline, List[str]]] = {}
    mgb_oof_preds: Dict[str, Dict[str, np.ndarray]] = {}
    manifest: List[Dict] = []
    param_rows: List[Tuple] = []
    s3_rows: List[Tuple] = []

    for d_idx, drug in enumerate(CORE_DRUGS):
        df_m = pd.read_parquet(COHORT_DIR / f"mgb_{drug}_det15.parquet")
        sub_m = df_m[df_m["defA_group"].notna()].reset_index(drop=True)
        work_m = prepare_frame(sub_m)
        y_m = work_m["is_RI"].to_numpy(dtype=int)
        pids_m = work_m["patient_id"].to_numpy()

        mgb_oof_preds[drug] = {}
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        folds = list(cv.split(work_m, y_m, groups=pids_m))

        for mode in MODELS_ALL:
            oof = np.zeros(len(work_m), dtype=float)
            for tr_i, va_i in folds:
                p_cv, cols = build_pipeline(drug, mode, include_gender=False, include_adi=True, seed=42)
                p_cv.fit(work_m.iloc[tr_i][cols], y_m[tr_i])
                oof[va_i] = p_cv.predict_proba(work_m.iloc[va_i][cols])[:, 1]
            mgb_oof_preds[drug][mode] = oof

            p_full, cols = build_pipeline(drug, mode, include_gender=False, include_adi=True, seed=42)
            p_full.fit(work_m[cols], y_m)
            frozen_models[(drug, mode)] = (p_full, cols)

            if mode in ("M2_Full", "M_Strong_Full"):
                param_rows.extend(extract_model_parameters(drug, mode, p_full))

            mp = MODEL_DIR / f"{drug}_{mode}.joblib"
            joblib.dump({
                "drug": drug, "mode": mode,
                "contains_gender": False, "feature_cols": cols, "pipeline": p_full,
                "n_train_orders": int(len(work_m)), "n_train_patients": int(work_m["patient_id"].nunique()),
            }, mp)
            sha = hashlib.sha256(mp.read_bytes()).hexdigest()
            manifest.append({
                "drug": drug, "mode": mode, "file": mp.name, "sha256": sha, "size_bytes": mp.stat().st_size,
                "n_train_orders": int(len(work_m)), "n_train_patients": int(work_m["patient_id"].nunique()),
                "ohe_drop": "first", "rcs_knots": 0 if mode=="M_Recent_Plus_Process" else 4, "rcs_df": 0 if mode=="M_Recent_Plus_Process" else 3, "contains_gender": False, "feature_cols": cols,
            })

        # Clean same-encoding MGB gender ablation (Table S3)
        oof_m2_g, oof_mr_g = np.zeros(len(work_m)), np.zeros(len(work_m))
        for tr_i, va_i in folds:
            p2g, c2g = build_pipeline(drug, "M2_Full", include_gender=True, seed=42)
            p2g.fit(work_m.iloc[tr_i][c2g], y_m[tr_i])
            oof_m2_g[va_i] = p2g.predict_proba(work_m.iloc[va_i][c2g])[:, 1]
            prg, crg = build_pipeline(drug, "M_Recent_Plus_Process", include_gender=True, seed=42)
            prg.fit(work_m.iloc[tr_i][crg], y_m[tr_i])
            oof_mr_g[va_i] = prg.predict_proba(work_m.iloc[va_i][crg])[:, 1]
        r_g = cluster_bootstrap_paired_and_abs(y_m, oof_mr_g, oof_m2_g, pids_m, B=1000, seed=500 + d_idx, compute_cal_boot=False)
        r_ng = cluster_bootstrap_paired_and_abs(y_m, mgb_oof_preds[drug]["M_Recent_Plus_Process"], mgb_oof_preds[drug]["M2_Full"], pids_m, B=1000, seed=500 + d_idx, compute_cal_boot=False)
        s3_rows.append((
            drug, "MGB (MA, Internal CV)", int(work_m["patient_id"].nunique()), int(len(work_m)),
            rhu(r_g["full_auroc"], 4), rhu(r_ng["full_auroc"], 4), rhu(r_ng["full_auroc"] - r_g["full_auroc"], 4),
            rhu(r_g["dAUROC"], 4), rhu(r_g["dAUROC_p"], 4), rhu(r_ng["dAUROC"], 4), rhu(r_ng["dAUROC_p"], 4),
            rhu(r_g["dBrier"], 4), rhu(r_ng["dBrier"], 4),
        ))

    (MODEL_DIR / "frozen_models_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_summary_csv(
        TABLE_DIR / "table_s7b_model_parameters.csv",
        ["antibiotic", "model_specification", "feature_block", "parameter_name", "l2_coefficient", "knot_or_scaling_note"],
        param_rows,
    )

    # 2. Evaluate all 4 health systems (Zero-Refit Path B, Path A, Uniform Fixed-Window + Step 1 & Step 2 Recalibration for BOTH!)
    logger.info("=== [2/4] Evaluating 4 Systems (Zero-Refit + Step 1/2 Recalibration for Path B & Uniform Strong) ===")
    pathB_rows, strong_rows, pathA_rows, recal_rows, cal_bin_rows = [], [], [], [], []

    primary_auc = {}  # Retain full precision for paired changes in Table S7B.
    for s_idx, (site_key, site_lbl) in enumerate(SITES):
        logger.info("  Scoring %s ...", site_lbl)
        for d_idx, drug in enumerate(CORE_DRUGS):
            df_s = pd.read_parquet(COHORT_DIR / f"{site_key}_{drug}_det15.parquet")
            sub = df_s[df_s["defA_group"].notna()].reset_index(drop=True)
            work = prepare_frame(sub)
            y = work["is_RI"].to_numpy(dtype=int)
            pids = work["patient_id"].to_numpy()
            n_pat, n_ord, n_ev, ev_rate = int(work["patient_id"].nunique()), int(len(work)), int(y.sum()), rhu(100.0 * float(y.mean()), 2)
            pct_older = rhu(100.0 * float(work["has_older_R_before_latest_AST"].mean()), 2)

            preds: Dict[str, np.ndarray] = {}
            for mode in MODELS_ALL:
                if site_key == "mgb":
                    preds[mode] = mgb_oof_preds[drug][mode]
                else:
                    pipe, cols = frozen_models[(drug, mode)]
                    assert_zero_unknown_ohe(pipe, work[cols], f"{site_key}/{drug}/{mode}")
                    preds[mode] = pipe.predict_proba(work[cols])[:, 1]

            bseed = 1000 + s_idx * 100 + d_idx
            rb = cluster_bootstrap_paired_and_abs(y, preds["M_Recent_Plus_Process"], preds["M2_Full"], pids, B=10_000, seed=bseed, compute_cal_boot=True)
            ra = cluster_bootstrap_paired_and_abs(y, preds["M1_History_Plus_Process"], preds["M2_Full"], pids, B=1000, seed=bseed, compute_cal_boot=False)
            rs = cluster_bootstrap_paired_and_abs(y, preds["M_Strong_Recent_FixedWin"], preds["M_Strong_Full"], pids, B=10_000, seed=bseed, compute_cal_boot=False)

            primary_auc[site_key, drug] = rb["full_auroc"]
            pathB_rows.append((
                drug, site_lbl, site_key, n_pat, n_ord, n_ev, ev_rate,
                rhu(rb["base_auroc"], 4), rhu(rb["base_auroc_lo"], 4), rhu(rb["base_auroc_hi"], 4),
                rhu(rb["full_auroc"], 4), rhu(rb["full_auroc_lo"], 4), rhu(rb["full_auroc_hi"], 4),
                rhu(rb["full_brier"], 4), rhu(rb["full_brier_lo"], 4), rhu(rb["full_brier_hi"], 4),
                rhu(rb["dAUROC"], 4), rhu(rb["dAUROC_lo"], 4), rhu(rb["dAUROC_hi"], 4), rb["dAUROC_p"],
                rhu(rb["dBrier"], 4), rhu(rb["dBrier_lo"], 4), rhu(rb["dBrier_hi"], 4), rb["dBrier_p"],
                rhu(rb["citl"], 4), rhu(rb["citl_lo"], 4), rhu(rb["citl_hi"], 4),
                rhu(rb["slope"], 4), rhu(rb["slope_lo"], 4), rhu(rb["slope_hi"], 4), rhu(rb["ece"], 4),
            ))
            strong_rows.append((
                drug, site_lbl, site_key, n_pat, n_ord, n_ev, ev_rate, pct_older,
                rhu(rs["base_auroc"], 4), rhu(rs["base_auroc_lo"], 4), rhu(rs["base_auroc_hi"], 4),
                rhu(rs["full_auroc"], 4), rhu(rs["full_auroc_lo"], 4), rhu(rs["full_auroc_hi"], 4),
                rhu(rs["dAUROC"], 4), rhu(rs["dAUROC_lo"], 4), rhu(rs["dAUROC_hi"], 4), rs["dAUROC_p"],
                rhu(rs["dBrier"], 4), rhu(rs["dBrier_lo"], 4), rhu(rs["dBrier_hi"], 4), rs["dBrier_p"],
                rhu(rs["citl"], 4), rhu(rs["slope"], 4), rhu(rs["ece"], 4),
            ))
            pathA_rows.append((
                drug, site_lbl, site_key, n_pat, n_ord,
                rhu(ra["base_auroc"], 4), rhu(ra["full_auroc"], 4),
                rhu(ra["dAUROC"], 4), rhu(ra["dAUROC_lo"], 4), rhu(ra["dAUROC_hi"], 4), ra["dAUROC_p"],
                rhu(ra["dBrier"], 4), rhu(ra["dBrier_lo"], 4), rhu(ra["dBrier_hi"], 4), ra["dBrier_p"],
            ))

            pred_df = pd.DataFrame({
                "order_id": work["order_id"].to_numpy(),
                "patient_id": pids,
                "order_year": work["order_year"].to_numpy(),
                "is_RI": y,
                "is_R": work["is_R"].to_numpy(dtype=int),
                "culture_site": work["culture_site"].astype(str).to_numpy(),
                "setting_2grp": work["setting_2grp"].astype(str).to_numpy(),
                "defA_group": work["defA_group"].astype(str).to_numpy(),
                "p_M1_History_Plus_Process": preds["M1_History_Plus_Process"],
                "p_M_Recent_Plus_Process": preds["M_Recent_Plus_Process"],
                "p_M2_Full": preds["M2_Full"],
                "p_M_Strong_Recent_FixedWin": preds["M_Strong_Recent_FixedWin"],
                "p_M_Strong_Full": preds["M_Strong_Full"],
            })

            if site_key != "mgb":
                cal_bin_rows.extend(compute_decile_bins(y, preds["M2_Full"], site_lbl, drug, "Zero_Refit"))
                for step_num, stg_name, bin_lbl in [
                    (1, "Recal_Step1_Intercept", "Recal_Intercept"),
                    (2, "Recal_Step2_Intercept_Slope", "Recal_Intercept_Slope"),
                ]:
                    p_m2_rc = local_tripod_recal_cv(y, preds["M2_Full"], pids, step=step_num, seed=42)
                    p_mr_rc = local_tripod_recal_cv(y, preds["M_Recent_Plus_Process"], pids, step=step_num, seed=42)
                    p_sf_rc = local_tripod_recal_cv(y, preds["M_Strong_Full"], pids, step=step_num, seed=42)
                    p_sb_rc = local_tripod_recal_cv(y, preds["M_Strong_Recent_FixedWin"], pids, step=step_num, seed=42)

                    pred_df[f"p_M2_Full_Step{step_num}"] = p_m2_rc
                    pred_df[f"p_M_Recent_Step{step_num}"] = p_mr_rc
                    pred_df[f"p_Strong_Full_Step{step_num}"] = p_sf_rc
                    pred_df[f"p_Strong_Base_Step{step_num}"] = p_sb_rc

                    cal_bin_rows.extend(compute_decile_bins(y, p_m2_rc, site_lbl, drug, bin_lbl))
                    r_rc_pb = cluster_bootstrap_paired_and_abs(y, p_mr_rc, p_m2_rc, pids, B=10_000, seed=bseed + step_num * 10, compute_cal_boot=False)
                    r_rc_st = cluster_bootstrap_paired_and_abs(y, p_sb_rc, p_sf_rc, pids, B=10_000, seed=bseed + step_num * 10, compute_cal_boot=False)

                    recal_rows.append((
                        drug, site_lbl, stg_name, "PathB",
                        rhu(r_rc_pb["base_auroc"], 4), rhu(r_rc_pb["full_auroc"], 4),
                        rhu(r_rc_pb["dAUROC"], 4), rhu(r_rc_pb["dAUROC_lo"], 4), rhu(r_rc_pb["dAUROC_hi"], 4), r_rc_pb["dAUROC_p"],
                        rhu(r_rc_pb["dBrier"], 4), rhu(r_rc_pb["dBrier_lo"], 4), rhu(r_rc_pb["dBrier_hi"], 4), r_rc_pb["dBrier_p"],
                        rhu(r_rc_pb["citl"], 4), rhu(r_rc_pb["slope"], 4), rhu(r_rc_pb["ece"], 4),
                    ))
                    recal_rows.append((
                        drug, site_lbl, stg_name, "Uniform_Strong",
                        rhu(r_rc_st["base_auroc"], 4), rhu(r_rc_st["full_auroc"], 4),
                        rhu(r_rc_st["dAUROC"], 4), rhu(r_rc_st["dAUROC_lo"], 4), rhu(r_rc_st["dAUROC_hi"], 4), r_rc_st["dAUROC_p"],
                        rhu(r_rc_st["dBrier"], 4), rhu(r_rc_st["dBrier_lo"], 4), rhu(r_rc_st["dBrier_hi"], 4), r_rc_st["dBrier_p"],
                        rhu(r_rc_st["citl"], 4), rhu(r_rc_st["slope"], 4), rhu(r_rc_st["ece"], 4),
                    ))

            pred_df.to_parquet(PRED_DIR / f"{site_key}_{drug}_preds.parquet", index=False)
            logger.info("    %-22s | PathB dA=%+.4f(P=%.3f) dB=%+.4f | Strong dA=%+.4f(P=%.3f) dB=%+.4f(P=%.3f) | Slp=%.3f",
                        drug, rb["dAUROC"], rb["dAUROC_p"], rb["dBrier"], rs["dAUROC"], rs["dAUROC_p"], rs["dBrier"], rs["dBrier_p"], rb["slope"])

    # Preserve full precision through multiplicity correction. Round only for display.
    # 3. Holm-Bonferroni 12-pair adjustment across external families (zero-refit + Step 1 + Step 2!)
    df_pb = pd.DataFrame(pathB_rows, columns=[
        "antibiotic", "health_system", "site_key", "n_patients", "N_orders", "n_events_RI", "event_rate_RI_pct",
        "M_Recent_auroc", "M_Recent_auroc_lo", "M_Recent_auroc_hi",
        "M2_Full_auroc", "M2_Full_auroc_lo", "M2_Full_auroc_hi",
        "M2_Full_brier", "M2_Full_brier_lo", "M2_Full_brier_hi",
        "PathB_dAUROC", "PathB_dAUROC_ci_lo", "PathB_dAUROC_ci_hi", "PathB_dAUROC_p",
        "PathB_dBrier", "PathB_dBrier_ci_lo", "PathB_dBrier_ci_hi", "PathB_dBrier_p",
        "M2_Full_citl", "M2_Full_citl_lo", "M2_Full_citl_hi",
        "M2_Full_cal_slope", "M2_Full_cal_slope_lo", "M2_Full_cal_slope_hi", "M2_Full_ece_10q",
    ])
    df_st = pd.DataFrame(strong_rows, columns=[
        "antibiotic", "health_system", "site_key", "n_patients", "N_orders", "n_events_RI", "event_rate_RI_pct", "pct_has_older_R",
        "StrongBase_auroc", "StrongBase_auroc_lo", "StrongBase_auroc_hi",
        "StrongFull_auroc", "StrongFull_auroc_lo", "StrongFull_auroc_hi",
        "Strong_dAUROC", "Strong_dAUROC_ci_lo", "Strong_dAUROC_ci_hi", "Strong_dAUROC_p",
        "Strong_dBrier", "Strong_dBrier_ci_lo", "Strong_dBrier_ci_hi", "Strong_dBrier_p",
        "StrongFull_citl", "StrongFull_cal_slope", "StrongFull_ece_10q",
    ])
    df_pa = pd.DataFrame(pathA_rows, columns=[
        "antibiotic", "health_system", "site_key", "n_patients", "N_orders", "M1_History_auroc", "M2_Full_auroc",
        "PathA_dAUROC", "PathA_dAUROC_ci_lo", "PathA_dAUROC_ci_hi", "PathA_dAUROC_p",
        "PathA_dBrier", "PathA_dBrier_ci_lo", "PathA_dBrier_ci_hi", "PathA_dBrier_p",
    ])
    df_rc = pd.DataFrame(recal_rows, columns=[
        "antibiotic", "health_system", "recal_stage", "model_family",
        "Base_auroc", "Full_auroc",
        "dAUROC", "dAUROC_ci_lo", "dAUROC_ci_hi", "dAUROC_p",
        "dBrier", "dBrier_ci_lo", "dBrier_ci_hi", "dBrier_p",
        "Full_citl", "Full_cal_slope", "Full_ece_10q",
    ])

    for df_x, p_a, p_b in [
        (df_pb, "PathB_dAUROC_p", "PathB_dBrier_p"),
        (df_st, "Strong_dAUROC_p", "Strong_dBrier_p"),
        (df_pa, "PathA_dAUROC_p", "PathA_dBrier_p"),
    ]:
        ext_m = df_x["site_key"] != "mgb"
        df_x[f"{p_a}_holm12"] = np.nan
        df_x[f"{p_b}_holm12"] = np.nan
        df_x.loc[ext_m, f"{p_a}_holm12"] = holm_adjust(df_x.loc[ext_m, p_a].tolist())
        df_x.loc[ext_m, f"{p_b}_holm12"] = holm_adjust(df_x.loc[ext_m, p_b].tolist())

    # 12-pair Holm adjustment inside each (recal_stage, model_family) of Table S1B!
    df_rc["dAUROC_p_holm12"] = np.nan
    df_rc["dBrier_p_holm12"] = np.nan
    for stg in ("Recal_Step1_Intercept", "Recal_Step2_Intercept_Slope"):
        for fam in ("PathB", "Uniform_Strong"):
            m = (df_rc["recal_stage"] == stg) & (df_rc["model_family"] == fam)
            df_rc.loc[m, "dAUROC_p_holm12"] = holm_adjust(df_rc.loc[m, "dAUROC_p"].tolist())
            df_rc.loc[m, "dBrier_p_holm12"] = holm_adjust(df_rc.loc[m, "dBrier_p"].tolist())

    df_pb.to_csv(TABLE_DIR / "table_main_zerorefit_pathB.csv", index=False)
    df_st.to_csv(TABLE_DIR / "table_main_zerorefit_strong.csv", index=False)
    df_pa.to_csv(TABLE_DIR / "table_s2_zerorefit_pathA.csv", index=False)
    df_rc.to_csv(TABLE_DIR / "table_s1b_recalibration.csv", index=False)
    write_summary_csv(
        TABLE_DIR / "table_s3_clean_gender_ablation.csv",
        ["antibiotic", "health_system", "n_patients", "N_orders",
         "Gender_Incl_M2_AUROC", "Gender_Free_M2_AUROC", "Diff_AUROC",
         "Gender_Incl_PathB_dAUROC", "Gender_Incl_PathB_p", "Gender_Free_PathB_dAUROC", "Gender_Free_PathB_p",
         "Gender_Incl_PathB_dBrier", "Gender_Free_PathB_dBrier"],
        s3_rows,
    )
    write_summary_csv(
        TABLE_DIR / "table_aux_cal_bins.csv",
        ["health_system", "antibiotic", "cal_stage", "decile_bin", "n_orders", "mean_pred_prob", "obs_rate"],
        cal_bin_rows,
    )

    # 4. NEW Table S3B: Day-0 Nursing Home Exclusion + No-ADI Feature Ablation across all 4 health systems!
    logger.info("=== [3/4] Running Table S3B: Day-0 NH Exclusion & No-ADI Feature Ablation ===")
    s3b_rows: List[Tuple] = []
    for abl_name, nh_col, inc_adi in [
        ("Exclude_Day0_NH_1_90d", "nh_visit_1_90d", True),
        ("Drop_WithinState_ADI", "nh_visit_90d", False),
    ]:
        for d_idx, drug in enumerate(CORE_DRUGS):
            df_m = pd.read_parquet(COHORT_DIR / f"mgb_{drug}_det15.parquet")
            sub_m = df_m[df_m["defA_group"].notna()].reset_index(drop=True)
            work_m = prepare_frame(sub_m, nh_col=nh_col)
            y_m = work_m["is_RI"].to_numpy(dtype=int)
            pids_m = work_m["patient_id"].to_numpy()
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

            # MGB OOF
            oof_m2, oof_mr = np.zeros(len(work_m)), np.zeros(len(work_m))
            for tr_i, va_i in cv.split(work_m, y_m, groups=pids_m):
                p2, c2 = build_pipeline(drug, "M2_Full", include_gender=False, include_adi=inc_adi, seed=42)
                p2.fit(work_m.iloc[tr_i][c2], y_m[tr_i])
                oof_m2[va_i] = p2.predict_proba(work_m.iloc[va_i][c2])[:, 1]
                pr, cr = build_pipeline(drug, "M_Recent_Plus_Process", include_gender=False, include_adi=inc_adi, seed=42)
                pr.fit(work_m.iloc[tr_i][cr], y_m[tr_i])
                oof_mr[va_i] = pr.predict_proba(work_m.iloc[va_i][cr])[:, 1]

            # Fit full MGB frozen
            p2_f, c2 = build_pipeline(drug, "M2_Full", include_gender=False, include_adi=inc_adi, seed=42)
            p2_f.fit(work_m[c2], y_m)
            pr_f, cr = build_pipeline(drug, "M_Recent_Plus_Process", include_gender=False, include_adi=inc_adi, seed=42)
            pr_f.fit(work_m[cr], y_m)

            for s_idx, (site_key, site_lbl) in enumerate(SITES):
                if site_key == "mgb":
                    y_s, p2_s, pr_s, pids_s = y_m, oof_m2, oof_mr, pids_m
                else:
                    df_s = pd.read_parquet(COHORT_DIR / f"{site_key}_{drug}_det15.parquet")
                    work_s = prepare_frame(df_s[df_s["defA_group"].notna()].reset_index(drop=True), nh_col=nh_col)
                    y_s, pids_s = work_s["is_RI"].to_numpy(dtype=int), work_s["patient_id"].to_numpy()
                    p2_s = p2_f.predict_proba(work_s[c2])[:, 1]
                    pr_s = pr_f.predict_proba(work_s[cr])[:, 1]
                r_ab = cluster_bootstrap_paired_and_abs(y_s, pr_s, p2_s, pids_s, B=500, seed=700 + s_idx * 10 + d_idx, compute_cal_boot=False)
                rm = df_pb[(df_pb["site_key"] == site_key) & (df_pb["antibiotic"] == drug)].iloc[0]
                s3b_rows.append((
                    abl_name, site_lbl, drug, len(y_s),
                    rhu(rm["M2_Full_auroc"], 4), rhu(r_ab["full_auroc"], 4), rhu(r_ab["full_auroc"] - primary_auc[site_key, drug], 4),
                    rhu(r_ab["dAUROC"], 4), rhu(r_ab["dAUROC_p"], 4),
                    rhu(rm["M2_Full_cal_slope"], 4), rhu(r_ab["slope"], 4), rhu(r_ab["ece"], 4),
                ))

    write_summary_csv(
        TABLE_DIR / "table_s3b_nh_and_adi_ablations.csv",
        ["ablation_type", "health_system", "antibiotic", "N_orders",
         "Primary_M2_AUROC", "Ablated_M2_AUROC", "Diff_M2_AUROC",
         "Ablated_PathB_dAUROC", "Ablated_PathB_p",
         "Primary_Slope", "Ablated_Slope", "Ablated_ECE"],
        s3b_rows,
    )
    logger.info("Model evaluation complete in %.1fs.", time.time() - t0)


if __name__ == "__main__":
    main()
