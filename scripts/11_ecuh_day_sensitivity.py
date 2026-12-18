"""Compare frozen ECUH scores under the study and calendar-day rules, after 04/05."""
import importlib
import hashlib
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, brier_score_loss

model = importlib.import_module("05_train_frozen_models_and_recalibration")
cohort = model.cohort_tools
pairs = {"Primary": ("M_Recent_Plus_Process", "M2_Full"),
         "Fixed": ("M_Strong_Recent_FixedWin", "M_Strong_Full")}


def evaluate(drug, con, manifest):
    study = pd.read_parquet(model.COHORT_DIR / f"ecuh_{drug}_det15.parquet")
    calendar = cohort.fetch_deterministic_cohort(con, "ecuh", drug, ecuh_calendar=True)
    frames = [model.prepare_frame(x[x.defA_group.notna()].reset_index(drop=True)).set_index("order_id")
              for x in (study, calendar)]
    a, b = frames
    saved = pd.read_parquet(model.PRED_DIR / f"ecuh_{drug}_preds.parquet").set_index("order_id")
    assert a.index.is_unique and b.index.is_unique and a.index.equals(saved.index)
    common = a.index.intersection(b.index)
    assert np.array_equal(a.loc[common, "is_RI"], b.loc[common, "is_RI"])
    g, h = [f.index[f.defA_group == "G5_MostRecentS"] for f in frames]
    for family, modes in pairs.items():
        scores = []
        for mode in modes:
            path = model.MODEL_DIR / f"{drug}_{mode}.joblib"
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[path.name]:
                raise ValueError("Unexpected fitted file checksum")
            obj = joblib.load(path)
            s = [pd.Series(obj["pipeline"].predict_proba(f[obj["feature_cols"]])[:, 1],
                           index=f.index) for f in frames]
            np.testing.assert_allclose(s[0], saved["p_"+mode], rtol=0, atol=1e-10)
            scores.append(s)
        for i, f in enumerate(frames):
            for subset, idx in (("All", f.index), ("G5", (g,h)[i])):
                y = f.loc[idx, "is_RI"].to_numpy(dtype=int)
                p, q = [s[i].loc[idx].to_numpy() for s in scores]
                row = dict(drug=drug, family=family, rule=("study","calendar")[i],
                           group=subset, n=len(idx), events=int(y.sum()),
                           added=len(b.index.difference(a.index)) if subset=="All" else len(h.difference(g)),
                           lost=len(a.index.difference(b.index)) if subset=="All" else len(g.difference(h)),
                           base_auc=roc_auc_score(y,p), full_auc=roc_auc_score(y,q),
                           base_brier=brier_score_loss(y,p), full_brier=brier_score_loss(y,q))
                row["delta_auc"] = row["full_auc"] - row["base_auc"]
                row["delta_brier"] = row["full_brier"] - row["base_brier"]
                for name, pred, s in zip(("base","full"), (p,q), scores):
                    overlap = common if subset=="All" else g.intersection(h)
                    diff = (s[0].loc[overlap]-s[1].loc[overlap]).abs()
                    row[name+"_changed"] = (diff > 1e-10).sum()
                    row[name+"_change_ge_01"] = (diff >= .01).sum()
                    row[name+"_change_ge_10"] = (diff >= .10).sum()
                    row[name+"_mean_abs_change"] = diff.mean()
                    row[name+"_max_abs_change"] = diff.max()
                    for k, v in model.compute_calibration_metrics(y,pred).items():
                        row[name+"_"+k] = v
                if i == 1 and subset == "All":
                    seed = 1300 + model.CORE_DRUGS.index(drug)
                    res = model.cluster_bootstrap_paired_and_abs(
                        y, p, q, f.loc[idx,"patient_id"].to_numpy(), B=10_000,
                        seed=seed, compute_cal_boot=False)
                    for key in ("dAUROC","dBrier"):
                        for suffix in ("lo","hi","p"):
                            row[key+"_"+suffix] = res[key+"_"+suffix]
                yield row


def main():
    manifest = {x["file"]:x["sha256"] for x in json.loads(
        (model.MODEL_DIR/"frozen_models_manifest.json").read_text(encoding="utf-8"))}
    con = cohort.open_site_connection("ecuh", "armd_ecuh")
    try:
        rows = [row for drug in model.CORE_DRUGS for row in evaluate(drug, con, manifest)]
    finally:
        con.close()
    results = pd.DataFrame(rows)
    # Replace only the four ECUH tests in each 12-pair external family.
    for family, tag, filename in [("Primary","PathB","pathB"),("Fixed","Strong","strong")]:
        original = pd.read_csv(model.TABLE_DIR/f"table_main_zerorefit_{filename}.csv")
        keep = original[original.site_key.isin(["utsw","stanford"])]
        sel = (results.rule=="calendar") & (results.group=="All") & (results.family==family)
        for key in ("dAUROC_p","dBrier_p"):
            pv = keep[tag+"_"+key].tolist() + results.loc[sel,key].tolist()
            assert len(pv)==12 and np.isfinite(pv).all()
            results.loc[sel,key+"_holm12"] = model.holm_adjust(pv)[-4:]
    results.to_csv(model.TABLE_DIR/"ecuh_day_sensitivity.csv",index=False)


if __name__ == "__main__":
    main()
