"""Exploratory Table S8. Run after 04/05 with outputs/analysis as the argument."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DRUGS = ["ceftriaxone", "ciprofloxacin", "levofloxacin", "piperacillin_tazobactam"]
SITES = ["ecuh", "stanford", "utsw"]
MODELS = ["p_M_Strong_Recent_FixedWin", "p_M_Strong_Full"]


def summarize(x, seed):
    y = x.is_RI.to_numpy(dtype=int)
    repeated = x.n_prior_R.to_numpy() >= 2
    patients, idx = np.unique(x.patient_id.to_numpy(), return_inverse=True)
    n = len(patients)
    p, q = (x[k].to_numpy() for k in MODELS)
    a, b = (roc_auc_score(y, pred) for pred in (p, q))
    counts = [np.bincount(idx[mask], minlength=n) for g in (~repeated, repeated)
              for mask in (g, g & (y == 1))]
    n1, e1, n2, e2 = [int(t.sum()) for t in counts]
    rd = 100 * (e2/n2 - e1/n1)
    # Weighted Mann-Whitney statistic. Each positive receives half credit for ties.
    def prepare(scores):
        neg = np.flatnonzero(y == 0)
        neg = neg[np.argsort(scores[neg])]
        lo = np.searchsorted(scores[neg], scores[y == 1], side="left")
        hi = np.searchsorted(scores[neg], scores[y == 1], side="right")
        return idx[neg], lo, hi

    def auc(w, neg, lo, hi):
        cum = np.pad(np.cumsum(w[:, neg], axis=1), ((0, 0), (1, 0)))
        pos = w[:, idx[y == 1]]
        return ((cum[:, lo] + cum[:, hi])*pos).sum(1)/(2*pos.sum(1)*cum[:, -1])

    base, full = prepare(p), prepare(q)
    rng = np.random.default_rng(seed)
    differences, risk_diff = [], []
    for batch in range(50):
        draw = rng.integers(0, n, size=(200, n)) + n*np.arange(200)[:, None]
        w = np.bincount(draw.ravel(), minlength=200*n).reshape(200, n)
        delta = auc(w, *full) - auc(w, *base)
        den1, num1, den2, num2 = [w @ col for col in counts]
        risk_diff.extend(100*(num2/den2 - num1/den1))
        differences.extend(delta)
        if batch == 0:
            # Independently check the first draw using explicitly repeated orders.
            take = np.repeat(np.arange(len(y)), w[0, idx])
            check = [roc_auc_score(y[take], pred[take]) for pred in (p, q)]
            assert abs(check[1] - check[0] - delta[0]) < 1e-10
    assert np.isfinite([differences, risk_diff]).all()
    low, high = np.quantile(differences, [.025, .975])
    rlow, rhigh = np.quantile(risk_diff, [.025, .975])
    return dict(patients=n, orders=len(x), events=int(y.sum()),
                one=f"{e1}/{n1} ({100*e1/n1:.1f}%)", multiple=f"{e2}/{n2} ({100*e2/n2:.1f}%)",
                crude_RD_pp=f"{rd:+.1f} ({rlow:.1f}, {rhigh:.1f})",
                base_AUROC=f"{a:.4f}", full_AUROC=f"{b:.4f}",
                delta_AUROC=f"{b-a:+.4f} ({low:.4f}, {high:.4f})")


def main(root):
    rows = []
    keys = ["patient_id", "order_id", "is_RI", "defA_group"]
    for i, drug in enumerate(DRUGS):
        for site in reversed(SITES):
            name = site + "_" + drug
            preds = pd.read_parquet(root/"preds"/(name+"_preds.parquet"), columns=keys+MODELS)
            cols = keys+["latest_same_drug_AST_label", "n_prior_R", "n_older_R_days_before_latest_AST"]
            cohort = pd.read_parquet(root/"cohorts"/(name+"_det15.parquet"), columns=cols)
            data = preds.merge(cohort, on=keys, validate="one_to_one")
            assert len(data) == len(preds) and data.order_id.is_unique
            g5 = data.defA_group.str.startswith("G5")
            assert g5.equals(data.latest_same_drug_AST_label.eq("Latest_S"))
            x = data[g5]
            assert (x.n_prior_R >= 1).all() and (x.n_prior_R == x.n_older_R_days_before_latest_AST).all()
            # Match the exploratory run's seed positions in the sorted four-site file list.
            seed = 20261215 + 4*["ecuh", "mgb", "stanford", "utsw"].index(site) + i
            row = summarize(x, seed)
            rows.append(dict(drug=drug, site=site, **row))
    pd.DataFrame(rows).to_csv(root/"tables"/"Table_S8.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
