"""Part B: SYNTHETIC drift injected into the clean 2015 test window.

!! Everything produced here is SYNTHETIC. The real data show no material drift (see censoring.py). !!

Two injected shifts, ramping linearly from 2015-04 (0) to 2015-12 (1):
  * covariate drift  : stated income shrinks up to 15 %, DTI rises up to +4 points
  * concept drift    : borrowers with FICO above the training 75th percentile default more often
                       (flips up to 20 % of their non-defaults to defaults). FICO's *distribution*
                       does not change, so PSI cannot see this one.
The model is NOT retrained. Run:  python -m beyond_the_notebook.synthetic
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import data as D
from .baseline import FIGS, REPORTS, SEED, boot_auc
from .censoring import fit_lgbm
from .drift import psi_table

RAMP_START, RAMP_END = pd.Timestamp("2015-04-01"), pd.Timestamp("2015-12-01")
INCOME_SHRINK, DTI_SHIFT, FLIP_MAX = 0.15, 4.0, 0.20


def inject(test: pd.DataFrame, fico_cut: float, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = test.copy()
    span = (RAMP_END - RAMP_START).days
    r = ((t["period"] - RAMP_START).dt.days / span).clip(0, 1).to_numpy()  # 0..1 ramp per row
    t["revenue"] = t["revenue"] * (1 - INCOME_SHRINK * r)
    t["dti_n"] = t["dti_n"] + DTI_SHIFT * r
    flip = (rng.random(len(t)) < FLIP_MAX * r) & (t["fico_n"] > fico_cut) & (t[D.TARGET] == 0)
    t[D.TARGET] = np.where(flip, 1.0, t[D.TARGET])
    t["synthetic_ramp"] = r
    return t


def main() -> None:
    df = D.load_kaggle()
    res = df[(df.term_m == 36) & df.resolved]
    model, train = fit_lgbm(res)
    clean = res[res.matured & (res.period > pd.Period("2014-12").end_time)]
    drifted = inject(clean, fico_cut=train.fico_n.quantile(0.75))

    rows = []
    for label, d in (("real", clean), ("SYNTHETIC", drifted)):
        d = d.assign(p=model.predict_proba(d)[:, 1])
        for m, g in d.groupby(d.period.dt.to_period("M")):
            lo, hi = boot_auc(g[D.TARGET], g.p)
            rows.append(dict(data=label, month=str(m), n=len(g), default_rate=g[D.TARGET].mean(), mean_pred=g.p.mean(),
                             oe_ratio=g[D.TARGET].mean() / g.p.mean(), auc=roc_auc_score(g[D.TARGET], g.p), auc_lo=lo, auc_hi=hi))
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "synthetic_drift.csv", index=False)
    print(out[out.month.isin(["2015-01", "2015-04", "2015-08", "2015-12"])].round(3).to_string(index=False))

    # What does PSI see? Last quarter of the window vs. train, real vs. synthetic.
    last = lambda d: d[d.period >= "2015-10-01"]
    psi = pd.DataFrame({"real_2015Q4": psi_table(train, last(clean), D.NUMERIC_K, D.CATEGORICAL),
                        "SYNTHETIC_2015Q4": psi_table(train, last(drifted), D.NUMERIC_K, D.CATEGORICAL)})
    psi.to_csv(REPORTS / "synthetic_psi.csv"); print(psi.round(3))

    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    for label, c in (("real", "#2a6fdb"), ("SYNTHETIC", "#d9541e")):
        g = out[out.data == label]
        ax[0].plot(g.month, g.auc, marker="o", ms=4, color=c, label=label); ax[0].fill_between(g.month, g.auc_lo, g.auc_hi, color=c, alpha=0.15)
        ax[1].plot(g.month, g.oe_ratio, marker="o", ms=4, color=c, label=label)
    ax[0].set_ylabel("AUC"); ax[1].set_ylabel("observed / expected defaults"); ax[1].axhline(1, ls=":", color="gray")
    ax[0].set_title("SYNTHETIC drift injected from 2015-04 (model not retrained); 'real' = untouched data")
    for a in ax: a.grid(alpha=0.3); a.legend(frameon=False)
    plt.setp(ax[1].get_xticklabels(), rotation=60, ha="right")
    fig.tight_layout(); fig.savefig(FIGS / "synthetic_drift.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
