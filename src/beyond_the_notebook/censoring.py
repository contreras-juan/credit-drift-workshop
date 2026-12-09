"""Part A: label censoring on the ORIGINAL Lending Club file, and a clean temporal evaluation.

Scope: 36-month loans only (a 60-month loan issued after 2014-03 has not matured by the data snapshot).
Run:  python -m beyond_the_notebook.censoring
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import data as D
from .baseline import FIGS, REPORTS, LGBM, boot_auc

TRAIN = ("2012-01", "2014-12")


def fit_lgbm(df: pd.DataFrame) -> tuple[LGBM, pd.DataFrame]:
    """Fit on resolved 36m loans in the training window (all of them are matured)."""
    p = df["period"]
    train = df[(p >= pd.Period(TRAIN[0]).start_time) & (p <= pd.Period(TRAIN[1]).end_time)]
    assert train["matured"].all()
    return LGBM(D.NUMERIC_K, D.CATEGORICAL).fit(train, train[D.TARGET]), train


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    df = D.load_kaggle()
    df36 = df[df.term_m == 36]
    cutoff = df.data_cutoff.iloc[0]
    print(f"data cutoff (max last_pymnt_d): {cutoff:%Y-%m}")

    # Naive view: whatever is resolved. Clean view: only cohorts whose full term has elapsed.
    res = df36[df36.resolved]
    model, train = fit_lgbm(res)
    test = res[res.period > pd.Period(TRAIN[1]).end_time].copy()
    test["p"] = model.predict_proba(test)[:, 1]

    rows = []
    for q, g in test.groupby("quarter"):
        issued = (df36.quarter == q).sum()
        lo, hi = boot_auc(g[D.TARGET], g.p)
        rows.append(dict(quarter=str(q), issued=issued, resolved=len(g), resolved_share=len(g) / issued,
                         matured_share=g.matured.mean(), default_rate=g[D.TARGET].mean(),
                         mean_pred=g.p.mean(), oe_ratio=g[D.TARGET].mean() / g.p.mean(),
                         auc=roc_auc_score(g[D.TARGET], g.p), auc_lo=lo, auc_hi=hi))
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "censoring_36m.csv", index=False)
    print(out.round(3).to_string(index=False))

    clean = test[test.matured]
    print(f"\nclean test: {clean.period.min():%Y-%m}..{clean.period.max():%Y-%m}, n={len(clean):,}, "
          f"AUC={roc_auc_score(clean[D.TARGET], clean.p):.4f}, O/E={clean[D.TARGET].mean() / clean.p.mean():.3f}")

    fig, ax = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True)
    x = out.quarter
    ax[0].plot(x, out.resolved_share, marker="o", color="black"); ax[0].set_ylabel("share of issued loans\nwith a final outcome")
    ax[1].plot(x, out.default_rate, marker="o", color="black", label="observed default rate (resolved loans)")
    ax[1].plot(x, out.mean_pred, marker="s", color="#d9541e", label="mean predicted")
    ax[1].set_ylabel("default rate"); ax[1].legend(frameon=False)
    ax[2].plot(x, out.auc, marker="o", color="#d9541e"); ax[2].fill_between(x, out.auc_lo, out.auc_hi, color="#d9541e", alpha=0.15)
    ax[2].set_ylabel("AUC (lgbm)")
    first_cens = next(i for i, m in enumerate(out.matured_share) if m < 0.999)
    for a in ax:
        a.axvspan(first_cens - 0.5, len(x) - 0.5, color="gray", alpha=0.1); a.grid(alpha=0.3)
    ax[0].set_title("36-month loans, train 2012-2014. Gray = term not elapsed at snapshot")
    plt.setp(ax[2].get_xticklabels(), rotation=60, ha="right")
    fig.tight_layout(); fig.savefig(FIGS / "censoring_36m.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
