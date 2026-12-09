"""Compliance exercise on SYNTHETIC protected attributes (see synthetic_protected.py).

Questions it answers:
  1. Proxy test    : can the protected group be reconstructed from the features the model is allowed to use?
  2. Outcome test  : at a fixed approval policy, how do approval rates differ by group (adverse impact ratio)?
  3. Accuracy test : is the model equally accurate / calibrated across groups?
  4. Cost of removal: what does dropping proxy features cost in AUC?

Educational screening only, NOT legal advice. The 0.80 line is the 'four-fifths' rule of thumb, a screening
heuristic and not a legal threshold for credit. Run:  python -m beyond_the_notebook.compliance
"""
from __future__ import annotations

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import data as D
from .baseline import FIGS, REPORTS, LGBM
from .synthetic_protected import GROUP_BETA, INCOME_LOGIT_PER_SD, add_synthetic_protected

APPROVE_SHARE = 0.70  # approve the 70 % lowest-risk applicants in the test window
VARIANTS = {
    "full": [],
    "no_geo": D.GEO,
    "no_geo_no_age_proxy": D.GEO + ["emp_length_yrs", "home_ownership_n"],
}


def get_data(synth: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Clean 36-month data if the Kaggle file is present; otherwise the Zenodo extract (with a warning)."""
    if D.KAGGLE.exists():
        df = D.load_kaggle()
        df = add_synthetic_protected(df[(df.term_m == 36) & df.resolved], **synth)
        p = df["period"]
        train = df[(p >= "2012-01-01") & (p <= "2014-12-31")]
        return train, df[df.matured & (p > "2014-12-31")], D.NUMERIC_K
    warnings.warn("Kaggle file not found: using the Zenodo extract; 2015 labels may be mildly censored for 60-month loans.")
    df = add_synthetic_protected(D.load(), **synth)
    train, test = D.temporal_split(df, test_end="2015-12")
    return train, test, D.NUMERIC


def _air(approved: pd.Series, grp: pd.Series, protected: str, reference: str) -> float:
    r = approved.groupby(grp).mean()
    return float(r[protected] / r[reference])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--income-logit", type=float, default=INCOME_LOGIT_PER_SD,
                    help="SYNTHETIC: logit change in P(G2) per SD of log income (default %(default)s)")
    ap.add_argument("--zip-beta", type=float, nargs=2, default=GROUP_BETA, metavar=("A", "B"),
                    help="SYNTHETIC: Beta(a, b) of the per-ZIP share of G2; smaller a,b = more clustered (default %(default)s)")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. 'strong'")
    args = ap.parse_args()
    train, test, numeric = get_data(dict(group_beta=tuple(args.zip_beta), income_logit_per_sd=args.income_logit))
    print(f"SYNTHETIC params: income_logit={args.income_logit} zip_beta={tuple(args.zip_beta)}")
    print(f"train {len(train):,} | test {len(test):,} | share G2 {(test.synth_group == 'G2').mean():.2f} | "
          f"share 62+ {(test.synth_age_band == '62+').mean():.3f}")
    rows = []
    for name, drop in VARIANTS.items():
        num = [c for c in numeric if c not in drop]
        cat = [c for c in D.CATEGORICAL if c not in drop]
        model = LGBM(num, cat).fit(train, train[D.TARGET])
        t = test.assign(p=model.predict_proba(test)[:, 1])
        approved = t.p <= t.p.quantile(APPROVE_SHARE)

        # proxy test: reconstruct synthetic group from the *same* features (protected attribute NOT used)
        proxy = LGBM(num, cat).fit(train, (train.synth_group == "G2").astype(int))
        proxy_auc = roc_auc_score(t.synth_group == "G2", proxy.predict_proba(t)[:, 1])
        proxy_age = LGBM(num, cat).fit(train, (train.synth_age_band == "62+").astype(int))
        proxy_age_auc = roc_auc_score(t.synth_age_band == "62+", proxy_age.predict_proba(t)[:, 1])

        row = dict(variant=name, auc=roc_auc_score(t[D.TARGET], t.p),
                   air_group=_air(approved, t.synth_group, "G2", "G1"),
                   air_age62=_air(approved, t.synth_age_band.eq("62+").map({True: "62+", False: "<62"}), "62+", "<62"),
                   proxy_auc_group=proxy_auc, proxy_auc_age62=proxy_age_auc)
        for g in ("G1", "G2"):
            m = t.synth_group == g
            row[f"auc_{g}"] = roc_auc_score(t.loc[m, D.TARGET], t.loc[m, "p"])
            row[f"oe_{g}"] = float(t.loc[m, D.TARGET].mean() / t.loc[m, "p"].mean())
            row[f"approve_{g}"] = float(approved[m].mean())
        rows.append(row)
        print(name, {k: round(v, 3) for k, v in row.items() if k != "variant"})

    # single-feature proxy strength: zip3 alone
    zip_only = LGBM([], ["zip3"]).fit(train, (train.synth_group == "G2").astype(int))
    zip_auc = roc_auc_score(test.synth_group == "G2", zip_only.predict_proba(test)[:, 1])
    out = pd.DataFrame(rows)
    out["zip3_only_proxy_auc_group"] = zip_auc
    out.to_csv(REPORTS / f"compliance_synthetic{("_" + args.tag if args.tag else "")}.csv", index=False)
    print(f"zip3 alone reconstructs synthetic group with AUC {zip_auc:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(out)); w = 0.35
    ax[0].bar(x - w / 2, out.air_group, w, label="group G2 vs G1", color="#d9541e")
    ax[0].bar(x + w / 2, out.air_age62, w, label="age 62+ vs <62", color="#2a6fdb")
    ax[0].axhline(0.8, ls="--", color="gray"); ax[0].text(-0.45, 0.81, "0.80 screening line", fontsize=8)
    ax[0].set_xticks(x, out.variant, rotation=15); ax[0].set_ylabel("adverse impact ratio (approval rate)"); ax[0].legend(frameon=False)
    ax[0].set_ylim(0, 1.25); ax[0].axhline(1.0, ls=":", color="gray"); ax[0].set_title("SYNTHETIC attributes: approval ratio")
    ax[1].bar(x - w / 2, out.proxy_auc_group, w, label="reconstruct group", color="#d9541e")
    ax[1].bar(x + w / 2, out.proxy_auc_age62, w, label="reconstruct age 62+", color="#2a6fdb")
    ax[1].axhline(0.5, ls=":", color="gray"); ax[1].set_ylim(0.4, 1.0)
    ax[1].set_xticks(x, out.variant, rotation=15); ax[1].set_ylabel("AUC (0.5 = no leakage)"); ax[1].legend(frameon=False)
    ax[1].set_title("Proxy test: protected attr. NOT in features")
    fig.tight_layout(); fig.savefig(FIGS / f"compliance_synthetic{("_" + args.tag if args.tag else "")}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
