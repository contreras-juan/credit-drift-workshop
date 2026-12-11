"""Baselines (LogReg + LightGBM) with a temporal split; AUC per quarter; PSI; figures.

Run:  python -m beyond_the_notebook.baseline
"""
from __future__ import annotations

import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import data as D
from .drift import psi_table

SEED = 42
REPORTS = D.ROOT / "reports"
FIGS = REPORTS / "figures"


def make_logreg(numeric: list[str], categorical: list[str]) -> Pipeline:
    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    cat = OneHotEncoder(min_frequency=200, handle_unknown="infrequent_if_exist", sparse_output=True)
    pre = ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.5, max_iter=500))])


class LGBM:
    """LightGBM with native categoricals (handles high-cardinality zip3)."""

    def __init__(self, numeric, categorical):
        self.numeric, self.categorical = numeric, categorical
        self.cats: dict[str, pd.CategoricalDtype] = {}
        self.model = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, cat_smooth=50,
            random_state=SEED, n_jobs=-1, verbose=-1,
        )

    def _x(self, df, fit=False):
        x = df[self.numeric + self.categorical].copy()
        for c in self.categorical:
            if fit:
                self.cats[c] = pd.CategoricalDtype(sorted(x[c].astype(str).unique()))
            v = x[c].astype(str)
            x[c] = v.where(v.isin(self.cats[c].categories)).astype(self.cats[c])  # unseen -> NaN
        return x

    def fit(self, df, y):
        self.model.fit(self._x(df, fit=True), y)
        return self

    def predict_proba(self, df):
        return self.model.predict_proba(self._x(df))

    def contributions(self, df) -> pd.DataFrame:
        """Per-feature contributions to the log-odds (tree SHAP values), plus the `base` value."""
        values = self.model.booster_.predict(self._x(df), pred_contrib=True)
        return pd.DataFrame(values, columns=self.numeric + self.categorical + ["base"], index=df.index)


def _fit_predict(name, train, test, numeric, categorical):
    m = make_logreg(numeric, categorical) if name == "logreg" else LGBM(numeric, categorical)
    X_tr = train[numeric + categorical] if name == "logreg" else train
    X_te = test[numeric + categorical] if name == "logreg" else test
    m.fit(X_tr, train[D.TARGET])
    return m.predict_proba(X_te)[:, 1]


def boot_auc(y, p, n=100, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    df = D.load()
    train, test = D.temporal_split(df)
    print(f"train {len(train):,} rows ({train.period.min():%Y-%m}..{train.period.max():%Y-%m}) | "
          f"test {len(test):,} rows ({test.period.min():%Y-%m}..{test.period.max():%Y-%m})")

    variants = {"full": (D.NUMERIC, D.CATEGORICAL),
                "no_geo": (D.NUMERIC, [c for c in D.CATEGORICAL if c not in D.GEO])}
    rows, preds = [], {}
    summary: dict = {"n_train": len(train), "n_test": len(test)}

    for vname, (num, cat) in variants.items():
        for mname in ("logreg", "lgbm"):
            key = f"{mname}|{vname}"
            p = _fit_predict(mname, train, test, num, cat)
            preds[key] = p
            t = test.assign(p=p)
            for q, g in t.groupby("quarter"):
                lo, hi = boot_auc(g[D.TARGET], g.p)
                rows.append(dict(model=mname, features=vname, quarter=str(q), n=len(g),
                                 default_rate=g[D.TARGET].mean(), mean_pred=g.p.mean(),
                                 oe_ratio=g[D.TARGET].mean() / g.p.mean(),
                                 auc=roc_auc_score(g[D.TARGET], g.p), auc_lo=lo, auc_hi=hi))
            summary[f"auc_test_overall|{key}"] = roc_auc_score(test[D.TARGET], p)
            print(key, "overall temporal-test AUC", round(summary[f"auc_test_overall|{key}"], 4))

    # Reference points: in-period holdout (what the notebook would report) + random split over ALL data
    tr_in, ho_in = train_test_split(train, test_size=0.2, random_state=SEED, stratify=train[D.TARGET])
    tr_rd, te_rd = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[D.TARGET])
    for mname in ("logreg", "lgbm"):
        p = _fit_predict(mname, tr_in, ho_in, D.NUMERIC, D.CATEGORICAL)
        summary[f"auc_in_period_holdout|{mname}"] = roc_auc_score(ho_in[D.TARGET], p)
        p = _fit_predict(mname, tr_rd, te_rd, D.NUMERIC, D.CATEGORICAL)
        summary[f"auc_random_split_all|{mname}"] = roc_auc_score(te_rd[D.TARGET], p)

    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "auc_by_quarter.csv", index=False)

    # PSI: train window vs each test year, and vs full test window
    test = test.assign(year=test.period.dt.year)
    psi = {"all_test": psi_table(train, test, D.NUMERIC, D.CATEGORICAL)}
    for y, g in test.groupby("year"):
        psi[str(y)] = psi_table(train, g, D.NUMERIC, D.CATEGORICAL)
    psi_df = pd.DataFrame(psi)
    psi_df.to_csv(REPORTS / "psi.csv")
    print(psi_df.round(3))

    # Drift in P(y|x) vs P(x): base rate and calibration
    summary["default_rate_train"] = float(train[D.TARGET].mean())
    summary["default_rate_test"] = float(test[D.TARGET].mean())
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    plot_auc(res, train[D.TARGET].mean())
    plot_psi(psi_df)
    print(json.dumps(summary, indent=2, default=float))


def plot_auc(res: pd.DataFrame, train_dr: float) -> None:
    full = res[res.features == "full"]
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    colors = {"logreg": "#2a6fdb", "lgbm": "#d9541e"}
    for m, g in full.groupby("model"):
        ax[0].plot(g.quarter, g.auc, marker="o", ms=4, label=m, color=colors[m])
        ax[0].fill_between(g.quarter, g.auc_lo, g.auc_hi, color=colors[m], alpha=0.15)
    ax[0].set_ylabel("AUC (95% bootstrap CI)")
    ax[0].set_title("AUC per quarter after the training window (train: 2012-2014)")
    ax[0].legend(frameon=False); ax[0].grid(alpha=0.3)
    g = full[full.model == "lgbm"]
    ax[1].plot(g.quarter, g.default_rate, marker="o", ms=4, color="black", label="observed default rate")
    ax[1].plot(g.quarter, g.mean_pred, marker="s", ms=4, color=colors["lgbm"], label="mean predicted (lgbm)")
    ax[1].axhline(train_dr, ls=":", color="gray", label="train base rate")
    ax[1].set_ylabel("default rate"); ax[1].legend(frameon=False); ax[1].grid(alpha=0.3)
    ax[1].axvspan(list(g.quarter).index("2016Q2") - 0.5, len(g) - 0.5, color="gray", alpha=0.08)
    ax[1].text(list(g.quarter).index("2016Q2"), ax[1].get_ylim()[0] + 0.005,
               "volume halves from 2016Q2: label censoring\n(only resolved loans) likely distorts rates", fontsize=8)
    plt.setp(ax[1].get_xticklabels(), rotation=60, ha="right")
    fig.tight_layout(); fig.savefig(FIGS / "auc_by_quarter.png", dpi=150); plt.close(fig)


def plot_psi(psi_df: pd.DataFrame) -> None:
    d = psi_df.drop(columns="all_test").loc[psi_df["all_test"].sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(d.to_numpy(), cmap="YlOrRd", vmin=0, vmax=0.5, aspect="auto")
    ax.set_xticks(range(d.shape[1]), d.columns); ax.set_yticks(range(d.shape[0]), d.index)
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            ax.text(j, i, f"{d.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("PSI vs. training window (0.1 = moderate, 0.25 = major)")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(FIGS / "psi_heatmap.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
