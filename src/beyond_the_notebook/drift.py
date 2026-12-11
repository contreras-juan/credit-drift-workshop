"""Population Stability Index (PSI) for numeric and categorical features."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4


def _psi_from_props(ref: np.ndarray, cur: np.ndarray) -> float:
    ref = np.clip(ref, EPS, None)
    cur = np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Quantile bins from the reference; NaN gets its own bin."""
    edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf

    def props(s: pd.Series) -> np.ndarray:
        idx = np.digitize(s.to_numpy(dtype=float), edges[1:-1], right=True)
        idx = np.where(s.isna().to_numpy(), len(edges) - 1, idx)  # NaN bin
        return np.bincount(idx, minlength=len(edges)) / len(s)

    return _psi_from_props(props(ref), props(cur))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = pd.Index(ref.unique()).union(cur.unique())
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi_from_props(r, c)


def psi_table(ref: pd.DataFrame, cur: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.Series:
    out = {f: psi_numeric(ref[f], cur[f]) for f in numeric}
    out.update({f: psi_categorical(ref[f], cur[f]) for f in categorical})
    return pd.Series(out).sort_values(ascending=False)
