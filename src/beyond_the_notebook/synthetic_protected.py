"""SYNTHETIC protected attributes for the compliance exercise.

!! These columns are fabricated. They do not describe any real borrower, and the group labels (G1/G2)
!! do not correspond to any real demographic category. Every column is prefixed `synth_`.

Generative story (all seeded, deterministic):
  * synth_group (G1/G2): each 3-digit ZIP prefix gets a fixed latent share of G2 (clustered, Beta(0.9, 2.1),
    mean ~0.30), then the borrower's odds are lowered by higher income (-0.5 per SD of log income).
    => geography and income are PROXIES for group membership.
  * synth_age: 22 + 3 * employment-length years + noise (+ a long tail for '10+ years').
    => employment length is a proxy for age. Band `62+` mirrors the US ECOA elderly category.
The real default labels are untouched: by construction, group has NO causal effect on default.
Any disparity found downstream therefore comes only from proxies, which is the point of the exercise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 2024
GROUP_BETA = (0.9, 2.1)
INCOME_LOGIT_PER_SD = -0.5


def add_synthetic_protected(df: pd.DataFrame, seed: int = SEED, group_beta: tuple[float, float] = GROUP_BETA,
                            income_logit_per_sd: float = INCOME_LOGIT_PER_SD) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()

    zips = np.sort(out["zip3"].astype(str).unique())
    p_zip = pd.Series(rng.beta(*group_beta, size=len(zips)), index=zips).clip(0.01, 0.99)
    base = out["zip3"].astype(str).map(p_zip).to_numpy()
    log_inc = np.log1p(out["revenue"].clip(lower=0).to_numpy(dtype=float))
    z_inc = (log_inc - np.nanmean(log_inc)) / np.nanstd(log_inc)
    logit = np.log(base / (1 - base)) + income_logit_per_sd * np.nan_to_num(z_inc)
    p = 1 / (1 + np.exp(-logit))
    out["synth_group"] = np.where(rng.random(len(out)) < p, "G2", "G1")

    emp = out["emp_length_yrs"].fillna(out["emp_length_yrs"].median()).to_numpy(dtype=float)
    age = 22 + 3 * emp + rng.normal(0, 6, len(out)) + np.where(emp >= 10, rng.exponential(10, len(out)), 0)
    out["synth_age"] = np.clip(age, 21, 85).round().astype(int)
    out["synth_age_band"] = pd.cut(out["synth_age"], [0, 29, 44, 61, 200], labels=["<30", "30-44", "45-61", "62+"]).astype(str)
    return out
