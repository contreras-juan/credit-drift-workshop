"""Loading and feature definitions for the Lending Club granting-model dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "LC_loans_granting_model_dataset.csv"

TARGET = "Default"
NUMERIC = ["revenue", "dti_n", "loan_amnt", "fico_n", "experience_c", "emp_length_yrs"]
CATEGORICAL = ["purpose", "home_ownership_n", "addr_state", "zip3"]
GEO = ["addr_state", "zip3"]  # geography: classic proxy for protected classes
FEATURES = NUMERIC + CATEGORICAL

_EMP = {"< 1 year": 0, "1 year": 1, "10+ years": 10}


def _emp_to_years(s: pd.Series) -> pd.Series:
    out = s.map(_EMP)
    num = s.str.extract(r"^(\d+) years$")[0].astype(float)
    return out.fillna(num)  # 'no information' -> NaN


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw columns -> model features. Shared by training and serving, so they cannot diverge."""
    df = df.copy()
    df["emp_length_yrs"] = _emp_to_years(df["emp_length"].astype("string"))
    if "zip_code" in df:
        df["zip3"] = df["zip_code"].astype("string").str[:3]
    for c in CATEGORICAL:
        if c in df:
            df[c] = df[c].astype("string").fillna("unk")
    return df


def load(path: Path = RAW) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `make data` (scripts/download_data.py).")
    df = pd.read_csv(path, usecols=lambda c: c not in ("title", "desc"))
    df["period"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["quarter"] = df["period"].dt.to_period("Q")
    df = add_features(df)
    return df.sort_values("period").reset_index(drop=True)


def temporal_split(df: pd.DataFrame, train_start="2012-01", train_end="2014-12", test_end="2018-12"):
    """Train on [train_start, train_end]; test = everything strictly after, up to test_end."""
    p = df["period"]
    train = df[(p >= pd.Period(train_start).start_time) & (p <= pd.Period(train_end).end_time)]
    test = df[(p > pd.Period(train_end).end_time) & (p <= pd.Period(test_end).end_time)]
    return train, test


# ---------------------------------------------------------------------------
# Original Lending Club file (manual download from Kaggle, see README)
# ---------------------------------------------------------------------------
KAGGLE = ROOT / "data" / "raw" / "lc_original" / "accepted_2007_to_2018Q4.csv.gz"
MATURITY_MARGIN_M = 3
NUMERIC_K = [c for c in NUMERIC if c != "experience_c"]  # not present in the original file
_K_COLS = ["loan_amnt", "term", "emp_length", "home_ownership", "annual_inc", "issue_d", "loan_status",
           "purpose", "zip_code", "addr_state", "dti", "fico_range_low", "fico_range_high", "last_pymnt_d"]


def load_kaggle(path: Path = KAGGLE) -> pd.DataFrame:
    """Original file, all loan statuses kept. Same feature names as the Zenodo extract.

    Extra columns: term_m (36/60), resolved (Fully Paid / Charged Off), Default (NaN if unresolved).
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download the Kaggle 'lending-club' zip manually (see README).")
    df = pd.read_csv(path, usecols=_K_COLS, low_memory=False).dropna(subset=["term", "issue_d"])
    df = df.rename(columns={"annual_inc": "revenue", "dti": "dti_n", "home_ownership": "home_ownership_n"})
    df["fico_n"] = (df.pop("fico_range_low") + df.pop("fico_range_high")) / 2
    df["period"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["quarter"] = df["period"].dt.to_period("Q")
    df["term_m"] = df["term"].str.strip().str[:2].astype(int)
    df["emp_length_yrs"] = _emp_to_years(df["emp_length"])
    df["zip3"] = df["zip_code"].astype("string").str[:3].fillna("unk")
    for c in CATEGORICAL:
        df[c] = df[c].astype("string").fillna("unk")
    status = df["loan_status"]
    df["resolved"] = status.isin(["Fully Paid", "Charged Off"])
    df[TARGET] = np.where(df["resolved"], (status == "Charged Off").astype(float), np.nan)
    df["data_cutoff"] = pd.to_datetime(df.pop("last_pymnt_d"), format="%b-%Y").max()  # snapshot proxy
    # Matured = full term plus a 3-month margin (final statuses lag the last payment) fits before the snapshot.
    end = df["period"].dt.to_period("M") + df["term_m"] + MATURITY_MARGIN_M
    df["matured"] = end <= df["data_cutoff"].dt.to_period("M")
    return df.sort_values("period").reset_index(drop=True)
