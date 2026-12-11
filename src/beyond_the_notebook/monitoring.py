"""Production checks over logged predictions: inputs now, outcomes later."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from . import data as D
from .drift import psi_table

PSI_WARN, PSI_ALERT = 0.10, 0.25
OE_LOW, OE_HIGH = 0.80, 1.25  # arbitrary teaching thresholds
MAX_AUC_DROP = 0.05


def read_log(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    keys = ("request_id", "model_version", "score")
    return D.add_features(pd.DataFrame([{**r["input"], **{k: r.get(k) for k in keys}} for r in rows]))  # .get: older logs lack request_id


def input_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """PSI per feature. Needs no labels, so it can run the same day."""
    numeric = [c for c in D.NUMERIC if c in reference]
    categorical = [c for c in D.CATEGORICAL if c in reference]
    psi = psi_table(reference, current, numeric, categorical)
    status = pd.cut(psi, [-1, PSI_WARN, PSI_ALERT, float("inf")], labels=["ok", "warn", "ALERT"])
    return pd.DataFrame({"psi": psi, "status": status.astype(str)})


def outcome_report(scores, defaults, baseline_auc: float) -> dict:
    """Calibration (O/E) and ranking (AUC). Needs MATURED labels, so it runs months or years late."""
    oe = float(pd.Series(defaults).mean() / pd.Series(scores).mean())
    auc = float(roc_auc_score(defaults, scores))
    ok = OE_LOW <= oe <= OE_HIGH and baseline_auc - auc <= MAX_AUC_DROP
    return {"oe_ratio": round(oe, 3), "auc": round(auc, 3), "status": "ok" if ok else "ALERT"}
