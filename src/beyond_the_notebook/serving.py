"""Train a versioned model artifact and serve it over HTTP.

    python -m beyond_the_notebook.serving          # train and save artifacts/model.joblib
    uvicorn beyond_the_notebook.serving:app        # serve it

The served model has NO geography features: the audit showed they add no accuracy and act as proxies.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import roc_auc_score

from . import data as D
from .baseline import LGBM, SEED
from .monitoring import input_report, outcome_report, read_log

ARTIFACT = D.ROOT / "artifacts" / "model.joblib"
LOG = D.ROOT / "artifacts" / "predictions.jsonl"
CATEGORICAL = [c for c in D.CATEGORICAL if c not in D.GEO]
FEATURES = D.NUMERIC + CATEGORICAL
MAX_BATCH = 1000
MIN_MONITOR = 200  # below this, PSI and AUC are mostly noise


class Application(BaseModel):
    """Input contract. Same names and units as the training data."""

    model_config = ConfigDict(extra="forbid")  # unknown fields (e.g. zip_code) are rejected

    revenue: float = Field(ge=0, le=10_000_000, description="ANNUAL income, USD")
    dti_n: float = Field(ge=0, le=1000, description="debt-to-income in PERCENT (18.5, not 0.185)")
    loan_amnt: float = Field(gt=0, le=100_000, description="requested amount, USD")
    fico_n: float = Field(ge=300, le=850)
    experience_c: int = Field(ge=0, le=1)
    emp_length: str | None = None
    purpose: str
    home_ownership_n: str


def train_artifact(path: Path = ARTIFACT, sample: int = 150_000) -> dict:
    train, first = D.temporal_split(D.load(), "2012-01", "2014-12", "2015-03")
    train = train.sample(min(sample, len(train)), random_state=SEED)
    model = LGBM(D.NUMERIC, CATEGORICAL).fit(train, train[D.TARGET])
    artifact = {
        "model": model,
        "reference": train[FEATURES].copy(),  # what monitoring compares against
        "metadata": {
            "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
            "train_window": ["2012-01", "2014-12"],
            "n_train": len(train),
            "train_default_rate": float(train[D.TARGET].mean()),
            "features": FEATURES,
            # first quarter after training: what monitoring compares ranking quality against
            "baseline_auc": float(roc_auc_score(first[D.TARGET], model.predict_proba(first)[:, 1])),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return artifact


class Batch(BaseModel):
    applications: list[Application] = Field(min_length=1, max_length=MAX_BATCH)


class Outcome(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str
    default: int = Field(ge=0, le=1, description="1 = charged off, 0 = fully paid")


class Outcomes(BaseModel):
    outcomes: list[Outcome] = Field(min_length=1, max_length=MAX_BATCH)


def create_app(artifact: dict, log_path: Path = LOG) -> FastAPI:
    app = FastAPI(title="Credit scoring (workshop demo)", description="No authentication. Do not expose.")
    model, meta = artifact["model"], artifact["metadata"]
    log_path = Path(log_path)
    outcomes_path = log_path.with_name(f"{log_path.stem}_outcomes.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def append(path: Path, records: list[dict]) -> None:
        with path.open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)

    def score(applications: list[Application]) -> list[dict]:
        raw = [a.model_dump() for a in applications]
        probabilities = model.predict_proba(D.add_features(pd.DataFrame(raw)))[:, 1]
        now = datetime.now(timezone.utc).isoformat()
        records = [{"request_id": uuid4().hex, "ts": now, "model_version": meta["version"], "input": r, "score": float(p)}
                   for r, p in zip(raw, probabilities)]
        append(log_path, records)  # without this log there is nothing to monitor
        return [{"request_id": r["request_id"], "probability_of_default": r["score"]} for r in records]

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": meta["version"]}

    @app.get("/model")
    def model_info():
        return meta

    @app.post("/predict")
    def predict(application: Application):
        return {**score([application])[0], "model_version": meta["version"]}

    @app.post("/predict/batch")
    def predict_batch(batch: Batch):
        return {"model_version": meta["version"], "predictions": score(batch.applications)}

    @app.post("/explain")
    def explain(application: Application):
        x = D.add_features(pd.DataFrame([application.model_dump()]))
        row = model.contributions(x).iloc[0]
        ranked = row.drop("base").sort_values(key=abs, ascending=False)
        return {
            "model_version": meta["version"],
            "probability_of_default": float(model.predict_proba(x)[0, 1]),
            "base_log_odds": float(row["base"]),
            "contributions": [{"feature": f, "log_odds": float(v), "effect": "raises risk" if v > 0 else "lowers risk"}
                              for f, v in ranked.items()],
            "note": "Describes the model, not causes. Not a legal adverse action notice.",
        }

    @app.post("/outcomes")
    def outcomes(payload: Outcomes):
        known = set(read_log(log_path).request_id) if log_path.exists() else set()
        accepted = [o.model_dump() for o in payload.outcomes if o.request_id in known]
        append(outcomes_path, accepted)
        return {"accepted": len(accepted), "unknown_request_ids": [o.request_id for o in payload.outcomes if o.request_id not in known]}

    @app.get("/monitoring")
    def monitoring():
        """PSI on logged inputs and, once enough outcomes have arrived, calibration and AUC."""
        log = read_log(log_path) if log_path.exists() else pd.DataFrame(columns=["model_version"])
        log = log[log.model_version == meta["version"]]
        report = {"model_version": meta["version"], "n_predictions": len(log), "n_outcomes": 0,
                  "inputs": "insufficient_data", "outcomes": "insufficient_data"}
        if len(log) >= MIN_MONITOR:
            report["inputs"] = input_report(artifact["reference"], log).round(4).to_dict("index")
        if len(log) and outcomes_path.exists():
            rows = [json.loads(line) for line in outcomes_path.read_text().splitlines()]
            labels = pd.DataFrame(rows, columns=["request_id", "default"]).drop_duplicates("request_id", keep="last")
            joined = log.merge(labels, on="request_id")
            report["n_outcomes"] = len(joined)
            if len(joined) >= MIN_MONITOR and joined["default"].nunique() == 2:
                report["outcomes"] = outcome_report(joined.score, joined["default"], meta["baseline_auc"])
        return report

    return app


def __getattr__(name: str):  # lets `uvicorn beyond_the_notebook.serving:app` work without import-time side effects
    if name == "app":
        if not ARTIFACT.exists():
            raise RuntimeError("No model artifact. Run `make model` first.")
        return create_app(joblib.load(ARTIFACT))
    raise AttributeError(name)


if __name__ == "__main__":
    from beyond_the_notebook.serving import train_artifact as _train  # import path matters for unpickling

    print(_train()["metadata"])
