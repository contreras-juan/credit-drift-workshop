"""Train a versioned model artifact and serve it over HTTP.

    python -m beyond_the_notebook.serving          # train and save artifacts/model.joblib
    uvicorn beyond_the_notebook.serving:app        # serve it

The served model has NO geography features: the audit showed they add no accuracy and act as proxies.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from . import data as D
from .baseline import LGBM, SEED

ARTIFACT = D.ROOT / "artifacts" / "model.joblib"
LOG = D.ROOT / "artifacts" / "predictions.jsonl"
CATEGORICAL = [c for c in D.CATEGORICAL if c not in D.GEO]
FEATURES = D.NUMERIC + CATEGORICAL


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
    train, _ = D.temporal_split(D.load(), "2012-01", "2014-12")
    train = train.sample(min(sample, len(train)), random_state=SEED)
    artifact = {
        "model": LGBM(D.NUMERIC, CATEGORICAL).fit(train, train[D.TARGET]),
        "reference": train[FEATURES].copy(),  # what monitoring compares against
        "metadata": {
            "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
            "train_window": ["2012-01", "2014-12"],
            "n_train": len(train),
            "train_default_rate": float(train[D.TARGET].mean()),
            "features": FEATURES,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return artifact


def create_app(artifact: dict, log_path: Path | None = LOG) -> FastAPI:
    app = FastAPI(title="Credit scoring (workshop demo)")
    model, meta = artifact["model"], artifact["metadata"]

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": meta["version"]}

    @app.post("/predict")
    def predict(application: Application):
        raw = application.model_dump()
        x = D.add_features(pd.DataFrame([raw]))
        p = float(model.predict_proba(x)[0, 1])
        if log_path:  # without this log there is nothing to monitor
            record = {"ts": datetime.now(timezone.utc).isoformat(), "model_version": meta["version"], "input": raw, "score": p}
            with log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
        return {"probability_of_default": p, "model_version": meta["version"]}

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
