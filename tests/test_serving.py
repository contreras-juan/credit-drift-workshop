import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from beyond_the_notebook.baseline import LGBM
from beyond_the_notebook.monitoring import input_report, outcome_report, read_log
from beyond_the_notebook.serving import CATEGORICAL, FEATURES, D, create_app

APPLICATION = {"revenue": 60000, "dti_n": 18.0, "loan_amnt": 12000, "fico_n": 700, "experience_c": 1,
               "emp_length": "10+ years", "purpose": "credit_card", "home_ownership_n": "RENT"}


@pytest.fixture
def setup(tmp_path):
    rng = np.random.default_rng(0)
    raw = pd.DataFrame([APPLICATION] * 600)
    raw["revenue"] = rng.lognormal(11, 0.4, 600)
    train = D.add_features(raw)
    model = LGBM(D.NUMERIC, CATEGORICAL).fit(train, rng.integers(0, 2, 600))
    artifact = {"model": model, "reference": train[FEATURES], "metadata": {"version": "test", "baseline_auc": 0.65}}
    log = tmp_path / "log.jsonl"
    return TestClient(create_app(artifact, log)), artifact, log


def test_predicts_and_logs(setup):
    client, _, log = setup
    r = client.post("/predict", json=APPLICATION)
    assert r.status_code == 200 and 0 <= r.json()["probability_of_default"] <= 1
    assert len(read_log(log)) == 1


@pytest.mark.parametrize("change", [{"fico_n": 9000}, {"revenue": -1}, {"zip_code": "100xx"}])
def test_rejects_bad_input(setup, change):
    assert setup[0].post("/predict", json={**APPLICATION, **change}).status_code == 422


def test_unit_bug_is_accepted_but_monitoring_sees_it(setup):
    client, artifact, log = setup
    for _ in range(50):
        assert client.post("/predict", json={**APPLICATION, "revenue": 5000}).status_code == 200  # monthly, silently wrong
    assert input_report(artifact["reference"], read_log(log)).loc["revenue", "status"] == "ALERT"


def test_outcome_report_flags_underprediction():
    scores, defaults = [0.1] * 10, [1, 1] + [0] * 8
    assert outcome_report(scores, defaults, baseline_auc=0.5)["status"] == "ALERT"


def test_outcome_report_flags_ranking_loss_with_good_calibration():
    scores, defaults = [0.9, 0.1, 0.9, 0.1], [0, 1, 1, 0]
    assert outcome_report(scores, defaults, baseline_auc=0.65)["status"] == "ALERT"


def test_model_info(setup):
    assert setup[0].get("/model").json()["version"] == "test"


def test_batch_matches_single_and_ids_are_unique(setup):
    client = setup[0]
    single = client.post("/predict", json=APPLICATION).json()
    batch = client.post("/predict/batch", json={"applications": [APPLICATION] * 3}).json()["predictions"]
    assert all(p["probability_of_default"] == pytest.approx(single["probability_of_default"]) for p in batch)
    assert len({p["request_id"] for p in batch} | {single["request_id"]}) == 4
    assert client.post("/predict/batch", json={"applications": []}).status_code == 422


def test_explain_adds_up_to_the_prediction(setup):
    r = setup[0].post("/explain", json=APPLICATION).json()
    log_odds = r["base_log_odds"] + sum(c["log_odds"] for c in r["contributions"])
    assert 1 / (1 + np.exp(-log_odds)) == pytest.approx(r["probability_of_default"])


def test_outcomes_feed_monitoring(setup):
    client = setup[0]
    assert client.get("/monitoring").json()["inputs"] == "insufficient_data"
    preds = client.post("/predict/batch", json={"applications": [APPLICATION] * 250}).json()["predictions"]
    outcomes = [{"request_id": p["request_id"], "default": i % 2} for i, p in enumerate(preds)]
    r = client.post("/outcomes", json={"outcomes": outcomes + [{"request_id": "nope", "default": 1}]}).json()
    assert r == {"accepted": 250, "unknown_request_ids": ["nope"]}
    report = client.get("/monitoring").json()
    assert report["n_outcomes"] == 250 and report["inputs"]["revenue"]["status"] == "ALERT"
    assert report["outcomes"]["status"] == "ALERT"
