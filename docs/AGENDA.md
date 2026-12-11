# Beyond the Notebook: agenda and learning objectives (4 hours)

**Audience:** university students who know basic ML (train/test split, logistic regression, boosting).
**Case:** credit scoring on public data (Lending Club). Protected attributes and one drift scenario are **synthetic** and labeled as such. Compliance content is educational, **not legal advice**.

## By the end, a student can
1. Evaluate a model with a temporal split and report metrics per period.
2. Check whether labels are mature before interpreting a performance change.
3. Explain what input monitoring (PSI) detects and what only outcome monitoring detects.
4. Tell ranking from calibration, measure the gap with O/E, and recalibrate on a recent, mature window.
5. Test for proxy discrimination, use SHAP to see where a protected attribute leaks, and separate information *leakage* from adverse *impact*.
6. Name what still has to exist between a notebook and a production system.

## Schedule

| time | block | material | status |
|---|---|---|---|
| 8:00–8:15 | Why models fail silently; the case study; setup check | `slides/` | slides ready |
| 8:15–8:50 | **1. Evaluate the way the model will be used** | `01_temporal_baseline` | notebook ready |
| 8:50–9:20 | **2. Drift, or labels not ready?** | `02_label_censoring` | notebook ready |
| 9:20–9:55 | **3. What monitoring can and cannot see** (synthetic drift) | `03_drift_monitoring` | notebook ready |
| 9:55–10:05 | Break | | |
| 10:05–10:35 | **4. Calibrate the probabilities** | `04_calibration` | notebook ready |
| 10:35–11:20 | **5. Proxy discrimination audit, with SHAP** (synthetic attributes) | `05_compliance_audit` | notebook ready |
| 11:20–11:38 | **6. From notebook to service** | `06_serving_api` | notebook ready |
| 11:38–11:52 | **7. Monitoring the service** (synthetic scenarios) | `07_production_monitoring` | notebook ready |
| 11:52–12:00 | Wrap-up and questions | `slides/` | slides ready |

`00_EDA` is optional pre-work (data exploration); it is not scheduled. Adding block 4 shortened blocks 1-3 and 5-7: rehearse on Colab and re-time.

## Block questions (the hook for each)
1. "Your notebook says 0.66. What will production say?"
2. "Defaults jumped 40 % in one quarter. Do you retrain?"
3. "Every input looks stable. Is the model fine?"
4. "AUC did not move. Are the probabilities still true?"
5. "We never gave it the protected attribute. Is that enough?"

## Before the session
- Preferred: Google Colab (nothing to install). Alternative: devcontainer.
- Nobody needs a Kaggle account: block 2 uses an aggregate table (`notebooks/assets/censoring_36m.csv`).
- Rehearse once on Colab and time every notebook.
