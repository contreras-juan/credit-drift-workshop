# Beyond the Notebook: agenda and learning objectives (4 hours)

**Audience:** university students who know basic ML (train/test split, logistic regression, boosting).
**Case:** credit scoring on public data (Lending Club). Protected attributes and one drift scenario are **synthetic** and labeled as such. Compliance content is educational, **not legal advice**.

## By the end, a student can
1. Evaluate a model with a temporal split and report metrics per period.
2. Check whether labels are mature before interpreting a performance change.
3. Explain what input monitoring (PSI) detects and what only outcome monitoring detects.
4. Test for proxy discrimination, use SHAP to see where a protected attribute leaks, and separate information *leakage* from adverse *impact*.
5. Name what still has to exist between a notebook and a production system.

## Schedule

| time | block | material | status |
|---|---|---|---|
| 8:00–8:15 | Why models fail silently; the case study; setup check | `slides/` | slides ready |
| 8:15–8:55 | **1. Evaluate the way the model will be used** | `01_temporal_baseline` | notebook ready |
| 8:55–9:30 | **2. Drift, or labels not ready?** | `02_label_censoring` | notebook ready |
| 9:30–10:05 | **3. What monitoring can and cannot see** (synthetic drift) | `03_drift_monitoring` | notebook ready |
| 10:05–10:20 | Break | | |
| 10:20–11:15 | **4. Proxy discrimination audit, with SHAP** (synthetic attributes) | `04_compliance_audit` | notebook ready |
| 11:15–11:35 | **5. From notebook to service** | `05_serving_api` | notebook ready |
| 11:35–11:50 | **6. Monitoring the service** (synthetic scenarios) | `06_production_monitoring` | notebook ready |
| 11:50–12:00 | Wrap-up and questions | `slides/` | slides ready |

## Block questions (the hook for each)
1. "Your notebook says 0.66. What will production say?"
2. "Defaults jumped 40 % in one quarter. Do you retrain?"
3. "Every input looks stable. Is the model fine?"
4. "We never gave it the protected attribute. Is that enough?"

## Before the session
- Preferred: Google Colab (nothing to install). Alternative: devcontainer.
- Nobody needs a Kaggle account: block 2 uses an aggregate table (`notebooks/assets/censoring_36m.csv`).
- Rehearse once on Colab and time every notebook.
