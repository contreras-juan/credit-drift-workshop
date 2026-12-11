# Beyond the Notebook: agenda and learning objectives (4 hours)

**Audience:** university students who know basic ML (train/test split, logistic regression, boosting).
**Case:** credit scoring on public data (Lending Club). Protected attributes and one drift scenario are **synthetic** and labeled as such. Compliance content is educational, **not legal advice**.

## By the end, a student can
1. Evaluate a model with a temporal split and report metrics per period.
2. Check whether labels are mature before interpreting a performance change.
3. Explain what input monitoring (PSI) detects and what only outcome monitoring detects.
4. Test for proxy discrimination and separate information *leakage* from adverse *impact*.
5. Name what still has to exist between a notebook and a production system.

## Schedule

| min | block | material | status |
|---|---|---|---|
| 0:00–0:20 | Why models fail silently; the case study; setup check | slides | to do |
| 0:20–1:00 | **1. Evaluate the way the model will be used** | `01_temporal_baseline` | notebook ready |
| 1:00–1:35 | **2. Drift, or labels not ready?** | `02_label_censoring` | notebook ready |
| 1:35–2:15 | **3. What monitoring can and cannot see** (synthetic drift) | `03_drift_monitoring` | notebook ready |
| 2:15–2:30 | Break | | |
| 2:30–3:15 | **4. Proxy discrimination audit** (synthetic attributes) | `04_compliance_audit` | notebook ready |
| 3:15–3:35 | **5. From notebook to service** | `05_serving_api` | notebook ready |
| 3:35–3:50 | **6. Monitoring the service** (synthetic scenarios) | `06_production_monitoring` | notebook ready |
| 3:50–4:00 | Wrap-up and questions | slides | to do |

## Block questions (the hook for each)
1. "Your notebook says 0.66. What will production say?"
2. "Defaults jumped 40 % in one quarter. Do you retrain?"
3. "Every input looks stable. Is the model fine?"
4. "We never gave it the protected attribute. Is that enough?"

## Before the session
- Preferred: Google Colab (nothing to install). Alternative: devcontainer.
- Nobody needs a Kaggle account: block 2 uses an aggregate table (`notebooks/assets/censoring_36m.csv`).
- Rehearse once on Colab and time every notebook.
