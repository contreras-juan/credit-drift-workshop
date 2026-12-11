# Beyond the Notebook

Workshop case study (Universidad Javeriana, 4 h): how a credit-scoring model goes from a notebook to production, and why it fails silently.
This repo covers **Part 1**: a temporal baseline, drift measurement, and a compliance review of features. Part 2 adds a small serving API and production monitoring.

## Data
[Lending Club "granting model" dataset](https://zenodo.org/records/11295916) (Zenodo, CC-BY-4.0, 1.35 M resolved loans, 2007–2018, 167 MB),
a cleaned application-time subset of the public Lending Club data. No client or company data is used.

## Run
One command (needs [uv](https://docs.astral.sh/uv/)):

```bash
make setup baseline
```

- **Devcontainer:** open the folder in VS Code → "Reopen in Container" (runs `make setup`), then `make baseline`.
- **Colab:** clone the repo, open any notebook in `notebooks/` and run all.
- **No network?** `scripts/download_data.py` fails loudly and tells you which file to place at `data/raw/LC_loans_granting_model_dataset.csv` (md5 is checked).

Outputs: `reports/auc_by_quarter.csv`, `reports/psi.csv`, `reports/summary.json`, `reports/figures/*.png`. Findings: [REPORT.md](REPORT.md).

## Original file (needed for `make censoring` / `make synthetic`)
Kaggle requires a login, so this step is manual: download `archive.zip` from
<https://www.kaggle.com/datasets/wordsforthewise/lending-club>, extract `accepted_2007_to_2018Q4.csv.gz` to
`data/raw/lc_original/`. Then `make censoring synthetic`.

- `make censoring` (real data): shows that the apparent 2016 default-rate jump is label censoring, and evaluates only matured cohorts.
- `make synthetic`: injects **synthetic** drift (clearly labeled in code, CSVs and figures) to demonstrate drift tooling. Not a real finding.
- `make compliance`: audit with **synthetic** protected attributes (`synth_*`, fabricated, see `synthetic_protected.py`): proxy test, adverse impact ratio, per-group accuracy, cost of removing proxies. Educational screening, not legal advice. Uses the Kaggle file if present, else the Zenodo extract. Parameters are movable from the CLI; student lab in [docs/EXERCISE_compliance.md](docs/EXERCISE_compliance.md).

## Serve the model
```bash
make model serve    # then open http://localhost:8000/docs
```
| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness and model version |
| `GET /model` | training window, features, base rate, baseline AUC |
| `POST /predict` | score one application, returns a `request_id` |
| `POST /predict/batch` | score up to 1000 applications |
| `POST /explain` | per-feature contributions (describes the model; not a legal adverse action notice) |
| `POST /outcomes` | report what happened later: `{"outcomes": [{"request_id": "...", "default": 0}]}` |
| `GET /monitoring` | PSI on logged inputs; calibration and AUC once 200+ outcomes arrive |

Predictions and outcomes are logged to `artifacts/` (git-ignored). Re-run `make model` after pulling changes. Workshop demo only: no authentication, no rate limiting.

## Slides
```bash
make slides    # then open http://localhost:8123 (press S for speaker notes)
```
Or open `slides/index.html` directly. Editing and PDF export: [slides/README.md](slides/README.md).

## Layout
```
scripts/download_data.py   download + checksum
src/beyond_the_notebook/   data.py (split, features) · baseline.py · drift.py (PSI)
notebooks/                 one solved notebook per workshop block (explanations in Spanish)
slides/                    reveal.js deck (Spanish), works offline
docs/                      agenda, learning objectives, lab notes, open questions
tests/                     unit tests (PSI, synthetic injection)
```
