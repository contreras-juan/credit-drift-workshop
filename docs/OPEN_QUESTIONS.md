# Open questions and assumptions

## Assumptions
- Repo root is the existing `credit-drift-workshop` git repo; project name is `beyond-the-notebook` (pyproject). Rename the folder/remote if you want them to match.
- Dataset: Zenodo mirror of Lending Club (CC-BY-4.0, 167 MB), not the original Kaggle file (login required).
- Split: train 2012-01..2014-12, test 2015-01..2018-12, quarterly. Window choice is mine, not tuned.
- Random-split AUCs appear in REPORT.md only as a *reference* to show the notebook-vs-temporal gap, never as an evaluation.
- `REPORT.md` is at the repo root, as the task requested (CLAUDE.md lists `docs/`).
- Notebook `notebooks/01_baseline.ipynb` was written but not executed end-to-end (no Jupyter here); the underlying `make baseline` was.

## Open questions
1. ~~Which drift direction?~~ Decided: option 4 (real censoring finding + labeled synthetic drift). Implemented in `censoring.py` and `synthetic.py`.
2. ~~Is the 2016Q2+ calibration jump real or label censoring?~~ Checked on the original Kaggle file (`data/raw/lc_original/`): strong evidence of right-censoring (36-month default rate 0.161 -> 0.224 between 2016Q1 and 2016Q2, exactly when issue+36 months crosses the data cut-off of ~2019Q1; 60-month rate flat; resolved share 84% -> 64%). REPORT.md updated (section 1b).
3. ~~Synthetic protected attributes?~~ Done (`synthetic_protected.py`, `compliance.py`). Decided: neutral defaults; students move `--income-logit` / `--zip-beta` (lab in `docs/EXERCISE_compliance.md`).
