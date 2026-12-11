# Open questions and assumptions

## Assumptions
- Repo root is the existing `credit-drift-workshop` git repo; project name is `beyond-the-notebook` (pyproject). Rename the folder/remote if you want them to match.
- Dataset: Zenodo mirror of Lending Club (CC-BY-4.0, 167 MB), not the original Kaggle file (login required).
- Split: train 2012-01..2014-12, test 2015-01..2018-12, quarterly. Window choice is mine, not tuned.
- Random-split AUCs appear in REPORT.md only as a *reference* to show the notebook-vs-temporal gap, never as an evaluation.
- `REPORT.md` is at the repo root, as the task requested (CLAUDE.md lists `docs/`).

## Open questions
1. ~~Which drift direction?~~ Decided: option 4 (real censoring finding + labeled synthetic drift). Implemented in `censoring.py` and `synthetic.py`.
2. ~~Is the 2016Q2+ calibration jump real or label censoring?~~ Checked on the original Kaggle file (`data/raw/lc_original/`): strong evidence of right-censoring (36-month default rate 0.161 -> 0.224 between 2016Q1 and 2016Q2, exactly when issue+36 months crosses the data cut-off of ~2019Q1; 60-month rate flat; resolved share 84% -> 64%). REPORT.md updated (section 1b).
3. ~~Synthetic protected attributes?~~ Done (`synthetic_protected.py`, `compliance.py`). Decided: neutral defaults; students move `--income-logit` / `--zip-beta` (lab in `docs/EXERCISE_compliance.md`).

## Student material (point 2)
- Assumption: student notebooks use only the Zenodo data; block 2 reads a committed aggregate (`notebooks/assets/censoring_36m.csv`, no loan-level rows), so no Kaggle login is needed.
- Assumption: notebooks sample the training set (100-150 k) to stay fast; numbers differ slightly from REPORT.md.
- `ipykernel` added to dev dependencies so notebooks run in the devcontainer without extra installs.
- Open: Colab notebooks clone `feature/baseline-drift-compliance`; change `BRANCH` after merging to `main`.
- Decided: `notebooks/` holds the solved notebooks (markdown in Spanish); no `solutions/` folder. `01_baseline.ipynb` was removed as superseded.
- Decided: no exercises with TODOs. Students run the solved notebooks, change parameters and discuss the questions.
- Open: notebooks have not been run on Colab.

## Slides
- Decided: reveal.js vendored in `slides/` (works offline), own theme, no university logo.
- Decided: the presenter slide names no employer.
- Assumption: the presenter topics (ML in production, model monitoring, credit risk) were drafted for the author. Confirm them.
- Decided: the author approved publishing `slides/assets/foto.jpg` in the public repo.
- Open: QR code and Colab links point to the feature branch; change them after merging to `main` (see `slides/README.md`).
- Open: result numbers on the slides are copied by hand from the saved notebook outputs.
- Open: rehearse with the deck; 43 slides have not been timed.

## Blocks 5-7
- Added `fastapi`, `uvicorn`, `httpx2` (pinned). Served model drops geography, following the audit.
- Monitoring thresholds (PSI 0.10/0.25, O/E 0.80-1.25, AUC drop 0.05) are arbitrary teaching values.
- Decided: no LLM block; the case does not need it. Its 8 minutes went to blocks 5-6.
- Open: blocks 5-6 get 35 minutes in the agenda; rehearse.

## Block 4 (calibration) and renumbering
- Notebooks 04-06 became 05-07 and blocks were renumbered to match; older notes above use the previous numbering.
- Added `calibre==0.4.0` for `SmoothedIsotonicRegression` (decided by the author). It pulls `cvxpy` and solvers (about 130 MB) that this class does not use. Alternative if setup time matters: a ~20-line smoothed isotonic in `src/`.
- Agenda re-timed to fit 7 blocks (blocks 6-7 now 18 and 14 minutes). Rehearse on Colab and re-time.
- The 2014 calibration window may include unresolved 60-month loans in this file; the notebook says so.
- Open: the deck's result numbers for block 4 (O/E 1.25, 1.10, 2.30; 313 M USD) are copied by hand from the notebook output.
