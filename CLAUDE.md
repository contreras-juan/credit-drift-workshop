# Beyond the Notebook

Workshop material (4 hours) for a guest lecture at Universidad Javeriana.
Topic: what it takes to move an ML model from a notebook to production, and why models fail silently.
Case study: credit scoring on public data, showing (1) temporal drift and (2) compliance review of sensitive features and proxies.

Audience: university students with basic ML knowledge. The author is a senior ML engineer, so skip fundamentals when talking to the author, but write learner-facing material for students.

## Hard rules
- Public or synthetic data only. Never reference any real client, employer or proprietary detail in code, data, docs or commit messages.
- Any synthetic column (e.g. protected attributes added for the compliance exercise) must be clearly labeled as synthetic in code, docs and notebooks.
- Everything must run in Google Colab or the devcontainer with one command (`make setup`). Setup must take under 10 minutes.
- If a download or network call is blocked, report it and say which file is needed. Do not work around the block.
- Do not claim legal conclusions. Compliance material is educational and must say it is not legal advice.

## Structure
- `scripts/` data download and preparation
- `src/` reusable code (features, training, evaluation, monitoring)
- `notebooks/` student-facing labs, one per workshop block
- `solutions/` full reference solutions
- `tests/` checks that validate student exercises and the pipeline
- `docs/` agenda, learning objectives, REPORT.md

## Commands
- `make setup` install dependencies and download data
- `make baseline` train baseline models with a temporal split
- `make test` run tests

## Conventions
- Always use a temporal split, never a random one, for evaluation.
- Report metrics per time period, not only a global number.
- Build the full reference solution first, then derive exercises by removing parts and leaving TODOs with tests.
- Keep notebooks short and each focused on one learning objective.
- Pin dependency versions. Fix random seeds.
- Prefer simple, readable code over clever code: students will read it.

## Working agreement
- Work in the order given by the task. Stop at each checkpoint and show results before continuing.
- If a result does not support the planned narrative (e.g. drift is not visible), say so and propose alternatives instead of forcing it.
- Ask before downloading anything over 500 MB or adding a heavy dependency.
- Keep a running list of open questions and assumptions in `docs/OPEN_QUESTIONS.md`.