.PHONY: setup data baseline censoring synthetic compliance model serve test clean

# scripts only save figures; notebooks keep inline plots
export MPLBACKEND = Agg

setup:  ## Install dependencies and download data
	uv sync
	uv run python scripts/download_data.py

data:  ## Download + verify the dataset (~167 MB)
	uv run python scripts/download_data.py

baseline: data  ## Train baselines with a temporal split, write reports/
	uv run python -m beyond_the_notebook.baseline

censoring:  ## Part A: label-censoring check on the original Kaggle file (manual download, see README)
	uv run python -m beyond_the_notebook.censoring

synthetic:  ## Part B: SYNTHETIC drift injected into the clean 2015 window (needs the Kaggle file)
	uv run python -m beyond_the_notebook.synthetic

compliance:  ## Compliance exercise on SYNTHETIC protected attributes (Kaggle file preferred, Zenodo fallback)
	uv run python -m beyond_the_notebook.compliance

model: data  ## Train and save the served model artifact
	uv run python -m beyond_the_notebook.serving

serve:  ## Serve the model on http://localhost:8000/docs
	uv run uvicorn beyond_the_notebook.serving:app --port 8000

test:
	uv run pytest -q

clean:
	rm -rf reports/figures/*.png reports/*.csv reports/*.json
