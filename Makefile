.PHONY: setup doctor download train resume report test lint notebook export-results

setup:
	bash scripts/setup.sh
doctor:
	.venv/bin/disaster-tweets doctor
download:
	.venv/bin/disaster-tweets download
train:
	bash scripts/run.sh
resume:
	bash scripts/run.sh --resume
report:
	.venv/bin/disaster-tweets report
test:
	.venv/bin/python -m pytest -q
lint:
	.venv/bin/ruff check src tests scripts
	.venv/bin/ruff format --check src tests scripts
notebook:
	.venv/bin/jupyter lab notebooks/01_experiment_walkthrough.ipynb
export-results:
	.venv/bin/python scripts/export_results.py
