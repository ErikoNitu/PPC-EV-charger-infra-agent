PY ?= .venv/bin/python
.PHONY: setup data train eval error-analysis run app test check stress
setup:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev,geo]"
FETCH ?= 0
data:        ## make data: pull latest data-vN release; make data FETCH=1: re-fetch from sources
	@if [ "$(FETCH)" = "1" ]; then PY=$(PY) bash scripts/fetch_all.sh; else bash scripts/pull_data.sh; fi
REAL := data/processed/palo_alto
SOURCE ?= $(if $(wildcard $(REAL)/site_hourly.parquet),$(REAL),synthetic)
DATA_DIR ?= $(if $(wildcard $(REAL)/site_hourly.parquet),data/processed,)
train:       ## tune on val, write outputs/model_a incl. the saved model (SOURCE defaults to real Palo Alto data when fetched)
	$(PY) -m gridsight.models.train --source $(SOURCE)
eval:        ## final train+val fit, evaluate vs baselines on test (run make train first)
	$(PY) -m gridsight.models.evaluation --source $(SOURCE)
error-analysis: ## GRI-30: val error analysis + calendar fix -> reports/error_analysis_GRI-30.md, then one test run per variant
	$(PY) -m gridsight.models.error_analysis --source synthetic_stress --out outputs/error_analysis
	$(PY) -m gridsight.models.evaluation --source synthetic_stress --out outputs/error_analysis/before
	$(PY) -m gridsight.models.evaluation --source synthetic_stress --out outputs/error_analysis/after
	$(PY) -m gridsight.models.error_analysis --test-dir outputs/error_analysis
run:         ## real-data pipeline when data/processed exists (make data FETCH=1), else the synthetic stub
	$(PY) -m gridsight.run --city bucharest --date 2025-06-12 $(if $(DATA_DIR),--data-dir $(DATA_DIR),)
app:         ## make app: Streamlit UI; creates synthetic demo outputs first if any file the app reads is missing
	@(test -f outputs/site_assessment.parquet && test -f outputs/schedule.csv && test -f outputs/grid_check_result.csv && test -f outputs/decision_log.json && test -f outputs/review_queue.json) || $(PY) -m app.demo_outputs
	$(PY) -m streamlit run app/main.py
test:
	$(PY) -m pytest -q
check:
	$(PY) -m ruff check . && $(PY) -m pytest -q
