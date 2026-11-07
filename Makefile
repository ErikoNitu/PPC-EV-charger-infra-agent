PY ?= .venv/bin/python
.PHONY: setup data train eval run app test check stress
setup:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
FETCH ?= 0
data:        ## make data: pull latest data-vN release; make data FETCH=1: re-fetch from sources
	@if [ "$(FETCH)" = "1" ]; then PY=$(PY) bash scripts/fetch_all.sh; else bash scripts/pull_data.sh; fi
SOURCE ?= synthetic
train:       ## tune on val, write outputs/model_a (SOURCE=synthetic or a dir with site_hourly.parquet)
	$(PY) -m gridsight.models.train --source $(SOURCE)
eval:        ## final train+val fit, evaluate vs baselines on test (run make train first)
	$(PY) -m gridsight.models.evaluation --source $(SOURCE)
run:
	$(PY) -m gridsight.run --city bucharest --date 2025-06-12
app:         ## make app: Streamlit UI; creates synthetic demo outputs first if any file the app reads is missing
	@(test -f outputs/site_assessment.parquet && test -f outputs/schedule.csv && test -f outputs/grid_check_result.csv && test -f outputs/decision_log.json && test -f outputs/review_queue.json) || $(PY) -m app.demo_outputs
	$(PY) -m streamlit run app/main.py
test:
	$(PY) -m pytest -q
check:
	$(PY) -m ruff check . && $(PY) -m pytest -q
