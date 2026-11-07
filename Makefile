PY ?= .venv/bin/python
.PHONY: setup data train eval run app test check stress
setup:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
FETCH ?= 0
data:        ## make data: pull latest data-vN release; make data FETCH=1: re-fetch from sources
	@if [ "$(FETCH)" = "1" ]; then PY=$(PY) bash scripts/fetch_all.sh; else bash scripts/pull_data.sh; fi
train:
	@echo "train: not implemented yet"
eval:
	@echo "eval: not implemented yet"
run:
	$(PY) -m gridsight.run --city bucharest --date 2025-06-12
app:         ## make app: Streamlit UI; creates synthetic demo output first if outputs/site_assessment.parquet is missing
	@test -f outputs/site_assessment.parquet || $(PY) -m app.demo_outputs
	$(PY) -m streamlit run app/main.py
test:
	$(PY) -m pytest -q
check:
	$(PY) -m ruff check . && $(PY) -m pytest -q
