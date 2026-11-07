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
app:
	@echo "app: not implemented yet"
stress:      ## make stress SCENARIO=<name>: run one bad/missing-data scenario (see --list)
	@test -n "$(SCENARIO)" || { echo "usage: make stress SCENARIO=<name>  (names: $(PY) -m gridsight.stress --list)"; exit 2; }
	$(PY) -m gridsight.stress $(SCENARIO)
test:
	$(PY) -m pytest -q
check:
	$(PY) -m ruff check . && $(PY) -m pytest -q
