PY ?= .venv/bin/python
.PHONY: setup data train eval run app test check
setup:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
data:        ## placeholder until fetchers land (issues D1-D9)
	@echo "data: not implemented yet (synthetic fallback in use)"
train:
	@echo "train: not implemented yet"
eval:
	@echo "eval: not implemented yet"
run:
	$(PY) -m gridsight.run --city bucharest --date 2025-06-12
app:
	@echo "app: not implemented yet"
test:
	$(PY) -m pytest -q
check:
	$(PY) -m ruff check . && $(PY) -m pytest -q
