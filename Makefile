PY ?= .venv/bin/python
.PHONY: setup data train eval error-analysis run app test check stress world-train world-eval world-demo world-sessions-train
setup:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev,geo]"
FETCH ?= 0
# OPCOM prices: internal use only. The public release workflow sets WITH_OPCOM=0.
WITH_OPCOM ?= 1
data:        ## make data: pull latest data-vN release; make data FETCH=1: re-fetch from sources
	@if [ "$(FETCH)" = "1" ]; then GRIDSIGHT_WITH_OPCOM=$(WITH_OPCOM) PY=$(PY) bash scripts/fetch_all.sh; else bash scripts/pull_data.sh; fi
REAL := data/processed/palo_alto
SOURCE ?= $(if $(wildcard $(REAL)/site_hourly.parquet),$(REAL),synthetic)
DATA_DIR ?= $(if $(wildcard $(REAL)/site_hourly.parquet),data/processed,)
train:       ## tune on val, write outputs/model_a incl. the saved model (SOURCE defaults to real Palo Alto data when fetched)
	$(PY) -m gridsight.models.train --source $(SOURCE)
WORLD_OUT ?= outputs/world_model
WORLD_DAYS ?= 64
WORLD_BACKEND ?= lightgbm
WORLD_DEVICE ?= auto
WORLD_WORKERS ?= 1
WORLD_EPOCHS ?= 300
WORLD_BATCH_SIZE ?= 2048
world-train:  ## neural backend supports CUDA; lightgbm remains the small CPU option
	$(PY) -m gridsight.extra.world_model train --out "$(WORLD_OUT)" --days $(WORLD_DAYS) --backend $(WORLD_BACKEND) --device $(WORLD_DEVICE) --workers $(WORLD_WORKERS) --epochs $(WORLD_EPOCHS) --batch-size $(WORLD_BATCH_SIZE)
world-eval:   ## compare the saved world model with a baseline on unseen simulated days
	$(PY) -m gridsight.models.evaluation --world-model "$(WORLD_OUT)" --world-device $(WORLD_DEVICE) --world-workers $(WORLD_WORKERS)
world-demo:   ## compare two action rollouts and verify their grid response against pandapower
	$(PY) -m gridsight.extra.world_model demo --out "$(WORLD_OUT)" --device $(WORLD_DEVICE)
WORLD_SESSIONS ?= data/processed/sessions_palo_alto.parquet
WORLD_SESSIONS_OUT ?= outputs/session_world_model
world-sessions-train: ## learn arrivals and joint dwell/energy proxies; validate using the existing chronological val split
	$(PY) -m gridsight.extra.world_model train-sessions --sessions "$(WORLD_SESSIONS)" --out "$(WORLD_SESSIONS_OUT)"
eval:        ## test-set evaluation, then the pipeline run, then rebuild reports/ (needs `make train` first)
	$(PY) -m gridsight.models.evaluation --source $(SOURCE)
	$(PY) -m gridsight.run --city bucharest --date 2025-06-12 $(if $(DATA_DIR),--data-dir $(DATA_DIR),)
	$(PY) -m gridsight.reports
error-analysis: ## M4 error analysis: synthetic stress frame, plus real Palo Alto data with the US calendar when fetched (long)
	$(PY) -m gridsight.models.error_analysis --source synthetic_stress --out outputs/error_analysis
	$(PY) -m gridsight.models.evaluation --source synthetic_stress --out outputs/error_analysis/before
	$(PY) -m gridsight.models.evaluation --source synthetic_stress --out outputs/error_analysis/after
	$(PY) -m gridsight.models.error_analysis --test-dir outputs/error_analysis
	@if [ "$(SOURCE)" != "synthetic" ]; then \
	  $(PY) -m gridsight.models.error_analysis --source $(SOURCE) --calendar calendar_us --out outputs/error_analysis_palo_alto --report reports/error_analysis_palo_alto.md && \
	  $(PY) -m gridsight.models.evaluation --source $(SOURCE) --out outputs/error_analysis_palo_alto/before && \
	  $(PY) -m gridsight.models.evaluation --source $(SOURCE) --out outputs/error_analysis_palo_alto/after && \
	  $(PY) -m gridsight.models.error_analysis --report reports/error_analysis_palo_alto.md --test-dir outputs/error_analysis_palo_alto; fi
run:         ## real-data pipeline when data/processed exists (make data FETCH=1), else the synthetic stub
	$(PY) -m gridsight.run --city bucharest --date 2025-06-12 $(if $(DATA_DIR),--data-dir $(DATA_DIR),)
app:         ## make app: Streamlit UI; first fills in missing outputs: real pipeline when data/processed exists (needs make train), else synthetic demo
	$(PY) -m app.prepare_outputs
	$(PY) -m streamlit run app/main.py
test:
	$(PY) -m pytest -q
check:
	$(PY) -m ruff check . && $(PY) -m pytest -q
stress:      ## make stress: every scenario in configs/scenarios/; make stress SCENARIO=nan_energy: one, with full output
	@if [ -n "$(SCENARIO)" ]; then $(PY) -m gridsight.stress $(SCENARIO); else \
	  for s in $$($(PY) -m gridsight.stress --list); do \
	    $(PY) -m gridsight.stress $$s > /dev/null; echo "$$s: exit $$?"; done; fi
