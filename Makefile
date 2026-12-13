PYTHON ?= python
DATA_DIR ?= data
RESULTS_DIR ?= results

.PHONY: test verify-data sets splits matched-pairs baselines eval common-support figures clean

test:
	$(PYTHON) -m pytest tests/

verify-data:
	$(PYTHON) -m src.data.gate2_manifest --data-dir $(DATA_DIR) --verify $(RESULTS_DIR)/gate2_manifest.json

sets:
	$(PYTHON) -m src.data.build_sets --subgraph-dir $(DATA_DIR)/drug_centric_subgraph

splits:
	$(PYTHON) -m src.data.build_splits --subgraph-dir $(DATA_DIR)/drug_centric_subgraph --out-dir $(DATA_DIR) --sets $(DATA_DIR)/harm_benefit_sets.parquet

matched-pairs:
	$(PYTHON) -m src.data.build_matched_pairs --sets $(DATA_DIR)/harm_benefit_sets.parquet --splits $(DATA_DIR)/splits_v1.parquet --train-subgraph $(DATA_DIR)/train_subgraph

baselines:
	$(PYTHON) -m src.models.baselines --data-dir $(DATA_DIR) --harm-tiers 1 2 3 --out-dir $(RESULTS_DIR)/preds --out-csv $(RESULTS_DIR)/baselines.csv

eval:
	$(PYTHON) -m src.eval.run --data-dir $(DATA_DIR) --predictions $(RESULTS_DIR)/preds/*.jsonl --harm-tiers 1 2 3 --breakdown area degree --out-csv $(RESULTS_DIR)/eval.csv

common-support:
	$(PYTHON) -m src.eval.common_support --data-dir $(DATA_DIR) --predictions $(RESULTS_DIR)/preds/*.jsonl $(RESULTS_DIR)/preds/probe/*.jsonl

figures:
	$(PYTHON) -m src.eval.make_figures --results-dir $(RESULTS_DIR)

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for pat in ('.pytest_cache', '**/__pycache__', '*.egg-info') for p in pathlib.Path('.').glob(pat)]"
