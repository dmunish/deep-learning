PYTHON ?= python
DATA_DIR ?= data
RESULTS_DIR ?= results

.PHONY: v2-benchmark-v21 v2-external v2-external-extra v2-audit v2-symbolic v2-prospective v2-figures v2-mechanism v2-cpu-baselines v2-test v2-benchmark v2-mock v2-datasheet v2-diagnostics crc test verify-data sets splits matched-pairs baselines eval common-support figures clean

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

v2-test:
	$(PYTHON) -m pytest tests/v2

v2-mock:
	$(PYTHON) -m src.v2.mock --out-dir $(DATA_DIR)/mock_v2

v2-benchmark:
	$(PYTHON) -m src.v2.benchmark.build --data-dir $(DATA_DIR) --out-dir $(DATA_DIR)/benchmark_v2

# v2.1 sensitivity build (DEC-028): run `make v2-external v2-external-extra` first; never writes over benchmark_v2 (v2.0)
v2-benchmark-v21:
	$(PYTHON) -m src.v2.benchmark.build --data-dir $(DATA_DIR) --out-dir $(DATA_DIR)/benchmark_v2_1

v2-datasheet:
	$(PYTHON) -m src.v2.benchmark.datasheet

v2-diagnostics:
	$(PYTHON) -m src.v2.diagnostics.phase1 artifacts
	$(PYTHON) -m src.v2.diagnostics.phase1 paired-probe
	$(PYTHON) -m src.v2.diagnostics.phase1 dual-polarity

v2-mechanism:
	$(PYTHON) -m src.v2.mechanism --seeds 8

v2-cpu-baselines:
	$(PYTHON) -m src.v2.baselines_cpu --bench $(DATA_DIR)/benchmark_v2

v2-external-extra:
	$(PYTHON) -m src.v2.benchmark.external_fetch withdrawn
	$(PYTHON) -m src.v2.benchmark.external_fetch sidekick

v2-external:
	$(PYTHON) -m src.v2.benchmark.external_fetch all

v2-audit:
	$(PYTHON) -m src.v2.benchmark.label_audit

v2-symbolic:
	$(PYTHON) -m src.v2.symbolic_cpu --bench $(DATA_DIR)/benchmark_v2

v2-prospective:
	$(PYTHON) -m src.v2.prospective_cpu --bench $(DATA_DIR)/benchmark_v2

v2-figures:
	$(PYTHON) -m src.v2.reporting --results $(RESULTS_DIR) --out paper_v2/figures

paper-v2:
	$(PYTHON) -c "import typst; typst.compile('paper_v2/paper.typ', root='.', output='paper_v2/paper.pdf')"
