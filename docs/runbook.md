# Runbook: the GPU runs

All commands use the active release (`config/project.yaml: benchmark_version`) and write to `results/<release>/`.
On the machine that does the work, point the code at your storage with environment variables, never by editing files (the steps for each task are in `docs/status/HOWTO.md`, generated from `plan/plan.yaml`):

```bash
export POLARITY_DATA_DIR=/path/to/data
export POLARITY_RESULTS_DIR=/path/to/results
python -m polarity.data.hub pull        # or copy data/releases/<release>/ and run `hub verify`
```

## 1. Cost gate (about 10 minutes)
```bash
python -m polarity.models.kge.cli epoch-bench --preset full --device cuda --cu-per-hour <your CU/hr>
```
Read `epoch_bench.json`: `seconds_per_epoch` sizes every later step and `resume_ok` must be true. Training budgets are
presets in `config/training.yaml` (`smoke`, `pilot`, `full`); results record which preset produced them.

## 2. Negative-sampling grid and the decision gate
```bash
python -m polarity.models.kge.cli grid     --preset full --stage 1 --device cuda
python -m polarity.models.kge.cli grid     --preset full --stage 2 --seeds 42 43 44 --device cuda
python -m polarity.models.kge.cli proposed --preset full --seeds 42 43 44 --device cuda
python -m polarity.models.kge.cli heads    --preset full --device cuda
python -m polarity.models.kge.cli aggregate --out <results>/neg_sampling_grid/stage2
python -m polarity.eval.decision_gate --test <stage2 grid_results.csv> <proposed grid_results.csv> --cal <the matching _cal.csv files>
```
Cells are resumable (rerun the same command after a disconnect). The gate rule is pre-registered in
`polarity/eval/decision_gate.py`; do not change it after seeing results.

## 3. Two-tower (cold drugs)
```bash
for v in ind_only joint_contra decoupled; do
  python -m polarity.models.twotower train --split cold_drug_tanimoto --variant $v --seeds 42 43 44 --device cuda
done
```

## 4. Temporal test for the deep models
Nothing extra to run on the GPU: every KGE and two-tower run scores the Open Targets temporal queries with the model it
has just trained and writes `preds_temporal.jsonl` and `temporal_info.json` into its own folder (switch off with
`--no-temporal`; it needs `data/external/ot/warn_<old>.parquet` and `warn_<new>.parquet`). Collect and compare with the
disease-blind priors on any machine, no checkpoints needed:
```bash
python -m polarity.experiments.prospective_models --cells <run folders> --bench data/releases/<release>
```
Weights are deleted when a run finishes (`checkpoints.keep: none` in `config/training.yaml`); pass
`--keep-checkpoints best` for the runs a diagnostic needs. Every results folder carries a `provenance.json` binding it to
the release it was computed on, and a folder never accepts results from a different release.

## 5. LLM probe
```bash
python -m polarity.models.llm.modal_probe preflight   # Hugging Face access, measured prices -> config/llm.yaml
python -m polarity.models.llm.modal_probe run --dry-run
python -m polarity.models.llm.modal_probe run
python -m polarity.models.llm.modal_probe analyze
```
Prices and throughput in `config/llm.yaml` are placeholders until L1 has measured them. The probe script is being made to run on any single GPU machine (task E11); the commands below are replaced then.

## 6. After any run
`make status` regenerates `docs/status/` from `plan/`; mark the task `done` in `plan/plan.yaml` with its evidence files.
