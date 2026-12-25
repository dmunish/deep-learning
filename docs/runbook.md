# Runbook: GPU, Colab and Modal steps

All commands use the active release (`config/project.yaml: benchmark_version`) and write to `results/<release>/`.
On Colab or Modal point the code at your storage with environment variables, never by editing files:

```bash
export POLARITY_DATA_DIR=/content/drive/MyDrive/polarity/data
export POLARITY_RESULTS_DIR=/content/drive/MyDrive/polarity/results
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

## 4. Deep models on the temporal test
```bash
python -m polarity.experiments.prospective_models --kind kge      --cells <cell dirs> --split warm --device cuda
python -m polarity.experiments.prospective_models --kind twotower --cells <cell dirs> --split warm
```
Checkpoints must be kept for this step (the pilot did not keep them).

## 5. LLM probe on Modal
```bash
python -m polarity.models.llm.modal_probe preflight   # Hugging Face access, measured prices -> config/llm.yaml
python -m polarity.models.llm.modal_probe run --dry-run
python -m polarity.models.llm.modal_probe run
python -m polarity.models.llm.modal_probe analyze
```
Prices and throughput in `config/llm.yaml` are placeholders until `preflight` has measured them.

## 6. After any run
`make status` regenerates `docs/status/` from `plan/`; mark the task `done` in `plan/plan.yaml` with its evidence files.
