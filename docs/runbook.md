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
Read `epoch_bench.json`: `train_seconds_per_epoch` is one training epoch and `scoring_seconds` the cost of scoring the validation, calibration and test sets once (`seconds_per_epoch` is the two together, so it overstates an epoch); a run costs its epochs times the first plus one scoring per evaluation, and `resume_ok` must be true. Training budgets are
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
has just trained and writes `preds_temporal.jsonl.gz` (compressed: 20 MB, not 232) and `temporal_info.json` into its own folder (switch off with
`--no-temporal`; it needs `data/external/ot/warn_<old>.parquet` and `warn_<new>.parquet`). Collect and compare with the
disease-blind priors on any machine, no checkpoints needed:
```bash
python -m polarity.experiments.prospective_models --cells <run folders> --bench data/releases/<release>
```
Weights are deleted when a run finishes (`checkpoints.keep: none` in `config/training.yaml`); pass
`--keep-checkpoints best` for the runs a diagnostic needs. Every results folder carries a `provenance.json` binding it to
the release it was computed on, and a folder never accepts results from a different release.

## 5. LLM probe
One model per command; a stopped run is rerun with the same command and skips every regime that is finished.
```bash
python -m polarity.models.llm.probe check                          # GPU, libraries, Hugging Face access (accept MedGemma's terms first)
python -m polarity.models.llm.probe plan --n-pairs 600             # prompts and GPU hours, from the speeds in config/llm.yaml
python -m polarity.models.llm.probe run --models qwen3_8b --out-dir results/<release>/llm_probe
python -m polarity.models.llm.probe analyze --out-dir results/<release>/llm_probe
```
It loads each model on the local GPU with `transformers` and reads the exact Yes/No probabilities; `--engine vllm` (Linux only,
installed separately) is faster but sees only the 20 likeliest tokens, so use one engine for every model in a table. On out of
memory lower `--batch-size`. Each run writes `timing.json` (engine, GPU, prompts per second, prompts it could not score) next to
its predictions: task L1 copies the speeds into `config/llm.yaml`, where they are placeholders until then.

## Optional: running a notebook on Google Colab
The notebooks in `notebooks/` run on Colab with no set-up beyond opening them: File > Open notebook > GitHub, repository
`dmunish/deep-learning`, the branch or tag you were told to use, then the notebook. Choose a GPU runtime (Runtime > Change
runtime type) and run the cells from the top.
- The first code cell (set-up) mounts Google Drive, clones the repository into `My Drive/polarity`, and installs it. Colab wipes its own disk when a session ends and keeps Drive, so the repository, the downloaded data and every result live there, and a rerun carries on where the last one stopped. The clone stays at the commit it was made at; to change it, delete the folder or ask whoever gave you the notebook.
- The data comes from the public GitHub release `data-1.0` with a plain download (no `gh`, no login), and is checked against its hashes.
- Colab disconnects idle sessions and ends long ones. Rerun the notebook from the top after a reconnect: finished runs are skipped. A run that was cut off mid-way restarts from its last saved epoch.
- Send results back as a link to the archive the last cell prints (it is in `My Drive/polarity/`), with its sha256. The preflight cell prints the GPU's name; say which one you had, because the speeds depend on it.
- Run the cells in this order: `a2.ipynb` first (it measures speed and settles the training budget), then a smoke run of `kge.ipynb` and `twotower.ipynb` (set `PRESET = "smoke"` / `EPOCHS = 1` in their first cell). `kge.ipynb` refuses a full run until the budget is settled.

## Optional: running a task on Modal
`tools/modal_run.py` runs a task on a rented GPU and brings the results back; nothing else in the repository depends on it. It
clones the pushed branch at the commit you have checked out, pulls release 1.0 from GitHub and runs the commands above.
```bash
modal run tools/modal_run.py --task plan        # worst-case cost of each task; no cloud call
modal run tools/modal_run.py --task selftest    # CPU only: build the image, pull the data, preflight (cents)
modal run tools/modal_run.py --task bench       # one epoch at the full preset on five GPU types: seconds and dollars per epoch
modal run tools/modal_run.py --task a2 --gpus L4
python -m polarity.results unpack modal_results/<archive>
```
Each task has a hard time limit and `--max-usd` refuses a task whose worst case costs more. Push before running: the container
sees only what is on the remote.

## 6. After any run
`make status` regenerates `docs/status/` from `plan/`; mark the task `done` in `plan/plan.yaml` with its evidence files.
