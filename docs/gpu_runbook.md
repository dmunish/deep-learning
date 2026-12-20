# GPU / Colab / Modal runbook (everything here is *not yet run*)

Run from the repo root on Colab (T4/L4/A100) with `pip install -r requirements.txt torch rdkit scipy matplotlib`.
Order matters: each step's output feeds the next, and Step 3 decides what the paper claims.

## 0. Prerequisites (CPU, minutes) -- already done on the dev machine
External data (DrugCentral, SIDER, KEGG, Open Targets warnings) is fetched by `python -m src.v2.benchmark.external_fetch all` into
`data/external/` (gitignored; the 1.4 GB DrugCentral dump is the slow part). Re-run it on Colab only if you rebuild there; otherwise
copy `data/benchmark_v2/` plus `data/external/ot/` to Drive.
1. `python -m src.v2.benchmark.build --data-dir data --out-dir data/benchmark_v2` (about 2 min). Already built locally; rebuild after adding `data/external/*.csv`.
2. Copy `data/benchmark_v2/` to Drive. Do not commit it (parquet is gitignored). `manifest.json` carries sha256 for every file:
   `python -m src.v2.benchmark.build --verify --out-dir data/benchmark_v2`.

## 1. Cost gate (about 10 min)
`python -m src.v2.kge.cli epoch-bench --bench data/benchmark_v2 --device cuda --cu-per-hour <your CU/hr>`
Read `results/neg_sampling_grid/epoch_bench.json`: `cu_for_100_epochs` tells you how many cells you can afford. `resume_ok` must be true.
If a cell would exceed budget, lower `--epochs` or `--dim` (the grid code is resumable per epoch, so Colab disconnects are fine; rerun the same command).

## 2. Small grid -> decision gate (the step that decides the paper)
```
python -m src.v2.kge.cli grid --bench data/benchmark_v2 --stage 1 --device cuda          # ~30 cells, 1 seed
python -m src.v2.kge.cli grid --bench data/benchmark_v2 --stage 2 --seeds 42 43 44 --device cuda
python -m src.v2.kge.cli proposed --bench data/benchmark_v2 --seeds 42 43 44 --device cuda
python -m src.v2.kge.cli aggregate --out results/neg_sampling_grid/stage2
python -m src.v2.decision_gate \
    --test results/neg_sampling_grid/stage2/grid_results.csv results/neg_sampling_grid/proposed/grid_results.csv \
    --cal  results/neg_sampling_grid/stage2/grid_results_cal.csv results/neg_sampling_grid/proposed/grid_results_cal.csv
```
`results/decision_gate.json` verdict is either `keep_proposed_as_primary` or `report_as_negative_or_partial`. The rule is pre-registered in
`src/v2/decision_gate.py`; do not change it after looking. **If the verdict is negative, stop spending on the curriculum loss** and go to Step 5
(the paper then leads with the mechanism and shortcut audit).

Run the same grid on the other splits you want in the paper (`--split warm`, `cold_drug_umap`, `cold_drug_target_atc`, `double_cold`).
Mandatory columns in every table: `hits_at_10`, `polarity_auroc`, `sc_matched_degree`, `sc_matched_n_ind` (warm only), `sc_within_drug`, `harm_at_10`.

## 3. Heads and diagnostics
`python -m src.v2.kge.cli heads --bench data/benchmark_v2 --device cuda`  -> `results/neg_sampling_grid/heads_results.csv`
Then on the best checkpoints (CPU is fine): `src.v2.kge.diagnostics` (loss curves, norm vs degree, score vs contra count, polarity drift).

## 4. Inductive two-tower (cold-drug polarity)
```
for v in ind_only joint_contra decoupled; do
  python -m src.v2.twotower train --bench data/benchmark_v2 --split cold_drug_tanimoto --variant $v --seeds 42 43 44 --device cuda --out results/twotower
done
python -m src.v2.twotower gbdt --bench data/benchmark_v2 --split cold_drug_tanimoto   # CPU sanity check
```

## 5. External / reference rows
* **TxGNN (reference only)**: run Phase 1 export `python -m src.models.txgnn.infer ...` (needs `full_graph_split1_eval.pkl` from the TxGNN release),
  then `python -m src.v2.eval.cli --bench data/benchmark_v2 --split <split> --preds <txgnn.jsonl> --name txgnn_reference --out results/v2_external/txgnn_<split>.json`.
  Caveat for the paper: its PrimeKG training graph already contains most benchmark indications.
* **PrimeKG contraindication-negatives baseline**: not implemented as code in this repo; the closest controlled equivalent is the `contra_global_*` grid family. Say so in the paper rather than claiming a reproduction.
* Phase 1 KGE checkpoints from Drive: `python -m src.v2.diagnostics.phase1 sign-gap ...` and rerun `degree-auroc` with those prediction files.

## 6. LLM probe on Modal (about $10 cap)
```
python -m src.v2.llm.modal_probe preflight      # HF gated access (Llama-3.1-8B, TxGemma-27B), verify prices/throughput
python -m src.v2.llm.modal_probe run --dry-run
python -m src.v2.llm.modal_probe run
python -m src.v2.llm.modal_probe analyze
```
Prices and throughput in `modal_probe.py` are placeholders; replace after `preflight`.

## 7. Prospective validation of the deep models
CPU rows (priors, tabular models) already exist in `results/prospective_cpu/`. For the deep models, after Steps 2-4:
```
python -m src.v2.prospective_models --kind kge --cells results/neg_sampling_grid/stage2/<cell_dir> ... --bench data/benchmark_v2 --split warm --device cuda
python -m src.v2.prospective_models --kind twotower --cells results/twotower/<cell_dir> ... --split warm
```
Use the same `--split` the models were trained on (a cold-split model has no label edges for warm drugs; the warm split is the natural one for the temporal test).
(Older notes below describe the manual route and are kept for reference.)

### 7b. Manual route
Needs two Open Targets snapshots (old = training cutoff, new = later) normalised to `labels_safety`-style tables.
`build_external_check(old, new, "data/external_check")` writes the delta; then
`prospective.build_queries(...)`, score the queries with each trained model via `prospective.query_eval_set` + the model's scorer, and
`prospective.evaluate_with_priors(...)`. If the delta has < 200 pairs the code falls back to a PharMeBINet slice automatically.

## 8. Figures and paper
`python -m src.v2.reporting` builds figures/tables from the result directories; fill the `#todo` markers in `paper_v2/paper.typ`.
Before submitting, run the anonymity checklist in `paper_v2/README.md`.
