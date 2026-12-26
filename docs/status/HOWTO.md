# How to do each task

*Generated from `plan/plan.yaml`. Do not edit.*

Start a task only when its section says READY. If it says WAITING, do not begin: the decision or the tooling is missing, and work started now would have to be redone.

## A2: Convergence check at the full preset on the pilot release: time one epoch at size 256, then run one cell for up to 40 epochs to see when validation stops improving; settles Q7

Owner T1 · GPU · about 1 GPU hours · **READY**

Hardware: one GPU, 8 GB or more (the run records its peak memory); 12 GB RAM; 3 GB free disk. Estimate: 1 epoch about 1 minute, the 40-epoch cell about 30 to 50 minutes

Needs finished first: E6 (done), E10 (done)
Uses: `polarity/check.py`, `polarity/models/kge/cli.py`

Steps:
1. On the GPU machine: clone the repository, install the requirements (the GPU build of torch first), and get the pilot release: `python -m polarity.data.hub pull`, or copy data/releases/pilot and run `python -m polarity.data.hub verify`
2. `python -m polarity.check --task A2 --device cuda` must end with 'preflight ok'; if it does not, stop and send the output
3. `python -m polarity.models.kge.cli epoch-bench --preset full --device cuda --no-temporal --out results/pilot/a2_epoch_bench` (add `--cu-per-hour <rate>` if you are billed in compute units)
4. `python -m polarity.models.kge.cli grid --stage 1 --only uniform_joint --preset full --epochs 40 --device cuda --no-temporal --out results/pilot/a2_convergence`
5. Open results/pilot/a2_convergence/stage1/uniform_joint_s42/history.csv and note the epoch after which val_hits_at_10 and val_polarity_auroc stop improving
6. Send back results/pilot/a2_epoch_bench/ and results/pilot/a2_convergence/ (keep the folder names), plus the epoch you read from history.csv

Produces: `results/pilot/a2_epoch_bench/epoch_bench.json`, `results/pilot/a2_convergence/stage1/uniform_joint_s42/history.csv`

## A3: Smoke run of every arm on a real GPU (KGE smoke preset, two-tower, a small LLM) using the notebooks and the probe script; fix what breaks

Owner T1 · GPU · about 2 GPU hours · **WAITING**

Hardware: one GPU with 24 GB; about 1 GPU hour of runs plus time to fix what breaks

Needs finished first: N1 (todo), N2 (todo), L1 (todo), A2 (todo)
Decisions: Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q4 (settled: RotatE and ComplEx only. Value lives in config/training.yaml arms.kge_models.), Q5 (settled: Qwen3-8B, Gemma 4 E4B (general) and MedGemma 2 E4B (medical); about 1 to 1.5 GPU hours in total; no larger model (future work). Values live in config/llm.yaml.)
Uses: `notebooks/kge.ipynb` (not built yet), `notebooks/twotower.ipynb` (not built yet), `polarity/models/llm/probe.py` (not built yet)

Steps:
1. Run notebooks/kge.ipynb with PRESET = 'smoke' and each section restricted to one cell: it must finish and pass the audit in its last cell
2. Run notebooks/twotower.ipynb with EPOCHS = 1: same
3. Run the probe script on 20 pairs with the smallest model from Q5 (command in L2): it must produce slice.parquet and a score file
4. Anything that fails is fixed in the repository by whoever owns that file, then the failing step is rerun; do not work around it inside a notebook cell
5. Send back one line per arm: ok, or the error and the fix

## A4: Freeze the hand-off: tag the commit, publish release 1.0 and its subgraph, send each person their section of docs/status/HOWTO.md

Owner any · CPU · about 1 hours · **WAITING**

Needs finished first: A3 (todo), D7 (todo)

Steps:
1. `python -m polarity.check` on a clean working tree must say 'preflight ok'
2. `git tag handoff-1 && git push origin handoff-1`; every notebook clones this tag, so nothing changes under people while they run
3. `python -m polarity.data.hub publish --yes` (uploads release 1.0 and its subgraph to the GitHub release data-1.0)
4. Send each person only their section of docs/status/HOWTO.md (X1/X2 for KGE, X4 for two-tower, L2 for the LLM probe)

## X1: Stage 1 grid on release 1.0 at the budget settled in Q7 (26 cells, one seed)

Owner T1 · GPU · about 15 GPU hours · **WAITING**

Hardware: one GPU, 8 GB or more; 12 GB RAM; 5 GB free disk. Estimate from the pilot (6 minutes for 15 epochs at size 128): 26 cells x 25 to 50 minutes = 11 to 22 GPU hours at size 256; about 5 at size 128 with 30 epochs. A2 replaces this with a measurement

Needs finished first: D7 (todo), A4 (todo)
Decisions: Q1 (settled: Train only on OptimusKG's own contraindications (tier contraindication_abs); every other tier is evaluation-only; SIDEKICK is the independent check. Value lives in config/training.yaml arms.train_contra_tiers.), Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q4 (settled: RotatE and ComplEx only. Value lives in config/training.yaml arms.kge_models.), Q6 (open), Q7 (open)
Uses: `notebooks/kge.ipynb` (not built yet), `polarity/check.py`

Steps:
1. On the GPU machine open notebooks/kge.ipynb
2. In the first cell set RELEASE = '1.0' and PRESET to the value settled in Q7; run the cells top to bottom
3. The preflight cell must print 'preflight ok'; if it does not, stop and send its output
4. Stage 1 writes results/1.0/neg_sampling_grid/stage1/, one folder per cell; if the session is interrupted, rerun the same cell and finished cells are skipped
5. The last cell packs results/1.0/ into an archive and prints its sha256; send the archive back (upload it to the GitHub release data-1.0 with `gh`, or share a link)

Produces: `results/1.0/neg_sampling_grid/stage1/grid_results.csv`

## X2: Stage 2 (3 seeds) for the promoted cells, the proposed loss and the heads ablation on release 1.0

Owner T1 · GPU · about 20 GPU hours · **WAITING**

Hardware: one GPU, 8 GB or more; 12 GB RAM; 5 GB free disk. Estimate: 34 runs (10 cells x 3 seeds + 4 heads runs) x 25 to 50 minutes = 14 to 28 GPU hours at size 256; about 7 at size 128 with 30 epochs

Needs finished first: X1 (todo)
Decisions: Q1 (settled: Train only on OptimusKG's own contraindications (tier contraindication_abs); every other tier is evaluation-only; SIDEKICK is the independent check. Value lives in config/training.yaml arms.train_contra_tiers.), Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q4 (settled: RotatE and ComplEx only. Value lives in config/training.yaml arms.kge_models.), Q6 (open), Q7 (open)
Uses: `notebooks/kge.ipynb` (not built yet), `polarity/check.py`

Steps:
1. Continue in the same notebook after X1: the stage 2, proposed-loss and heads sections
2. Stage 2 promotes cells from stage 1 automatically from validation metrics; do not choose cells by hand
3. Each run scores the temporal test itself and removes its weights; nothing else is needed afterwards
4. Pack and send back as in X1

Produces: `results/1.0/neg_sampling_grid/stage2/grid_results.csv`, `results/1.0/neg_sampling_grid/proposed/grid_results.csv`, `results/1.0/kge_heads/heads_results.csv`

## X4: Two-tower variants on release 1.0: 3 variants x 3 seeds x warm and cold

Owner T1 · GPU · about 1.5 GPU hours · **WAITING**

Hardware: one GPU, 8 GB or more; 8 GB RAM; 2 GB free disk. Estimate from the pilot (about 2.5 minutes per run): 18 runs, 1 to 1.5 GPU hours

Needs finished first: D7 (todo), A4 (todo)
Decisions: Q1 (settled: Train only on OptimusKG's own contraindications (tier contraindication_abs); every other tier is evaluation-only; SIDEKICK is the independent check. Value lives in config/training.yaml arms.train_contra_tiers.), Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q6 (open)
Uses: `notebooks/twotower.ipynb` (not built yet), `polarity/check.py`

Steps:
1. On the GPU machine open notebooks/twotower.ipynb
2. Set RELEASE = '1.0'; run the cells top to bottom (three variants, three seeds, warm and cold)
3. The preflight cell must print 'preflight ok'; if it does not, stop and send its output
4. Pack and send back as in X1

Produces: `results/1.0/twotower/`

## L1: Accept the MedGemma terms (read them first) and get a Hugging Face token, check that all three Q5 models load (the Gemma models need transformers 5.10.1 or later; use the transformers loader if vLLM cannot), run a 20-pair smoke test, and replace the placeholder speeds in config/llm.yaml with measured ones

Owner T3 · GPU · about 1.5 GPU hours · **WAITING**

Hardware: one GPU with 24 GB; 20 GB free disk for the model download; a Hugging Face account with access to the gated models

Needs finished first: E11 (todo)
Decisions: Q5 (settled: Qwen3-8B, Gemma 4 E4B (general) and MedGemma 2 E4B (medical); about 1 to 1.5 GPU hours in total; no larger model (future work). Values live in config/llm.yaml.)
Uses: `polarity/models/llm/probe.py` (not built yet), `polarity/check.py`

Steps:
1. Open https://huggingface.co/google/medgemma-2-E4B-it, read the Health AI Developer Foundations terms and accept them if they are acceptable to the team; create a read token on the machine that will run the probe (Qwen3-8B and Gemma 4 E4B need no acceptance)
2. `python -m polarity.models.llm.probe preflight` must report every model as accessible (E11 fixes the exact command; keep this step in sync with it)
3. Get the pilot release onto the machine: `python -m polarity.data.hub pull`
4. Smoke: `python -m polarity.models.llm.probe run --bench-dir data/releases/pilot --models <the smallest model> --n-pairs 20 --out-dir results/pilot/llm_smoke`
5. Note the measured prompts per second and GPU memory in use, replace the placeholder speeds in config/llm.yaml, and write the exact versions of vllm and transformers that ran into requirements/llm.txt
6. Send back results/pilot/llm_smoke/, config/llm.yaml and requirements/llm.txt

Produces: `results/pilot/llm_smoke/slice.parquet`, `requirements/llm.txt`

## L2: Run the probe: the models from Q5 x 6 regimes with the name-masked control, 600 pairs

Owner T3 · GPU · about 1.5 GPU hours · **WAITING**

Hardware: one GPU with 24 GB (all three models are about 16 GB of weights); about 50 GB free disk for model weights. 14,400 prompts per model; estimate 0.3 to 0.5 GPU hours per model once loading is included, 1 to 1.5 in total, to be replaced by L1's measurement

Needs finished first: L1 (todo), D7 (todo), A4 (todo)
Decisions: Q5 (settled: Qwen3-8B, Gemma 4 E4B (general) and MedGemma 2 E4B (medical); about 1 to 1.5 GPU hours in total; no larger model (future work). Values live in config/llm.yaml.)
Uses: `polarity/models/llm/probe.py` (not built yet), `polarity/check.py`

Steps:
1. `python -m polarity.check --task L2 --device cuda` must end with 'preflight ok' on the machine that runs the job
2. Get release 1.0: `python -m polarity.data.hub pull`
3. `python -m polarity.models.llm.probe run --bench-dir data/releases/1.0 --split cold_drug_tanimoto --models <the models settled in Q5> --n-pairs 600 --out-dir results/1.0/llm_probe --dry-run`; the printed GPU-hour estimate must fit the budget in Q5
4. Run the same command without --dry-run, then `python -m polarity.models.llm.probe analyze --out-dir results/1.0/llm_probe`
5. Run `python -m polarity.core.provenance audit`, then send results/1.0/llm_probe/ back

Produces: `results/1.0/llm_probe/analysis.json`
