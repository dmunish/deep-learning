# How to do each task

*Generated from `plan/plan.yaml`. Do not edit.*

Start a task only when its section says READY. If it says WAITING, do not begin: the decision or the tooling is missing, and work started now would have to be redone.

## A2: Convergence check at the full preset on release 1.0: time one epoch at size 256, then run one cell for up to 40 epochs to see when validation stops improving; settles Q7

Owner T1 · GPU · about 1 GPU hours · **READY**

Hardware: one GPU, 8 GB or more (the run records its peak memory); 12 GB RAM; 3 GB free disk. Estimate: 1 epoch about 1 minute, the 40-epoch cell about 30 to 50 minutes

Needs finished first: E6 (done), E10 (done)
Uses: `notebooks/a2.ipynb`, `polarity/check.py`, `polarity/models/kge/cli.py`

Steps:
1. Open notebooks/a2.ipynb on the GPU machine (on Google Colab: File > Open notebook > GitHub, repository dmunish/deep-learning, branch phase-3); run the cells from the top. On Colab the first cell puts the repository and every result on Google Drive and installs it
2. The preflight cell must end with 'preflight ok'; if it does not, stop and send its output
3. The next two cells time one epoch and train one cell for up to 40 epochs (set the compute-unit rate in the second cell if you are billed in compute units)
4. Paste back the output of the summary cell: it names the GPU, the seconds per epoch, the peak memory and the epoch after which validation stops improving
5. The last cell packs the results into an archive and prints its sha256; send the archive back (a Drive link is enough)

Produces: `results/1.0/a2_epoch_bench/epoch_bench.json`, `results/1.0/a2_convergence/stage1/uniform_joint_s42/history.csv`

## A3: Smoke run of every arm on a real GPU (KGE smoke preset, two-tower, a small LLM) using the notebooks and the probe script; fix what breaks

Owner T1 · GPU · about 2 GPU hours · **WAITING**

Hardware: one GPU with 24 GB; about 1 GPU hour of runs plus time to fix what breaks

Needs finished first: N1 (done), N2 (done), L1 (todo), A2 (todo)
Decisions: Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q4 (settled: RotatE and ComplEx only. Value lives in config/training.yaml arms.kge_models.), Q5 (settled: Qwen3-8B, Gemma 4 E4B (general) and MedGemma 2 E4B (medical); about 1 to 1.5 GPU hours in total; no larger model (future work). Values live in config/llm.yaml.)
Uses: `notebooks/kge.ipynb`, `notebooks/twotower.ipynb`, `polarity/models/llm/probe.py`

Steps:
1. Run notebooks/kge.ipynb with PRESET = 'smoke' and ONLY = ['uniform_joint'] (set in its first cell): it must finish and pass the audit in its last cell. A smoke run checks the machine without waiting on this task's dependencies, which include L1 because of the probe step
2. Run notebooks/twotower.ipynb with EPOCHS = 1: same
3. Run the probe script on 20 pairs with the smallest model from Q5 (command in L1): it must produce slice.parquet and a score file
4. Anything that fails is fixed in the repository by whoever owns that file, then the failing step is rerun; do not work around it inside a notebook cell
5. Send back one line per arm: ok, or the error and the fix

## A4: Freeze the hand-off: tag the commit, publish release 1.0 and its subgraph, send each person their section of docs/status/HOWTO.md

Owner any · CPU · about 1 hours · **WAITING**

Needs finished first: A3 (todo), D7 (done)

Steps:
1. `python -m polarity.check` on a clean working tree must say 'preflight ok'
2. `git tag handoff-1 && git push origin handoff-1`; every notebook clones this tag, so nothing changes under people while they run
3. `python -m polarity.data.hub publish --yes` (uploads release 1.0 and its subgraph to the GitHub release data-1.0)
4. Send each person only their section of docs/status/HOWTO.md (X1/X2 for KGE, X4 for two-tower, L2 for the LLM probe)

## X1: Stage 1 grid on release 1.0 at the budget settled in Q7 (26 cells, one seed)

Owner T1 · GPU · about 15 GPU hours · **WAITING**

Hardware: one GPU, 8 GB or more; 12 GB RAM; 5 GB free disk. 26 runs (one seed, cold_drug_tanimoto only) x 25 to 50 minutes = 11 to 22 GPU hours at size 256; about 5 at size 128 with 30 epochs. Estimate from the pilot; A2 replaces it with a measurement

Needs finished first: D7 (done), A4 (todo)
Decisions: Q1 (settled: Train only on OptimusKG's own contraindications (tier contraindication_abs); every other tier is evaluation-only; SIDEKICK is the independent check. Value lives in config/training.yaml arms.train_contra_tiers.), Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q4 (settled: RotatE and ComplEx only. Value lives in config/training.yaml arms.kge_models.), Q6 (settled: 3 seeds (42, 43, 44; stage 1 uses the first); promote 4 cells from stage 1; a run stops after 8 evaluations without validation improvement; the pre-registered decision-gate rule is unchanged. Values live in config/training.yaml arms.seeds, k_promote and patience.), Q7 (open), Q8 (settled: Stage 1 on cold_drug_tanimoto only; stage 2 and the proposed cells with 3 seeds on cold_drug_tanimoto and 1 seed on warm; the promoted cells also 1 seed each on cold_drug_umap, cold_drug_target_atc and double_cold; heads on warm and cold. About 82 runs. Values live in config/training.yaml arms (selection_split, stage2, promoted_extra, splits).)
Uses: `notebooks/kge.ipynb`, `polarity/check.py`

Steps:
1. On the GPU machine open notebooks/kge.ipynb (on Google Colab: File > Open notebook > GitHub, repository dmunish/deep-learning, branch phase-3), and run its first cells: on Colab they put the repository and every result on Google Drive and install it
2. Leave the first cell as it is (RELEASE = '1.0', PRESET = None: the budget is whatever config/training.yaml says, decision Q7); run the cells top to bottom
3. The preflight cell must print 'preflight ok'; if it does not, stop and send its output
4. Stage 1 writes results/1.0/neg_sampling_grid/stage1/, one folder per cell; if the session is interrupted, rerun the same cell and finished cells are skipped
5. The last cell packs results/1.0/ into an archive and prints its sha256; send the archive back (upload it to the GitHub release data-1.0 with `gh`, or share a link)

Produces: `results/1.0/neg_sampling_grid/stage1/grid_results.csv`

## X2: Stage 2, proposed-loss cells, extra splits and the heads ablation on release 1.0 (the Q8 plan: 56 runs)

Owner T1 · GPU · about 33 GPU hours · **WAITING**

Hardware: one GPU, 8 GB or more; 12 GB RAM; 5 GB free disk. 56 runs: stage 2 and proposed (10 cells x 3 seeds on cold + 1 seed on warm) = 40, the promoted cells on three more splits = 12, heads = 4. Estimate from the pilot, 25 to 50 minutes a run at size 256 = 23 to 47 GPU hours; about 11 at size 128 with 30 epochs. Promotion keeps the whole Pareto front, so 5 promoted cells instead of 4 would add about 20%. A2 replaces this with a measurement

Needs finished first: X1 (todo)
Decisions: Q1 (settled: Train only on OptimusKG's own contraindications (tier contraindication_abs); every other tier is evaluation-only; SIDEKICK is the independent check. Value lives in config/training.yaml arms.train_contra_tiers.), Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q4 (settled: RotatE and ComplEx only. Value lives in config/training.yaml arms.kge_models.), Q6 (settled: 3 seeds (42, 43, 44; stage 1 uses the first); promote 4 cells from stage 1; a run stops after 8 evaluations without validation improvement; the pre-registered decision-gate rule is unchanged. Values live in config/training.yaml arms.seeds, k_promote and patience.), Q7 (open), Q8 (settled: Stage 1 on cold_drug_tanimoto only; stage 2 and the proposed cells with 3 seeds on cold_drug_tanimoto and 1 seed on warm; the promoted cells also 1 seed each on cold_drug_umap, cold_drug_target_atc and double_cold; heads on warm and cold. About 82 runs. Values live in config/training.yaml arms (selection_split, stage2, promoted_extra, splits).)
Uses: `notebooks/kge.ipynb`, `polarity/check.py`

Steps:
1. Continue in the same notebook after X1: the stage 2, proposed-loss, extra-splits and heads sections
2. Stage 2 promotes cells from stage 1 automatically from validation metrics (the whole Pareto front, topped up to 4); do not choose cells by hand
3. Splits and seeds for each section come from config/training.yaml (arms.stage2 and arms.promoted_extra); do not change them in the notebook
4. Each run scores the temporal test itself, writes diagnostics.json and removes its weights; nothing else is needed afterwards
5. Pack and send back as in X1

Produces: `results/1.0/neg_sampling_grid/stage2/grid_results.csv`, `results/1.0/neg_sampling_grid/proposed/grid_results.csv`, `results/1.0/kge_heads/heads_results.csv`

## X4: Two-tower variants on release 1.0: 3 variants x 3 seeds x warm and cold

Owner T1 · GPU · about 1.5 GPU hours · **WAITING**

Hardware: one GPU, 8 GB or more; 8 GB RAM; 2 GB free disk. Estimate from the pilot (about 2.5 minutes per run): 18 runs, 1 to 1.5 GPU hours

Needs finished first: D7 (done), A4 (todo)
Decisions: Q1 (settled: Train only on OptimusKG's own contraindications (tier contraindication_abs); every other tier is evaluation-only; SIDEKICK is the independent check. Value lives in config/training.yaml arms.train_contra_tiers.), Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q6 (settled: 3 seeds (42, 43, 44; stage 1 uses the first); promote 4 cells from stage 1; a run stops after 8 evaluations without validation improvement; the pre-registered decision-gate rule is unchanged. Values live in config/training.yaml arms.seeds, k_promote and patience.)
Uses: `notebooks/twotower.ipynb`, `polarity/check.py`

Steps:
1. On the GPU machine open notebooks/twotower.ipynb (on Google Colab: File > Open notebook > GitHub, repository dmunish/deep-learning, branch phase-3), and run its first cells: on Colab they put the repository and every result on Google Drive and install it
2. Set RELEASE = '1.0'; run the cells top to bottom (three variants, three seeds, warm and cold)
3. The preflight cell must print 'preflight ok'; if it does not, stop and send its output
4. Pack and send back as in X1

Produces: `results/1.0/twotower/`

## L1: Accept the MedGemma terms (read them first) and get a Hugging Face token, check that all three Q5 models load (the Gemma models need transformers 5.10.1 or later; use the transformers loader if vLLM cannot), run a 20-pair smoke test, and replace the placeholder speeds in config/llm.yaml with measured ones

Owner T3 · GPU · about 1.5 GPU hours · **READY**

Hardware: one GPU with 24 GB; 20 GB free disk for the model download; a Hugging Face account with access to the gated models

Needs finished first: D7 (done), E11 (done)
Decisions: Q5 (settled: Qwen3-8B, Gemma 4 E4B (general) and MedGemma 2 E4B (medical); about 1 to 1.5 GPU hours in total; no larger model (future work). Values live in config/llm.yaml.)
Uses: `polarity/models/llm/probe.py`, `polarity/check.py`

Steps:
1. Open https://huggingface.co/google/medgemma-2-E4B-it, read the Health AI Developer Foundations terms and accept them if they are acceptable to the team; create a read token on the machine that will run the probe (Qwen3-8B and Gemma 4 E4B need no acceptance)
2. Get release 1.0 onto the machine: `python -m polarity.data.hub pull --version 1.0`
3. `python -m polarity.models.llm.probe check` must end with 'probe check ok': it names the GPU, the transformers version and whether each model's files can be reached with your login
4. Smoke, one command per model: `python -m polarity.models.llm.probe run --bench-dir data/releases/1.0 --models <key> --n-pairs 20 --out-dir results/1.0/llm_smoke`, for each key in config/llm.yaml (on out of memory add `--batch-size 8`)
5. Open results/1.0/llm_smoke/timing.json: copy each model's prompts_per_s into throughput_prompts_per_s in config/llm.yaml, and check unscorable is 0 (a model whose Yes or No is not a single token fails here, which is what this step is for)
6. Write the versions that ran into requirements/llm.txt (`pip freeze | grep -iE "^(torch|transformers|huggingface-hub|accelerate|vllm)="`)
7. Send back results/1.0/llm_smoke/, config/llm.yaml and requirements/llm.txt

Produces: `results/1.0/llm_smoke/slice.parquet`, `results/1.0/llm_smoke/timing.json`, `requirements/llm.txt`

## L2: Run the probe: the models from Q5 x 6 regimes with the name-masked control, 600 pairs

Owner T3 · GPU · about 1.5 GPU hours · **WAITING**

Hardware: one GPU with 24 GB (all three models are about 16 GB of weights); about 50 GB free disk for model weights. 14,400 prompts per model; estimate 0.3 to 0.5 GPU hours per model once loading is included, 1 to 1.5 in total, to be replaced by L1's measurement

Needs finished first: L1 (todo), D7 (done), A4 (todo)
Decisions: Q5 (settled: Qwen3-8B, Gemma 4 E4B (general) and MedGemma 2 E4B (medical); about 1 to 1.5 GPU hours in total; no larger model (future work). Values live in config/llm.yaml.)
Uses: `polarity/models/llm/probe.py`, `polarity/check.py`

Steps:
1. `python -m polarity.check --task L2 --device cuda` must end with 'preflight ok' on the machine that runs the job
2. Get release 1.0: `python -m polarity.data.hub pull --version 1.0`, then `python -m polarity.models.llm.probe check`
3. For each model key in config/llm.yaml, one command each: `python -m polarity.models.llm.probe run --bench-dir data/releases/1.0 --split cold_drug_tanimoto --models <key> --n-pairs 600 --out-dir results/1.0/llm_probe` (a stopped run is rerun with the same command and continues)
4. `python -m polarity.models.llm.probe analyze --out-dir results/1.0/llm_probe`
5. `python -m polarity.core.provenance audit`, then `python -m polarity.results pack --only llm_probe` and send the archive back with its sha256

Produces: `results/1.0/llm_probe/analysis.json`
