# How to do each task

*Generated from `plan/plan.yaml`. Do not edit.*

Start a task only when its section says READY. If it says WAITING, do not begin: the decision or the tooling is missing, and work started now would have to be redone.

## E15: Write each run's score files compressed (preds_*.jsonl.gz) and read both forms: a KGE run writes 340 MB of them, 28 GB for the 82 runs of X1 and X2, which does not fit on a Google Drive and cannot go in git

Owner any · CPU · about 1.5 hours · **READY**

Needs finished first: E9 (done)
Uses: `polarity/eval/predictions.py`, `polarity/models/kge/grid.py`, `polarity/models/twotower.py`

Steps:
1. write_predictions_jsonl compresses when the file name ends in .gz; validate_file and load_validated_predictions open either form
2. polarity/models/kge/grid.py and polarity/models/twotower.py write preds_cal.jsonl.gz and preds_test.jsonl.gz
3. A test per writer: the scores read back are identical to the uncompressed ones, and an old uncompressed file still loads
4. Check on the A2 run (results/1.0/a2_convergence): the compressed file is about 12 times smaller and gives the same metrics

Produces: `tests/test_kge_grid.py`

## E16: Find where the 24 of every 43 minutes of a size-256 KGE run go (A2: 19.5 minutes of training, the rest outside it) and remove what is avoidable, before X1 and X2 spend about 59 GPU hours

Owner T1 · GPU · about 1.5 GPU hours · **READY**

Hardware: one GPU, 8 GB or more (a free Colab T4 is enough); about 10 minutes of runs

Needs finished first: A2 (done)
Uses: `polarity/models/kge/trainer.py`, `polarity/models/kge/grid.py`

Steps:
1. Add the seconds spent scoring the validation set, saving the resume file and writing the outputs to each row of history.csv (training seconds are already there)
2. Run `python -m polarity.models.kge.cli grid --stage 1 --only uniform_joint --preset full --epochs 6 --device cuda --no-temporal --out results/1.0/e16_profile` on a T4 and read where the time goes (the resume file is about 590 MB at size 256 and is written every epoch; the A2 run at size 128 spent about 1 minute outside training, against 24 at size 256)
3. Remove what dominates without changing any score (for example save the resume file every few epochs instead of every epoch); the same seed must give the same history.csv scores before and after
4. Record the new minutes per run in the notes and update the X1 and X2 estimates

Produces: `results/1.0/e16_profile/stage1/uniform_joint_s42/history.csv`

## A3: Smoke run of the KGE and two-tower arms on a real GPU using the notebooks; fix what breaks

Owner T1 · GPU · about 1 GPU hours · **WAITING**

Hardware: any CUDA GPU with 8 GB or more (a free Colab T4 is enough); about 30 minutes of runs plus time to fix what breaks

Needs finished first: N1 (done), N2 (done), A2 (done), E15 (todo), E16 (todo)
Decisions: Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q4 (settled: RotatE and ComplEx only. Value lives in config/training.yaml arms.kge_models.)
Uses: `notebooks/kge.ipynb`, `notebooks/twotower.ipynb`

Steps:
1. Run notebooks/kge.ipynb with PRESET = 'smoke' and ONLY = ['uniform_joint'] (set in its first cell): it must finish and pass the audit in its last cell
2. Run notebooks/twotower.ipynb with EPOCHS = 1: same
3. Anything that fails is fixed in the repository by whoever owns that file, then the failing step is rerun; do not work around it inside a notebook cell
4. Send back one line per arm: ok, or the error and the fix
5. The LLM probe has its own smoke test (L1); this task no longer waits for it

## A4: Freeze the KGE and two-tower hand-off: set the notebooks to a tag, tag the commit, send each person their section of docs/status/HOWTO.md

Owner any · CPU · about 1 hours · **WAITING**

Needs finished first: A3 (todo), D7 (done)

Steps:
1. `python -m polarity.check` on a clean working tree must say 'preflight ok'
2. Set REF = 'handoff-1' in the set-up cell of notebooks/kge.ipynb and notebooks/twotower.ipynb (Colab clones that tag, so nothing changes under people while they run), commit, then `git tag handoff-1 && git push origin handoff-1`
3. Release 1.0 is already published (D7): do not publish it again, which would overwrite the assets people download
4. Send each person only their section of docs/status/HOWTO.md (X1 and X2 for KGE, X4 for two-tower); the LLM probe (L2) is handed over separately after L1

## X1: Stage 1 grid on release 1.0 at the budget settled in Q7 (26 cells, one seed)

Owner T1 · GPU · about 19 GPU hours · **WAITING**

Hardware: one GPU, 8 GB or more; 12 GB RAM; GPU memory use peaks at 3 GB. 26 runs (one seed, cold_drug_tanimoto only) x about 43 minutes each (measured in A2 on a T4 at size 256 and 40 epochs: 19.5 minutes of training, the rest scoring and saving, not yet explained) = about 19 GPU hours. Each run writes about 340 MB of score files (not yet compressed), so about 9 GB of free disk for stage 1

Needs finished first: D7 (done), A4 (todo)
Decisions: Q1 (settled: Train only on OptimusKG's own contraindications (tier contraindication_abs); every other tier is evaluation-only; SIDEKICK is the independent check. Value lives in config/training.yaml arms.train_contra_tiers.), Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q4 (settled: RotatE and ComplEx only. Value lives in config/training.yaml arms.kge_models.), Q6 (settled: 3 seeds (42, 43, 44; stage 1 uses the first); promote 4 cells from stage 1; a run stops after 8 evaluations without validation improvement; the pre-registered decision-gate rule is unchanged. Values live in config/training.yaml arms.seeds, k_promote and patience.), Q7 (settled: Embedding size 256, at most 40 epochs, validation scored every 2 epochs, stop after 8 scorings without improvement (the full preset in config/training.yaml, now the default preset). Size 256 beat 128 on validation (hits@10 0.220 against 0.179, polarity AUROC 0.681 against 0.652; results/1.0/a2_convergence and a2_dim128) and levels off by epoch 26 to 32.), Q8 (settled: Stage 1 on cold_drug_tanimoto only; stage 2 and the proposed cells with 3 seeds on cold_drug_tanimoto and 1 seed on warm; the promoted cells also 1 seed each on cold_drug_umap, cold_drug_target_atc and double_cold; heads on warm and cold. About 82 runs. Values live in config/training.yaml arms (selection_split, stage2, promoted_extra, splits).)
Uses: `notebooks/kge.ipynb`, `polarity/check.py`

Steps:
1. On the GPU machine open notebooks/kge.ipynb (on Google Colab: File > Open notebook > GitHub, repository dmunish/deep-learning, branch phase-3), and run its first cells: on Colab they put the repository and every result on Google Drive and install it
2. Leave the first cell as it is (RELEASE = '1.0', PRESET = None: the budget is whatever config/training.yaml says, decision Q7); run the cells top to bottom
3. The preflight cell must print 'preflight ok'; if it does not, stop and send its output
4. Stage 1 writes results/1.0/neg_sampling_grid/stage1/, one folder per cell; if the session is interrupted, rerun the same cell and finished cells are skipped
5. The last cell packs results/1.0/ into an archive and prints its sha256; send the archive back (upload it to the GitHub release data-1.0 with `gh`, or share a link)

Produces: `results/1.0/neg_sampling_grid/stage1/grid_results.csv`

## X2: Stage 2, proposed-loss cells, extra splits and the heads ablation on release 1.0 (the Q8 plan: 56 runs)

Owner T1 · GPU · about 40 GPU hours · **WAITING**

Hardware: one GPU, 8 GB or more; 12 GB RAM; 56 runs: stage 2 and proposed (10 cells x 3 seeds on cold + 1 seed on warm) = 40, the promoted cells on three more splits = 12, heads = 4. Measured in A2: about 43 minutes a run at size 256 and 40 epochs on a T4 = about 40 GPU hours. Each run writes about 340 MB of score files (not yet compressed), so about 19 GB of free disk. Promotion keeps the whole Pareto front, so 5 promoted cells instead of 4 would add about 20%

Needs finished first: X1 (todo)
Decisions: Q1 (settled: Train only on OptimusKG's own contraindications (tier contraindication_abs); every other tier is evaluation-only; SIDEKICK is the independent check. Value lives in config/training.yaml arms.train_contra_tiers.), Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q4 (settled: RotatE and ComplEx only. Value lives in config/training.yaml arms.kge_models.), Q6 (settled: 3 seeds (42, 43, 44; stage 1 uses the first); promote 4 cells from stage 1; a run stops after 8 evaluations without validation improvement; the pre-registered decision-gate rule is unchanged. Values live in config/training.yaml arms.seeds, k_promote and patience.), Q7 (settled: Embedding size 256, at most 40 epochs, validation scored every 2 epochs, stop after 8 scorings without improvement (the full preset in config/training.yaml, now the default preset). Size 256 beat 128 on validation (hits@10 0.220 against 0.179, polarity AUROC 0.681 against 0.652; results/1.0/a2_convergence and a2_dim128) and levels off by epoch 26 to 32.), Q8 (settled: Stage 1 on cold_drug_tanimoto only; stage 2 and the proposed cells with 3 seeds on cold_drug_tanimoto and 1 seed on warm; the promoted cells also 1 seed each on cold_drug_umap, cold_drug_target_atc and double_cold; heads on warm and cold. About 82 runs. Values live in config/training.yaml arms (selection_split, stage2, promoted_extra, splits).)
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
1. Open https://huggingface.co/google/medgemma-2-E4B-it, read the Health AI Developer Foundations terms and accept them if they are acceptable to the team; create a read token on the machine that will run the probe (Qwen3-8B and Gemma 4 E4B need no acceptance). Done on the development machine on 2026-12-27: the MedGemma terms are accepted and the token reaches all three models; the GPU machine needs its own HF_TOKEN
2. Get release 1.0 onto the machine: `python -m polarity.data.hub pull --version 1.0`
3. `python -m polarity.models.llm.probe check` must end with 'probe check ok': it names the GPU, the transformers version and whether each model's files can be reached with your login
4. Smoke, one command per model: `python -m polarity.models.llm.probe run --bench-dir data/releases/1.0 --models <key> --n-pairs 20 --out-dir results/1.0/llm_smoke`, for each key in config/llm.yaml (on out of memory add `--batch-size 8`)
5. Open results/1.0/llm_smoke/timing.json: copy each model's prompts_per_s into throughput_prompts_per_s in config/llm.yaml, and check unscorable is 0 (a model whose Yes or No is not a single token fails here, which is what this step is for)
6. Write the versions that ran into requirements/llm.txt (`pip freeze | grep -iE "^(torch|transformers|huggingface-hub|accelerate|vllm)="`)
7. Send back results/1.0/llm_smoke/, config/llm.yaml and requirements/llm.txt
8. Tag the commit the smoke passed on: `git tag handoff-llm && git push origin handoff-llm`; L2 runs from this tag

Produces: `results/1.0/llm_smoke/slice.parquet`, `results/1.0/llm_smoke/timing.json`, `requirements/llm.txt`

## L2: Run the probe: the models from Q5 x 6 regimes with the name-masked control, 600 pairs

Owner T3 · GPU · about 1.5 GPU hours · **WAITING**

Hardware: one GPU with 24 GB (all three models are about 16 GB of weights); about 50 GB free disk for model weights. 14,400 prompts per model; estimate 0.3 to 0.5 GPU hours per model once loading is included, 1 to 1.5 in total, to be replaced by L1's measurement

Needs finished first: L1 (todo), D7 (done)
Decisions: Q5 (settled: Qwen3-8B, Gemma 4 E4B (general) and MedGemma 2 E4B (medical); about 1 to 1.5 GPU hours in total; no larger model (future work). Values live in config/llm.yaml.)
Uses: `polarity/models/llm/probe.py`, `polarity/check.py`

Steps:
1. Clone the tag handoff-llm (set by L1), then `python -m polarity.check --task L2 --device cuda` must end with 'preflight ok' on the machine that runs the job
2. Get release 1.0: `python -m polarity.data.hub pull --version 1.0`, then `python -m polarity.models.llm.probe check`
3. For each model key in config/llm.yaml, one command each: `python -m polarity.models.llm.probe run --bench-dir data/releases/1.0 --split cold_drug_tanimoto --models <key> --n-pairs 600 --out-dir results/1.0/llm_probe` (a stopped run is rerun with the same command and continues)
4. `python -m polarity.models.llm.probe analyze --out-dir results/1.0/llm_probe`
5. `python -m polarity.core.provenance audit`, then `python -m polarity.results pack --only llm_probe` and send the archive back with its sha256

Produces: `results/1.0/llm_probe/analysis.json`
