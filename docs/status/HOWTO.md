# How to do each task

*Generated from `plan/plan.yaml`. Do not edit.*

Start a task only when its section says READY. If it says WAITING, do not begin: the decision or the tooling is missing, and work started now would have to be redone.

## X2b: Heads ablation on release 1.0 (4 runs: rotate and complex, warm and cold_drug_tanimoto)

Owner any · GPU · about 2 GPU hours · **READY**

Hardware: one GPU, 8 GB or more; about 25 to 30 minutes a run at size 256 on a T4

Needs finished first: X1 (done)
Decisions: Q7 (settled: Embedding size 256, at most 40 epochs, validation scored every 2 epochs, stop after 8 scorings without improvement (the full preset in config/training.yaml, now the default preset). Size 256 beat 128 on validation (hits@10 0.220 against 0.179, polarity AUROC 0.681 against 0.652; results/1.0/a2_convergence and a2_dim128) and levels off by epoch 26 to 32.)
Uses: `notebooks/kge_heads.ipynb`, `polarity/check.py`

Steps:
1. Open notebooks/kge_heads.ipynb from GitHub at tag handoff-1 (a slice of kge.ipynb that runs only the heads ablation) and run the cells top to bottom; leave the first cell's values alone
2. The preflight cell must print preflight ok; if any cell fails, stop and send its output
3. The last cell packs the results: share the archive and its sha256, then unpack with `python -m polarity.results unpack`

Produces: `results/1.0/kge_heads/heads_results.csv`

## X4: Two-tower variants on release 1.0: 3 variants x 3 seeds x warm and cold

Owner T1 · GPU · about 1.5 GPU hours · **READY**

Hardware: one GPU, 8 GB or more; 8 GB RAM; 2 GB free disk. Estimate from the pilot (about 2.5 minutes per run): 18 runs, 1 to 1.5 GPU hours

Needs finished first: D7 (done), A4 (done)
Decisions: Q1 (settled: Train only on OptimusKG's own contraindications (tier contraindication_abs); every other tier is evaluation-only; SIDEKICK is the independent check. Value lives in config/training.yaml arms.train_contra_tiers.), Q3 (settled: Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted.), Q6 (settled: 3 seeds (42, 43, 44; stage 1 uses the first); promote 4 cells from stage 1; a run stops after 8 evaluations without validation improvement; the pre-registered decision-gate rule is unchanged. Values live in config/training.yaml arms.seeds, k_promote and patience.)
Uses: `notebooks/twotower.ipynb`, `polarity/check.py`

Steps:
1. On the GPU machine open notebooks/twotower.ipynb (on Google Colab: File > Open notebook > GitHub, repository dmunish/deep-learning, branch phase-3), and run its first cells: on Colab they put the repository and every result on Google Drive and install it
2. Set RELEASE = '1.0'; run the cells top to bottom (three variants, three seeds, warm and cold)
3. The preflight cell must print 'preflight ok'; if it does not, stop and send its output
4. Pack and send back as in X1

Produces: `results/1.0/twotower/`
