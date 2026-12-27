# Status - Phase 3 - one authoritative data build, rerun everything, write the paper

*Generated from `plan/plan.yaml`. Do not edit.*

Updated 2026-12-26. done 49, todo 5, blocked 1, deferred 1.

## Gates

| Gate | Done | Tasks |
|---|---|---|
| **G1** Data frozen (release 1.0 built, verified, published) | 7/7 | D1, D2, D3, D4, D5, D6, D7 |
| **G2** Experiments rerun on release 1.0 | 17/17 | X1, X2, X2b, X9, X10, X11, X12, X13, X14, X3, X4, X5, X6, X7, L1, L2, L3 |
| **G3** Paper and talk | 4/6 | P1, P2, P3, P4, P5, P6 |
| **GE** Engineering base | 5/6 | E1, E2, E3, E4, E5, E6 |
| **GH** Arms ready to hand to the GPU people | 12/12 | E6, E9, E10, E11, E12, E13, E14, N1, N2, A2, A3, A4 |
| **GV** Label validity evidence without human reviewers (DEC-036) | 2/2 | D6, D9 |

## Decisions

Work that needs a decision does not start until it is settled (recorded in `docs/decisions.md`).

| ID | Question | Status | Recommendation or answer | Holds up |
|---|---|---|---|---|
| Q1 | Which label tiers train a model, and which are only used to evaluate? | **settled** (DEC-031) | Train only on OptimusKG's own contraindications (tier contraindication_abs); every other tier is evaluation-only; SIDEKICK is the independent check. Value lives in config/training.yaml arms.train_contra_tiers. |  |
| Q2 | Which external label sources go into release 1.0? | **settled** (DEC-035) | Release 1.0 enables SIDEKICK, the ChEMBL withdrawn flags and ATC, all evaluation-only; DrugCentral contraindications stay out of the labels (audit only); SIDER is left out. Switches in config/benchmark.yaml label_sources. |  |
| Q3 | Which splits does each arm run on? | **settled** (DEC-032) | Every arm runs warm and cold_drug_tanimoto; cold_drug_umap, cold_drug_target_atc and double_cold only for cells promoted to stage 2. Values live in config/training.yaml arms.splits and arms.splits_for_promoted. |  |
| Q4 | Which KGE model families? | **settled** (DEC-033) | RotatE and ComplEx only. Value lives in config/training.yaml arms.kge_models. |  |
| Q5 | Which LLMs, and how many GPU hours? | **settled** (DEC-034) | Qwen3-8B, Gemma 4 E4B (general) and MedGemma 2 E4B (medical); about 1 to 1.5 GPU hours in total; no larger model (future work). Values live in config/llm.yaml. |  |
| Q6 | How many seeds, how many cells go to stage 2, and when does a run stop? | **settled** (DEC-037) | 3 seeds (42, 43, 44; stage 1 uses the first); promote 4 cells from stage 1; a run stops after 8 evaluations without validation improvement; the pre-registered decision-gate rule is unchanged. Values live in config/training.yaml arms.seeds, k_promote and patience. |  |
| Q7 | How many epochs and what embedding size for the full KGE runs? | **settled** (DEC-040) | Embedding size 256, at most 40 epochs, validation scored every 2 epochs, stop after 8 scorings without improvement (the full preset in config/training.yaml, now the default preset). Size 256 beat 128 on validation (hits@10 0.220 against 0.179, polarity AUROC 0.681 against 0.652; results/1.0/a2_convergence and a2_dim128) and levels off by epoch 26 to 32. |  |
| Q8 | Which splits do stage 1, stage 2 and the extra splits use, and with how many seeds each? | **settled** (DEC-038) | Stage 1 on cold_drug_tanimoto only; stage 2 and the proposed cells with 3 seeds on cold_drug_tanimoto and 1 seed on warm; the promoted cells also 1 seed each on cold_drug_umap, cold_drug_target_atc and double_cold; heads on warm and cold. About 82 runs. Values live in config/training.yaml arms (selection_split, stage2, promoted_extra, splits). |  |

## Can start now

- **E5** Pin the environment (locked requirements) and document setup (any, ~1 h, cpu)
- **E7** Retire the old branches; open the PR that replaces main with this tree (any, ~1 h, cpu)
- **X8** Re-score the saved Phase 1 predictions with the strict metrics on Phase 1's own test set (T3, ~2 h, cpu)
- **P3** Final figures from locked results (any, ~1.5 h, cpu)
- **P6** Designed version of the talk in HTML/CSS/JS (same story and numbers as P5) (any, ~4 h, cpu)

## Engineering

| ID | Task | Owner | Status | Est. h | Compute | Depends on | Needs |
|---|---|---|---|---|---|---|---|
| E1 | One package, central config, archive of Phase 1, results keyed by release | any | DONE | 0 | cpu |  |  |
| E2 | Plan and metrics tracking from one source of truth | any | DONE | 0 | cpu |  |  |
| E3 | Data hub (status, fetch, build, verify, lock, pull, publish) with tests | any | DONE | 0 | cpu |  |  |
| E4 | CI runs tests and the tracking check | any | DONE | 0 | cpu |  |  |
| E5 | Pin the environment (locked requirements) and document setup | any | TODO | 1 | cpu | E3 |  |
| E6 | Stamp every result folder with the release manifest hash (provenance.json), refuse mixing releases, and fail tests when a result is unstamped | any | DONE | 2 | cpu | E3 |  |
| E7 | Retire the old branches; open the PR that replaces main with this tree | any | TODO | 1 | cpu | E4 |  |
| E8 | Host the subgraph with the release (hub publish and pull --subgraph, hash-checked) so the pipeline does not depend on Harvard Dataverse | any | DONE | 0 | cpu |  |  |
| E15 | Write each run's score files compressed (preds_*.jsonl.gz) and read both forms: a KGE run writes 340 MB of them, 28 GB for the 82 runs of X1 and X2, which does not fit on a Google Drive and cannot go in git | any | DONE | 1.5 | cpu | E9 |  |
| E16 | Find where the 24 of every 43 minutes of a size-256 KGE run go (A2: 19.5 minutes of training, the rest outside it) and remove what is avoidable, before X1 and X2 spend about 59 GPU hours | T1 | DONE | 1.5 | gpu | A2 |  |

## Hand-off

| ID | Task | Owner | Status | Est. h | Compute | Depends on | Needs |
|---|---|---|---|---|---|---|---|
| E9 | Run bundle: every deep-model run emits its metrics, predictions, temporal-test scores and provenance itself, with an explicit checkpoint policy (no separate step that needs checkpoints later) | any | DONE | 4 | cpu | E6 |  |
| E10 | Preflight script (python -m polarity.check): run first on any machine; it refuses to start a task whose dependencies, decisions or tooling are missing, and checks the release, results folders, snapshots and GPU | any | DONE | 0 | cpu |  |  |
| E11 | Make the LLM probe run on any single GPU machine: a plain script that loads the model on the local GPU, without a platform-specific wrapper; rename leftover cure-or-cause names | T3 | DONE | 3 | cpu |  |  |
| E12 | Carry the Open Targets snapshots (CC0, under 1 MB) in the hosted release so a GPU machine that pulls it can run the temporal test | any | DONE | 1 | cpu | E8 |  |
| E13 | Compute the diagnostics X7 needs inside each run (entity norm against degree, score against contraindication count, polarity drift), because weights are no longer kept | T1 | DONE | 2 | cpu | E9 |  |
| E14 | Results pack and unpack (python -m polarity.results): bundle a results folder with its stamps to send back; unpacking verifies the stamps and refuses a folder from another release | any | DONE | 1.5 | cpu | E6 |  |
| N1 | Notebook for the KGE arm (notebooks/kge.ipynb): preflight, epoch benchmark, stage 1, stage 2, proposed loss, heads, decision gate, pack results; every section resumable | any | DONE | 3 | cpu | E9, E10, E14, E13 | Q1, Q3, Q4, Q8, Q6 |
| N2 | Notebook for the two-tower arm (notebooks/twotower.ipynb): preflight, three variants, three seeds, warm and cold, pack results | any | DONE | 1.5 | cpu | E9, E10, E14 | Q1, Q3, Q6 |
| A2 | Convergence check at the full preset on release 1.0: time one epoch at size 256, then run one cell for up to 40 epochs to see when validation stops improving; settles Q7 | T1 | DONE | 1 | gpu | E6, E10 |  |
| A3 | Smoke run of the KGE and two-tower arms on a real GPU using the notebooks; fix what breaks | T1 | DONE | 1 | gpu | N1, N2, A2, E15, E16 | Q3, Q4 |
| A4 | Freeze the KGE and two-tower hand-off: set the notebooks to a tag, tag the commit, send each person their section of docs/status/HOWTO.md | any | DONE | 1 | cpu | A3, D7 |  |

## Data

| ID | Task | Owner | Status | Est. h | Compute | Depends on | Needs |
|---|---|---|---|---|---|---|---|
| D1 | Check the subgraph input against the build rules and pin its hashes (the OptimusKG download is blocked, see D8) | T2 | DONE | 1 | cpu |  |  |
| D8 | Rebuild the subgraph from OptimusKG once Harvard Dataverse is back and compare it with the pinned copy | T2 | BLOCKED | 1 | cpu |  |  |
| D2 | Fetch external sources: DrugCentral dump (contraindications, ATC), SIDER, SIDEKICK, ChEMBL withdrawn | T2 | DONE | 2 | cpu |  |  |
| D3 | Per external source, report how many pairs map to graph ids and which tiers they add; propose the set for release 1.0 (decision Q2) | T2 | DONE | 2 | cpu | D2 |  |
| D4 | Install umap-learn so the real UMAP split is built (the ATC split is already switched on, DEC-035) | T2 | DONE | 0.5 | cpu | D2 |  |
| D5 | Build release 1.0 with the hub (sources as switched on in config/benchmark.yaml, DEC-035; set benchmark_version to 1.0); all leakage checks must pass; regenerate the datasheet | T2 | DONE | 1 | cpu | D3, D4 | Q2 |
| D6 | Label check against SIDEKICK on release 1.0: agreement in both directions with intervals, and the pairs where SIDEKICK says harmful but OptimusKG says indication; the matching rule is written first (docs/label_validity.md) | T2 | DONE | 1 | cpu | D5 |  |
| D7 | Lock external inputs, commit the manifest, upload release 1.0 and its subgraph to GitHub | T2 | DONE | 1 | cpu | D5, E12 |  |
| D9 | FDA label check: for a seeded stratified sample of harm pairs and the SIDEKICK conflicts, fetch the current US label (openFDA) and report stated, not stated or no US label by the fixed rule from D6; rates with Wilson intervals and strict versus lenient matching | T2 | DONE | 2 | cpu | D6 |  |
| D10 | Optional second independent source, CTD (literature-curated chemical-disease links): the file is downloaded; once the team accepts CTD's terms, measure how many of our pairs link through MeSH and how many harm labels it corroborates | any | DEFERRED | 1.5 | cpu | D6 |  |

## Experiments

| ID | Task | Owner | Status | Est. h | Compute | Depends on | Needs |
|---|---|---|---|---|---|---|---|
| X0 | Pilot study on the OptimusKG-only build (grid, heads, proposed loss, two-tower, decision gate, CPU baselines, temporal test) | T1 | DONE | 0 | cpu |  |  |
| X1 | Stage 1 grid on release 1.0 at the budget settled in Q7 (26 cells, one seed) | T1 | DONE | 10 | gpu | D7, A2, E15, E16 | Q1, Q3, Q4, Q6, Q7, Q8 |
| X2 | Stage 2, proposed-loss cells and extra splits on release 1.0 (the Q8 plan without the heads ablation: 52 runs) | T1 | DONE | 19 | gpu | X1 | Q1, Q3, Q4, Q6, Q7, Q8 |
| X2b | Heads ablation on release 1.0 (4 runs: rotate and complex, warm and cold_drug_tanimoto) | any | DONE | 2 | gpu | X1 | Q7 |
| X9 | Plain-negatives baselines with 3 seeds (uniform_joint and uniform_decoupled; 1 seed on warm), so the paper's central comparison has spread on both sides | T1 | DONE | 2 | gpu | X1 |  |
| X10 | Network-proximity test: are a drug's targets closer to the genes of a disease it helps than of one it harms? (no training; works on unseen drugs that have targets) | T3 | DONE | 2 | cpu | D7 |  |
| X11 | Drug-level check of the two-tower cold-drug result: how much of the polarity AUROC is the drug alone, and how much is the 'no known target' cue (saved predictions, no training) | T3 | DONE | 1 | cpu | X4 |  |
| X12 | Language models and trained models scored on the same matched pairs (are the two accuracies the same quantity, and can they share a table?) | T3 | DONE | 1 | cpu | X4, L2 |  |
| X13 | Do the disease-gene edges behind the mechanism score carry known-drug evidence? (recompute them without it) | T3 | DONE | 2 | cpu | X10 |  |
| X14 | Results by kind of harm label (contraindication, relative contraindication, withdrawn, boxed warning), saved predictions only | T3 | DONE | 1 | cpu | X1, X2, X4 |  |
| X3 | Decision gate on the new runs (rule unchanged) | T1 | DONE | 0.3 | cpu | X2 |  |
| X4 | Two-tower variants on release 1.0: 3 variants x 3 seeds x warm and cold | T1 | DONE | 1.5 | gpu | D7, A4 | Q1, Q3, Q6 |
| X5 | CPU baselines, KEGG baseline and temporal test on release 1.0 | T3 | DONE | 1.5 | cpu | D7 |  |
| X6 | Collect and tabulate the temporal-test scores the deep-model runs produce (scoring itself runs inside each run, see E9) | T3 | DONE | 1 | cpu | X2, X2b, X4 |  |
| X7 | Diagnostics plots (loss per stream, norm vs degree, score vs contraindication count, polarity drift) | T1 | DONE | 1.5 | cpu | X2 |  |
| X8 | Re-score the saved Phase 1 predictions with the strict metrics on Phase 1's own test set | T3 | TODO | 2 | cpu |  |  |

## LLM probe

| ID | Task | Owner | Status | Est. h | Compute | Depends on | Needs |
|---|---|---|---|---|---|---|---|
| L1 | Accept the MedGemma terms (read them first) and get a Hugging Face token, check that all three Q5 models load (the Gemma models need transformers 5.10.1 or later; use the transformers loader if vLLM cannot), run a 20-pair smoke test, and replace the placeholder speeds in config/llm.yaml with measured ones | T3 | DONE | 1.5 | gpu | D7, E11 | Q5 |
| L2 | Run the probe: the models from Q5 x 6 regimes with the name-masked control, 600 pairs | T3 | DONE | 1.5 | gpu | L1, D7 | Q5 |
| L3 | Analyze the probe and make the masked-versus-unmasked figure | T3 | DONE | 1 | cpu | L2 |  |

## Paper

| ID | Task | Owner | Status | Est. h | Compute | Depends on | Needs |
|---|---|---|---|---|---|---|---|
| P1 | Make the paper read its numbers from result files (no typed numbers) | any | DONE | 3 | cpu | X3, X5 |  |
| P2 | Rewrite around the shortcut story: mechanism, strict metrics, gate outcome, temporal test, pilot labelled as pilot | any | DONE | 4 | cpu | P1, D9 |  |
| P3 | Final figures from locked results | any | TODO | 1.5 | cpu | X7, L3 |  |
| P4 | Citation audit and anonymity checklist | any | DONE | 2 | cpu | P2 |  |
| P5 | Slides for the course presentation (plain Typst version: the story, with explanatory text, small drawings and charts) | any | DONE | 3 | cpu | P2 |  |
| P6 | Designed version of the talk in HTML/CSS/JS (same story and numbers as P5) | any | TODO | 4 | cpu | P5 |  |

Estimated hours still open: 10.5 on a CPU (work and short jobs), 0 GPU hours.
