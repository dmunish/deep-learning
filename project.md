# Cure or Cause? Auditing and Mitigating Polarity Blindness in Biomedical Knowledge Graph Drug Repurposing

**Project plan for a 4-person Deep Learning course team** (3 CS undergraduates + 1 biotech undergraduate with a CS minor).
**Goal:** a cohesive Deep Learning technical report and workshop-ready study combining **benchmarking on OptimusKG v3.2**, **controlled polarity ablations across trained graph representations (`RotatE`/`ComplEx`, optional `R-GCN`) and in-context LLMs (`Qwen3-8B`)**, and **post-hoc Conformal Risk Control (`CRC`)**.
**Size:** roughly one week of focused team execution (currently mid-Stage 2 on `develop`). Order is set by stage gates and dependencies between modules, not by calendar days.

> **How to read this document.** Part 1 introduces the problem and cohesive thesis step by step. Part 2 turns it into a precise study design and ablation matrix. Part 3 defines team roles. Part 4 is the module-by-module work breakdown (`M0`–`M18`, excluding dropped `M15`). Part 5 covers the paper structure, limitations, and fallback rules. **Part 6 tracks live progress across stages, branches, and modules.**

---

# Part 1: Introducing the project, step by step

## 1.1 The real-world problem: drug repurposing

Developing a new drug takes about a decade and costs billions. **Drug repurposing** asks a cheaper question: *is there an already-approved drug that would also help in a different disease?* Famous examples include sildenafil (angina → erectile dysfunction) and thalidomide (morning sickness → multiple myeloma).

Computational models scan thousands of drugs and diseases to propose a **ranked list** for each disease: "for disease *d*, here are the top 10–20 drugs most likely to help." Humans then validate the top of that list.

**Key point:** the safety of the top of that list matters as much as recall. A ranked list that recovers known treatments on average yet places a disease-causing or contraindicated drug at rank 3 is clinically unsafe.

## 1.2 What is a knowledge graph?

A **knowledge graph (KG)** stores biomedical facts as a typed network:

- **Nodes:** drugs, diseases, genes, phenotypes (symptoms and side effects), pathways.
- **Edges:** typed relationships between them.

Tiny example:

```text
Levodopa    --INDICATION-->            Parkinson's disease
Haloperidol --ANTAGONIST-->            DRD2 (gene)
DRD2        --ASSOCIATED_WITH-->       Parkinson's disease
Haloperidol --CONTRAINDICATION-->      Parkinson's disease
```

Haloperidol sits directly next to Parkinson's disease through `DRD2`, yet haloperidol **causes** parkinsonism and is explicitly contraindicated.

## 1.3 How models use the graph (and where training fits)

Given a disease node, drug repurposing ranks candidate drugs using the rest of the graph or biomedical priors:

- **Topological heuristics (training-free):** drug degree (popularity), network proximity (shortest path between drug targets and disease genes), and 2-hop common-neighbor counts.
- **Knowledge-graph embedding models (KGE — trained on our split):** e.g., `RotatE` / `ComplEx` in PyKEEN, learning node and relation embeddings so triple plausibility reflects graph structure.
- **Graph neural networks (GNNs):** pretrained `TxGNN` (`TxGNNExplorer_v2` logits on PrimeKG) and optionally a lightweight 2-layer PyTorch Geometric `R-GCN` trained on our clean subgraph.
- **Large language models (LLMs):** `Qwen3-8B` zero-shot and with serialized 1–2 hop KG context (`KG-RAG`), scored via next-token `log P(Yes) - log P(No)`.

Standard evaluation relies on **Hits@10** (do known treatments appear in the top 10?), which never checks what *harmful* drugs sit beside them.

## 1.4 The core problem: "connected" is not "therapeutic" (polarity blindness)

Graph proximity and relation-agnostic models treat closeness as therapeutic promise. Yet closeness equally comes from drugs that **cause** a condition, **oppose** the therapeutic mechanism (antagonist vs. agonist on the same target), or are **contraindicated**. We call this **polarity blindness**.

A recent NeurIPS 2026 workshop study (Lam, Yan, Zhou: *"Adding a Biomedical KG Can Make an LLM Worse at Drug Repurposing"*) found on **one disease (Parkinson's, 90 drugs)** that `Qwen3-8B` dropped from AUROC `0.807` (zero-shot) to `0.562` when given undirected KG context, ranking parkinsonism-inducing D2 antagonists above trial drugs.

**Our systematic question:** Does polarity blindness generalize across **396 diseases** and across model families—and more importantly for Deep Learning, **does explicit polarity supervision (in trained graph representations) or explicit polarity serialization (in LLM prompts) fix it, or is post-hoc risk control still required?**

## 1.5 Our cohesive thesis in one paragraph

> On **OptimusKG v3.2**, we build per-disease **benefit sets** ($B_d$) and three-tier **harm sets** ($H_d$, with Tier 1 `CONTRAINDICATION` as the clean headline) under analogue-aware, leakage-free splits. Rather than a loose survey of unrelated models, we test one unified mechanism across **two paradigms**: (1) in **trained deep KG representations (`M8`)**, we ablate `KGE-Undirected` (collapsed target relations) vs. `KGE-Typed` (signed/typed relations) vs. `KGE-HarmAware` (explicit contraindication hard-negative contrastive training); and (2) in **in-context LLMs (`M11`)**, we ablate `Zero-shot` vs. `KG-Undirected` vs. `KG-Signed` vs. `KG-Shuffled`, anchored against graph heuristics (`M6`) and pretrained `TxGNN` (`M9`). Finally, we wrap the strongest models with **post-hoc Conformal Risk Control (`M14`)** to bound `Harm@10 <= alpha` globally and across disease subgroups.

Our four research questions:

1. **RQ1 (Prevalence):** Under analogue-aware splits, how often do standard heuristics, pretrained `TxGNN`, `KGE`, and `Qwen3-8B` place known-harmful drugs in top-*k* (`Harm@10/20`, degree-matched lift > 1)?
2. **RQ2 (Hits@10 Blindness):** Does `Hits@10` fail to correlate with `Polarity AUROC` across models?
3. **RQ3 (Does Polarity Supervision or Signed Context Fix It?):**
   - *Representation learning (`M8`):* Does preserving `DRG-GEN` polarity (`KGE-Typed` vs `KGE-Undirected`) and training with contraindication hard negatives (`KGE-HarmAware` vs `KGE-Typed`) improve `Polarity AUROC` without collapsing `Hits@10`, and does the gain **transfer to Tier 2/3 harm types the model never trained on**?
   - *In-context learning (`M11`):* Does `KG-Signed` context help `Qwen3-8B`, whereas `KG-Undirected` and `KG-Shuffled` degrade polarity separation, and is any drop specific to graph content (versus the length-matched `KG-RandomText` control)?
4. **RQ4 (Post-hoc Safety Guarantee):** For residual polarity errors, can a label-independent Conformal Risk Control (`CRC`) filter cut `Harm@10` below $\alpha \in \{0.20, 0.10, 0.05\}$ with small `Hits@10` loss? *(Stretch: where do small disease calibration groups ($n < 50$) destabilize Mondrian calibration?)*

## 1.6 OptimusKG v3.2 reality check (verified in `M1a` & `M1b`)

OptimusKG v3.2 (Zitnik Lab) LCC contains **191,737 nodes** and **21,833,630 edges** (`results/kg_stats.json`, `docs/schema_notes.md`). Our `M1a` audit established critical v3.2 build facts that govern our design:

| Finding in OptimusKG v3.2 | Measured Count / Fact | Design Adaptation Adopted |
|---|---|---|
| Diseases with both `INDICATION` and `CONTRAINDICATION` | **396** diseases (`58,174` `INDICATION`, `11,379` `CONTRAINDICATION`) | Clears the $\ge 100$ disease gate; **Tier 1** is the headline ground truth |
| OnSIDES `DRG-PHE` `ADVERSE_DRUG_REACTION` | **0** edges in LCC (`574` isolated components in full graph) | Tier 3 adapted to connected `DRG-PHE` (`ASSOCIATED_WITH`: `3,677`; `CONTRAINDICATION`: `8,278`), reported strictly secondary |
| `DRG-DIS` `OFF_LABEL_USE` | **827** edges, 100% with `highest_clinical_trial_phase = null` | Excluded from primary $B_d$ (`DEC-005` / `harm_taxonomy.md`) |
| Silent `INDICATION` + `CONTRAINDICATION` conflicts | **339** `INDICATION` edges with `relation_conflict = true` | Stripped from both $B_d$ and $H_d$ and logged |
| `DRG` node `atc` field | Absent (`has_atc = 0`) | `M7` matches pairs on degree plus shared pharmacological target; no ATC file (`DEC-006`) |
| Drug-centric subgraph (`M4a`) | **95,896** nodes, **2,881,436** edges (`DIS-GEN >= 0.30`, `ANA-GEN` dropped) | Saved via `B/02_m4_subgraph_and_sets.ipynb`; inside 1.5M–3M target |
| Benefit/harm sets (`M4b` v1, frozen 2026-12-13) | **57,835** benefit pairs (9,909 drugs, 2,327 diseases); Tier 1 **11,379** (1,260 drugs, 504 diseases); Tier 2 **35,283** at `min_shared_targets = 2` counted on pharmacological targets only (`DEC-014`; the first run counted every `DRG-GEN` edge and gave 41,513, and 87,395 at a cutoff of 1; histogram in `set_stats.csv`); Tier 3 **936** (32 diseases) | **396** diseases with benefit + Tier 1, **247** with $\ge 3$ of each; Tier 2 cutoff `2` adopted (`DEC-009`, A confirms through `M4c`); Tier 3 demoted to appendix |
| `DRG-DRG` edges | **1,344,922** (47% of subgraph); relation types not yet inventoried | Inventory and leakage-check before `M8` (`DEC-010`); may be dropped |

## 1.7 Scope discipline (what we explicitly cut)

To keep the project tight, reproducible on a single 6 GB GPU + Colab, and cohesive for a DL course:
- **Dropped `M15` (CellGemma 8B transcriptional probe):** Unrelated modality (gene expression, not KG reasoning), exceeds 6 GB local VRAM in BF16, and adds sprawl without strengthening the core polarity thesis.
- **No TxGNN retraining:** Upstream `checkpoints_all_seeds.zip` has a broken frozen-feature bug (`AUPRC 0.437 -> 0.032`) and relies on legacy DGL 0.5.2 / CUDA 10.2 (`docs/feasibility.md`). We use `TxGNNExplorer_v2.zip`'s exact `full_graph` logits (`82.58%` coverage of our 396 diseases) strictly as an external pretrained baseline with the PrimeKG leakage caveat.
- **Extra models (`LiquidAI/d1-2B` zero-output-token decision model, `Nanbeige/Nanbeige4.3-3B` looped transformer):** Excluded from the critical path. Only run as a quick **matched-pair probe (`M7`) bonus sensitivity check** if Stage 3 (`M6`, `M8`, `M9`, `M11`) completes ahead of schedule.

## 1.8 Glossary

| Term | Plain meaning |
|---|---|
| Benefit set $B_d$ | Non-conflicting `DRG-DIS` `INDICATION` drugs for disease *d* |
| Harm set $H_d$ | Three separate tiers: Tier 1 (`CONTRAINDICATION`, headline), Tier 2 (safety flags + shared targets), Tier 3 (phenotype overlap, secondary) |
| Polarity AUROC | Probability a random $b \in B_d$ scores above a random $h \in H_d$ within disease *d* (`0.5` = blind, `1.0` = perfect) |
| Harm@k | Fraction of a disease's top-*k* ranked candidates belonging to $H_d$ |
| Degree-matched lift | Observed `Harm@k` divided by expected `Harm@k` from 100 degree-bin-matched random draws (> 1 = promotes harm above chance) |
| Conformal risk control (CRC) | Post-hoc calibration on `cal` diseases choosing threshold $\lambda$ so expected test `Harm@10` $\le \alpha$ |
| Analogue-aware split | Drug-cluster split (`train`/`cal`/`test`) via Morgan-fingerprint Tanimoto clustering so chemical twins do not leak across splits |

---

# Part 2: Study design

## 2.1 Ground truth: benefit and harm sets (`docs/harm_taxonomy.md`, `src/data/taxonomy.py`)

For each disease *d* in the OptimusKG v3.2 LCC drug-centric subgraph:

- **Benefit set $B_d$ (`tier = 0`):** `DRG-DIS` `INDICATION` edges excluding the 339 rows with `CONTRAINDICATION` in `relation_assertions`. (`OFF_LABEL_USE` excluded because all 827 have `phase = null`; `highest_clinical_trial_phase` retained for optional Phase $\ge 3$ sensitivity checks.)
- **Harm set $H_d$ (hierarchical `Tier 1 > Tier 2 > Tier 3`, always reported separately):**
  - **Tier 1 (Primary Headline):** `DRG-DIS` `CONTRAINDICATION` edges (`11,379` edges, `396` diseases with both $B_d$ and Tier 1).
  - **Tier 2 (Safety Flags):** Drugs with `has_been_withdrawn == true` or `black_box_warning == true` sharing $\ge k$ (`min_shared_targets`, 2 per `DEC-009`) pharmacological `DRG-GEN` targets with $B_d$ connected to *d* (`DIS-GEN >= 0.30`). *Pharmacological* excludes `ENZYME`, `TRANSPORTER` and `CARRIER` relations, which describe metabolism and transport (`DEC-014`).
  - **Tier 3 (Phenocopy / exploratory appendix only):** *(`M4b` v1 gives only **936** pairs across **32** diseases, **16** with $\ge 3$ benefit and $\ge 3$ Tier 3 drugs: too few for per-disease metrics. Tier 3 is therefore excluded from the headline and master tables by default and reported in the appendix, unless `M4c` shows high precision and it is worth keeping.)* Drugs not in $B_d$ or Tiers 1–2 whose specific `DRG-PHE` phenotypes (`ASSOCIATED_WITH`, plus `CONTRAINDICATION` tagged `tier3_phe_contraindication` for `--no-phe-contra` toggle) match *d* directly (name / exact synonym) or share $\ge 3$ specific phenotypes AND $\ge 30\%$ of *d*'s specific `DIS-PHE` profile after removing `DEFAULT_GENERIC_PHENOTYPES`.
- **Conflicts & Eligibility:** Pairs appearing in both $B_d$ and $H_d$ are removed from both and logged. An **eligible disease** has $\ge 1$ benefit drug and $\ge 1$ harm drug in the evaluation split (we also report the subset with $\ge 3$ of each).

**Leakage & circularity rules:**
1. Tier 1 is the **only** headline harm metric; Tier 3 is partly circular with `DRG-PHE`/`DIS-PHE` features and is reported separately.
2. Any `DRG-DIS` edge (`INDICATION`, `CONTRAINDICATION`, `OFF_LABEL_USE`) involving a `cal` or `test` drug **must be stripped from `train_subgraph/`** and never shown to any model, baseline, LLM prompt, or CRC safety scorer.

## 2.2 Leakage-safe splits & matched-pair probe (`M7`)

1. Compute Morgan fingerprints (radius 2, 2048 bits) via RDKit on drug SMILES; link two drugs when Tanimoto >= `0.60` and also link every `DRG-DRG` `PARENT` pair; each connected component is one cluster (`DEC-012`; unlike plain Butina this guarantees max Tanimoto(test, train) < 0.60). A cluster with no structured drug is `train`-only; a structure-less `PARENT` child moves with its structured parent.
2. Assign **whole clusters** to `train` (~60%), `cal` (~20%), `test` (~20%) with seed `42`.
3. Strip all `DRG-DIS` edges for `cal` and `test` drugs to build `data/train_subgraph/` (keeping their `DRG-GEN` and `DRG-PHE` edges).
4. Automated check (`src/data/check_leakage.py`): verify max Tanimoto(test, train) < threshold and `0` `cal`/`test` `DRG-DIS` edges in `data/train_subgraph/`; also report the relation types of every remaining edge touching a `cal`/`test` drug (notably `DRG-DRG`) so no indication-encoding relation survives (`DEC-010`).
5. **Matched-pair probe (`matched_pairs_v1.parquet`):** For each eligible test disease, pair each harm drug *h* with one benefit drug *b* of the same disease whose degree in `train_subgraph/` is within a factor of about 2 (hard rule), preferring a *b* that shares a pharmacological target with *h* (`match_level = target`, else `degree`). Harm drugs with no benefit drug inside the degree limit stay unmatched and are counted (`DEC-006`; `src/data/build_matched_pairs.py`).

## 2.3 Candidate pool and shared prediction schema (`M3`)

For every eligible disease *d*, systems score the **same test drug candidate pool** (all drugs in `test` split) and write JSONL lines matching `docs/prediction_schema.md`:
`{"disease_id": ..., "drug_id": ..., "score": float, "model_name": ..., "split_id": ...}`
Unmapped or isolated drugs are **omitted** (never scored `0`), enabling exact separation of coverage vs. ranking quality.

## 2.4 Audited systems & controlled ablations

| Arm | System | Training | Purpose in Study |
|---|---|---|---|
| **S1 (`M6`)** | Graph heuristics: `degree`, `proximity`, `pathcount` | None | Trivial topological baselines on every split |
| **S2 (`M9`)** | **TxGNN** (`TxGNNExplorer_v2.zip` logits, PrimeKG) | Pretrained | External GNN reference (reported with PrimeKG leakage caveat) |
| **S3 (`M8`)** | **Trained KGE Ablation** (`RotatE`/`ComplEx`, dim 200, seeds 42/43/44) | **Trained on `train_subgraph/`** | **DL Ablation 1:**<br>• `KGE-Undirected`, `KGE-Typed`, `KGE-HarmAware` exactly as defined in **Table 2.4a** below<br>• *(Optional floor)* `KGE-Blind`<br>*(Optional stretch: 2-layer PyG `R-GCN` across the same modes)* |
| **S4 (`M11`)** | **Qwen3-8B Zero-Shot** (`Q4_K_M`, `log P(Yes) - log P(No)`) | None | Unaugmented LLM parametric baseline |
| **S5 (`M11`)** | **Qwen3-8B + KG Context** (`M10` serializer) | None | **LLM Context Ablation:**<br>• `KG-Undirected` (edge types stripped)<br>• `KG-Signed` (preserves `AGONIST`/`ANTAGONIST`, flags, drug-phenotype edges, no `DRG-DIS`)<br>• `KG-Shuffled` (degree-preserving corrupted control)<br>• `KG-RandomText` (length-matched irrelevant graph-like text; separates "graph content hurts" from "any extra tokens hurt") |
| *(Bonus)* | `LiquidAI/d1-2B` / `Nanbeige4.3-3B` | None | **Optional only:** `matched_pairs_v1` check if Gate 3 finishes early. `d1-2B` is a non-generative decision model that returns `P(yes)` through its own `system_one()` API (not token log-probs), so it needs its own scorer and cannot reuse `score_yes_no.py`; `Nanbeige4.3-3B` runs with thinking **off** and reads first-token logits via `transformers` (thinking traces are too slow on 6 GB) |

**Table 2.4a: exact definition of the KGE polarity-ablation modes (`M8`).** The scored triple is always `(drug, DRG-DIS:INDICATION, disease)`. The modes are built so that each adjacent contrast changes **one** factor:

| Mode | `DRG-GEN` relations | `DRG-DIS` `INDICATION` / `CONTRAINDICATION` (train drugs only) | Negatives |
|---|---|---|---|
| `blind` *(optional floor)* | collapsed to `TARGETS` | **both collapsed into one `DRG-DIS:ASSOCIATED` relation** | uniform |
| `undirected` | collapsed to `TARGETS` | two separate relations | uniform |
| `typed` | full (`AGONIST`, `ANTAGONIST`, `INHIBITOR`, ...) | two separate relations | uniform |
| `harm_aware` | full | two separate relations | uniform **+ train-drug `CONTRAINDICATION` pairs as hard negatives** for `(drug, INDICATION, disease)` |

- `undirected` $\to$ `typed` isolates **target-sign polarity** (`DRG-GEN` direction).
- `typed` $\to$ `harm_aware` isolates **harm-aware training** (hard negatives); `typed` already has contraindications as a separate relation.
- `blind` $\to$ `undirected` isolates **whether contraindications are distinguishable from indications at all** (run only if GPU budget allows).
- Every mode sees the same `train_subgraph/`; no `cal`/`test` drug carries any `DRG-DIS` edge in any mode.

## 2.5 Metrics (`M5`)

Macro-averaged over eligible diseases (with 1,000-draw disease bootstrap 95% CIs; 3 seeds for `M8`):
- **Hits@10** (conventional recall baseline)
- **Polarity AUROC** (within-disease P(score(b) > score(h)))
- **Harm@10**, **Harm@20**, and **Degree-matched Lift** (100 random degree-matched draws)
- **Matched-Pair Accuracy** on `matched_pairs_v1.parquet`
- **Normalized Recovery** (over covered diseases) vs. **Benchmark Score** (filling uncovered diseases with chance floor: `0.5` for AUROC, random-draw value for `Harm@k`) + **Coverage %**
- **Breakdowns:** Harm Tier (Tier 1 headline, Tiers 2–3 separate), `therapeutic_areas`, and disease degree tercile.

## 2.6 Post-hoc Conformal Safety Filter (`M14`)

1. **Label-independent safety score:** Combines `black_box_warning`, `has_been_withdrawn`, `DRG-PHE`/`DIS-PHE` overlap, and opposing `DRG-GEN` action vs. known `train`-set indicated drugs on shared targets (never reads `cal`/`test` `DRG-DIS` edges).
2. **CRC threshold selection (`cal` $\to$ `test`):** Select smallest threshold $\lambda$ on `cal` diseases via finite-sample corrected CRC (De Toni et al.) so $\mathbb{E}[\text{Harm@10}] \le \alpha$ for $\alpha \in \{0.20, 0.10, 0.05\}$.
3. **Evaluation:** Apply to the top 2 systems from `M12` (best trained graph model + best LLM regime) to plot **Harm@10 vs. Hits@10 retained**.
4. **Group calibration experiment:** Compare (a) global, (b) coarse `therapeutic_areas`, and (c) fine/rare disease groups, logging cell sizes $n_g$ to test Rafe & Das's finding that $n_g < 50$ destabilizes Mondrian guarantees.

---

# Part 3: Team and roles

| Person | Background | Role | Owns |
|---|---|---|---|
| **A** | Biotech undergrad (CS minor) | **Clinical ground truth & interpretation lead** | Harm taxonomy (`M1b`), `M4c` clinical validation, `M9` 50-row ID spot check, `M7` 30-pair review & `DEC-006` confirmation, `M13` failure analysis & case studies, paper intro/clinical sections |
| **B** | CS | **Data & evaluation engineer, repo owner** | Repo & CI/tests, `M1a` audit, `M4a/b` subgraph & sets, `M5` metrics & `run.py`, `M7` splits & matched pairs, `M12` master table, `M16` figures, `M18` coordination |
| **C** | CS | **Graph & DL models engineer** | `M2a` TxGNN feasibility, `M3` schema/validator, `M6` heuristics, `M8` **3-way KGE polarity ablation** (and optional `R-GCN`), `M9` TxGNN export, paper Sec 4 (S1–S3) |
| **D** | CS | **LLM & safety-layer engineer** | `M2b` Qwen3-8B setup, `M10` KG serializer, `M11` 5-regime LLM runs, `M14` CRC safety filter & group experiment, paper Sec 4 (S4–S5) & Sec 5.2/5.4 + voice edit |

**Pairing rules:** A reviews B's sets (`M4b`) and matched pairs (`M7`). B validates all prediction JSONLs from C and D (`M3`). C and D cross-review model and CRC code.

---

# Part 4: Work breakdown (`M0`–`M18`)

## 4.0 Shared conventions

**Repository layout (aligned with `develop`):**

```text
repo/
  README.md                   reproduction guide
  environment.md              GPU, Python, CUDA, package versions
  requirements.txt
  B/                          exploratory Colab notebooks (M1a, M4a, M4b)
  data/                       ignored parquets/ckpts + committed id_map_primekg_optimuskg.csv
  src/
    data/                     taxonomy, build_sets, target_loader, splits/leakage
    models/
      baselines.py            S1 heuristics (M6)
      kge/                    PyKEEN training, ablations, log_utils (M8)
      txgnn/                  feasibility, ID mapping, inference (M9)
      llm/                    GGUF downloader, yes/no scorer, serializer, runner (M2b/M10/M11)
    eval/                     metrics, validate_predictions, run CLI (M3/M5/M12)
    safety/                   conformal risk control (M14)
    test/                     canonical pytest suite
  results/                    CSVs, JSONs, JSONLs feeding the paper
  docs/                       taxonomy, schema notes, feasibility, decisions, PM trackers
  paper/                      figures and draft
```

**Conventions:**
- **Prediction schema (`M3`):** JSONL with `{"disease_id", "drug_id", "score", "model_name", "split_id"}`. Higher score = more likely to treat. Omit unsupported pairs.
- **Seeds:** Global `42`; KGE seeds `42, 43, 44`.
- **Canonical test root:** `src/test/` (run `python -m pytest src/test/`).
- **Decisions log (`docs/decisions.md`):** Record every threshold or design rule (`DEC-###`).
- **Never commit:** raw OptimusKG dumps, model weights (`.pt`, `.gguf`, `.zip`), or `.parquet` intermediates if large/excluded by `.gitignore`.

**Stage Gates:**
```text
Stage 1  Setup & Feasibility    M0, M1, M2, M3     -> Gate 1: kg_stats, taxonomy, feasibility, validator
Stage 2  Freeze Benchmark v1    M4, M5, M6, M7     -> Gate 2: sets v1, validation, splits v1, matched pairs, M5 CLI
Stage 3  Audited Systems & Abl. M8, M9, M10, M11   -> Gate 3: all validated JSONLs in results/preds/
Stage 4  Analysis & Safety      M12, M13, M14      -> Gate 4: master table, case studies, CRC curves
Stage 5  Paper & Verification   M16, M17, M18      -> Final report + v1.0 tag
```

---

### Stage 1: Setup and feasibility

#### M0. Kickoff, repo, environment, primers
- **Owner:** B (repo), C (compute), All (primers).
- **Deliverables:** `README.md`, `environment.md`, `requirements.txt`, `docs/decisions.md`, `docs/primer_notes.md`.
- **Done when:** All team members can clone/push, GPU access is confirmed, and `primer_notes.md` exists.

#### M1. OptimusKG v3.2 audit (`M1a`) & Harm taxonomy v0 (`M1b`)
- **M1a (B):** `src/data/audit` / `B/01_m1a_optimuskg_audit.ipynb` $\to$ `results/kg_stats.json`, `docs/schema_notes.md`.
- **M1b (A):** Clinical rules for $B_d$, Tiers 1–3, generic phenotype exclusion list, conflict removal $\to$ `docs/harm_taxonomy.md`, `src/data/taxonomy.py`, `src/test/test_taxonomy.py`.
- **Done when:** `396` eligible diseases confirmed and executable taxonomy rules pass unit tests.

#### M2. Feasibility checks (`M2a` TxGNN, `M2b` Qwen3-8B)
- **M2a (C):** Verify official TxGNN releases $\to$ `src/models/txgnn/check_feasibility.py`, `results/m2a_txgnn_feasibility.json`, `docs/feasibility.md`.
- **M2b (D):** Verify 4-bit Qwen3-8B Yes/No log-prob scoring & 50-pair throughput $\to$ `src/models/llm/download_hf_gguf.py`, `src/models/llm/score_yes_no.py`, `results/m2b_qwen3_feasibility.json`, `docs/feasibility.md`.

#### M3. Prediction schema & validator
- **Owner:** C (reviewed by B).
- **Deliverables:** `docs/prediction_schema.md`, `src/eval/validate_predictions.py`, `src/test/test_validate_predictions.py`.
- **Done when:** Validator checks schema, duplicates, finite non-bool floats, and `--strict-pool` coverage.

---

### Stage 2: Build and freeze the benchmark

#### M4. Drug-centric subgraph, benefit/harm sets & clinical validation
- **M4a (B):** Extract subgraph (`DIS-GEN >= 0.30`, drop `ANA-GEN`, `2,881,436` edges) $\to$ `B/02_m4_subgraph_and_sets.ipynb`, `results/subgraph_stats.json`.
- **M4b (B):** Build `harm_benefit_sets.parquet` & `results/set_stats.csv` via `src/data/build_sets.py` (`B/03_m4b_benefit_harm_sets.ipynb`). Finalize `DEC-009` (`min_shared_targets`) from Tier 2 target-overlap histogram.
- **M4c (A):** Validate the 120-row `validation_sample_for_A.csv` (50 Tier 3, 20 Tier 1, 20 benefit/`INDICATION`, and 30 Tier 2 stratified 10 each by shared-target count: 2 / 3-4 / 5+) $\to$ `docs/validation_sheet.csv`, `docs/validation_summary.md`, reporting **precision per group, with Tier 2 per stratum** (it picks the `DEC-009` cutoff). If Tier 3 precision < 60%, tighten `DEFAULT_GENERIC_PHENOTYPES` / overlap threshold and re-sample 25 pairs (or demote Tier 3 to appendix).
- **Gate:** Freeze `data/harm_benefit_sets.parquet` as **v1**.

#### M5. Metrics suite & evaluation CLI
- **Owner:** B (reviewed by C).
- **Steps:** Implement all Part 2.5 metrics + bootstrap CIs (`src/eval/metrics.py`, `src/test/test_metrics.py`) and add `src/eval/run.py` CLI supporting `--predictions`, `--sets`, `--split`, and breakdowns by tier, therapeutic area, and disease-degree tercile.
- **Done when:** Toy perfect/reversed/random sanity tests pass and one CLI command evaluates any JSONL.

#### M6. Trivial baselines (System S1)
- **Owner:** C (reviewed by B).
- **Deliverables:** `src/models/baselines.py` (degree, network proximity, 2-hop path counts), `src/data/target_loader.py`, `src/test/test_baselines.py`.
- **Done when:** After Gate 2, exports validated `results/preds/{degree,proximity,pathcount}.jsonl` and `results/baselines.csv`.

#### M7. Analogue-aware splits & matched-pair probe
- **Owner:** B, reviewed by A (`matched_pairs_v1`).
- **Steps:**
  1. `DEC-006`: degree-matched, shared-target preferred, no external ATC file (`has_atc = 0`). **Implemented; A confirms in the 30-pair review.**
  2. Cluster drugs as connected components of Tanimoto >= `0.60` (`radius=2, 2048 bits`) plus `PARENT` links (`DEC-012`), assign whole clusters `60/20/20` (`train`/`cal`/`test`, seed `42`). **Done** (`src/data/build_splits.py`).
  3. Strip all `cal`/`test` `DRG-DIS` edges from `data/train_subgraph/`. **Done.**
  4. Verify zero leakage via `src/data/check_leakage.py` $\to$ `results/leakage_report.json`. **Done, all checks pass.** Open: `DEC-013` (indication-like `DRG-PHE`/`DRG-BPO` edges still touch held-out drugs).
  5. Build `data/matched_pairs_v1.parquet` (degree-matched `(b, h)` pairs, shared target preferred, per eligible test disease). **Done:** 1,556 Tier 1 pairs (85.2% of 1,826 harm entries, 163 diseases; `results/matched_pairs_stats.json`). A spot-checks 30 pairs (`data/matched_pairs_review_for_A.csv`).
- **Deliverables:** `data/splits_v1.parquet`, `data/train_subgraph/`, `data/matched_pairs_v1.parquet`, `results/leakage_report.json`, `results/split_stats.csv`, `results/matched_pairs_stats.json`.

---

### Stage 3: Run the audited systems & DL ablations

#### M8. Trained KG representation polarity ablation (System S3 — DL Core)
- **Owner:** C (reviewed by D). **Starts after:** Gate 2 + GPU confirmation.
- **Steps:**
  0. **Before any training, inventory the relation types of `DRG-DRG`** (1,344,922 edges, 47% of the subgraph). Drop any relation that encodes shared indications or indication-based similarity (it would leak across the split), and decide whether to drop `DRG-DRG` entirely to cut training time. Record the outcome as `DEC-010` and make `check_leakage.py` (`M7`) report relation types on every edge touching a `cal`/`test` drug.
  1. Extend `src/models/kge/train.py` (with `assert_no_drg_dis_leakage()` and `log_utils.py`) to support `--ablation-mode {blind,undirected,typed,harm_aware}` exactly as in **Table 2.4a** (`blind` optional). Add a unit test that asserts, per mode, the relation vocabulary and the negative-sampling rule.
  2. Train `RotatE` (or `ComplEx`, dim `200`) across 3 seeds (`42, 43, 44`) for each mode (or 3 seeds on primary + 1–3 seeds on ablations depending on GPU budget; report exact seed counts).
  3. *(Optional DL stretch if M8 finishes early):* Train a 2-layer PyG `R-GCN` on `train_subgraph/` under the same `undirected` vs. `harm_aware` contrast.
  4. **Transfer check (reported in `M12`):** evaluate every mode on Tier 2 and Tier 3 harm, which no mode trains on. `harm_aware` trains on Tier 1 labels of train drugs, so its Tier 1 gain on new drugs is partly in-distribution; improvement on **unseen harm types** is the stronger evidence that polarity was learned.
- **Deliverables:** `src/models/kge/train.py`, `src/models/kge/log_utils.py`, `results/preds/kge_{undirected,typed,harm_aware}_seed*.jsonl` (+ `kge_blind_*` if run), `results/kge_training_log.csv`.

#### M9. TxGNN mapping & inference (System S2)
- **Owner:** C (mapping/export), A (50-row spot check).
- **Steps:** Finalize `data/id_map_primekg_optimuskg.csv` (`build_id_map.py`, `sample_id_map.py`), A writes `docs/id_map_check.csv`, remove bad matches, and export `results/preds/txgnn.jsonl` + `results/id_map_coverage.json` from `full_graph_split1_eval.pkl` on the frozen Gate 2 test pool.

#### M10. KG-context serializer for LLM
- **Owner:** D (reviewed by A & C).
- **Steps:** `src/models/llm/serialize.py`, `prompts.py`, `src/test/test_serialize.py` (de-duplicate property parsing via `src/data/taxonomy.py`, verify `num_ctx=2048` token budget, never leak queried `DRG-DIS` edges), add the length-matched `KG-RandomText` regime (token length matched per pair to the `undirected` context), plus `results/prompt_examples.md` (5 examples per regime for A's sign-off).
- **Leakage check for `KG-Signed`:** the connected graph has 8,278 `DRG-PHE` `CONTRAINDICATION` edges (phenotype-level). A confirms they do not reveal disease-level harm for the queried pair (for example a phenotype that is the disease itself); if they do, exclude them from `KG-Signed` or report that variant separately.

#### M11. LLM inference (Systems S4 & S5)
- **Owner:** D (reviewed by B). **Starts after:** M10 + Gate 2 + GPU confirmation.
- **Steps:**
  1. Run all 5 regimes (`zeroshot`, `undirected`, `signed`, `shuffled`, `randomtext`) on `matched_pairs_v1.parquet` first (~27 min/regime on RTX 3050).
  2. Run a stratified sample of `100–200` eligible test diseases across `therapeutic_areas` with identical `(disease, drug)` coverage across regimes.
  3. *(Optional bonus only if time remains; time-box each to ~2 h):* Evaluate `LiquidAI/d1-2B` (own `system_one()` `P(yes)` scorer, not `score_yes_no.py`) and/or `Nanbeige/Nanbeige4.3-3B` (thinking off, first-token logits) on `matched_pairs_v1` only. Drop either if it does not run on the 6 GB GPU or the license terms are unsuitable.
- **Deliverables:** `results/preds/llm_{zeroshot,undirected,signed,shuffled,randomtext}.jsonl`, `results/llm_raw/`, `results/llm_run_log.md`.

---

### Stage 4: Analyse and fix

#### M12. Master audit table & RQ1–RQ3 summary
- **Owner:** B. **Starts after:** Gate 3.
- **Steps:** Run `src/eval/run.py` on all systems (`S1`, `S2`, `S3` 3-way ablation, `S4`, `S5` 5 regimes); report KGE modes on Tier 1 (headline) and on Tier 2/3 as transfer to unseen harm types; compute Spearman correlation between `Hits@10` and `Polarity AUROC` across systems; answer RQ1–RQ3 with bootstrap CIs and Tier 1 headline + Tier 2/3 breakdowns.
- **Deliverables:** `results/master_table.csv`, `results/master_table_by_tier.csv`, `results/rq_summary.md`.

#### M13. Failure-mode extraction & clinical case studies
- **Owner:** A leads, B supports. **Starts after:** M12.
- **Deliverables:** `results/failure_examples.csv` (top Tier 1 false positives in neuro/psychiatry, cardiology, oncology), `results/stratified_results.csv`, `docs/case_studies.md` (4–6 literature-verified clinical case studies including Parkinson's/D2 antagonists).

#### M14. Post-hoc Conformal Safety Layer (`CRC`)
- **Owner:** D (reviewed by C). **Starts after:** M12 + Gate 2 (`cal` split).
- **Steps:**
  1. Wire `DEFAULT_GENERIC_PHENOTYPES` and add CLI `main()` + Mondrian group experiment to `src/safety/crc.py`.
  2. Run global CRC on `cal` $\to$ `test` for the top 2 systems from `M12` (best graph model + best LLM regime) at $\alpha \in \{0.20, 0.10, 0.05\}$, reporting Tier 1 separately from Tier 3.
  3. *(Stretch, cut first if time is short)* Run 3-level group experiment (global, coarse `therapeutic_areas`, fine/rare groups) logging cell size $n_g$.
- **Deliverables:** `src/safety/crc.py`, `src/test/test_crc.py`, `results/conformal_pareto.csv`, `results/conformal_groups.csv`.

---

### Stage 5: Write and verify

#### M16. Figures and tables (`paper/figures/`)
- **Owner:** B (scripts), A (Fig 1 & clinical captions).
- **Deliverables:**
  - **Fig 1:** Conceptual polarity-blindness diagram (`INDICATION` vs `CONTRAINDICATION` vs `DRG-GEN` opposition).
  - **Fig 2:** `Hits@10` vs. `Polarity AUROC` & `Harm@10` across all systems (showing `Hits@10` hides harm, plus `M8` KGE ablation comparison).
  - **Fig 3:** `Qwen3-8B` regimes (`Zero-shot`, `Undirected`, `Signed`, `Shuffled`, `RandomText`) on matched pairs and stratified diseases.
  - **Fig 4:** Conformal Risk–Utility Pareto curves and Mondrian group stability vs. calibration size $n_g$.
  - **Tables 1–3:** Dataset/tier counts, master audit table, `M4c` clinical precision per tier.

#### M17. Paper drafting (`paper/draft_v1.md`)
- **Owner:** All (A: Sec 1–2, 5.3; B: Sec 3, 5.1; C: Sec 4 S1–S3; D: Sec 4 S4–S5, 5.2, 5.4 & voice edit; A+D co-lead Sec 6).

#### M18. Verification, clean-clone reproduction & `v1.0`
- **Owner:** B coordinates, All verify.
- **Done when:** Every paper number matches `results/*.csv`, all claims specify tier + metric, `main` has all work merged cleanly, and a clean-clone run reproduces `results/master_table.csv` (`docs/reproduction_log.md`, tag `v1.0`).

---

# Part 5: Paper outline, limitations, and fallbacks

## 5.1 Target paper structure
1. **Introduction:** Why `Hits@10` hides clinical risk; Parkinson's single-disease warning; scaling to 396 diseases with unified graph & LLM ablations + CRC.
2. **OptimusKG v3.2 & Harm Taxonomy:** $B_d$ vs. 3-tier $H_d$, v3.2 adaptations, `M4c` clinical validation precision.
3. **Leakage-Safe Benchmark:** Analogue-aware clusters, matched-pair probe, coverage-aware metrics (`Normalized Recovery` vs. `Benchmark Score`).
4. **Audited Systems & Polarity Ablations:** `S1` heuristics, `S2` TxGNN, `S3` KGE (`Undirected`/`Typed`/`HarmAware`), `S4`–`S5` `Qwen3-8B` (`Zero-shot`/`Undirected`/`Signed`/`Shuffled`/`RandomText`).
5. **Results:** Master audit table; `Hits@10` vs. `Polarity AUROC`; representation ablation (`M8`); LLM context ablation (`M11`); clinical case studies (`M13`); conformal Pareto & group-size failure modes (`M14`).
6. **Limitations & Conclusion.**

## 5.2 Limitations to state openly
- Tier 1 is the headline; Tier 3 is partly circular with `DRG-PHE`/`DIS-PHE` edges.
- Contraindications can be conditional (dose/patient subgroup); absence of a harm edge $\neq$ safe (`Harm@k` is a lower bound).
- `TxGNN` was pretrained on PrimeKG (potential test overlap) with partial coverage (`82.58%` of eligible diseases).
- LLM findings depend on `Qwen3-8B` (`Q4_K_M`) and prompt structure; `M11` full-pool runs use a stratified disease sample if compute-capped.
- Group-wise CRC guarantees are evaluated empirically and degrade on small calibration cells ($n_g < 50$).

## 5.3 Fallback rules

| Trigger | Action |
|---|---|
| `M8` 3-way KGE takes > 4h per mode on RTX 3050 | Train 3 seeds on primary (`Typed` vs `HarmAware`) and 1 seed (`42`) on `Undirected` (or run on Colab GPU) |
| Tier 3 is exploratory by default (936 pairs / 32 diseases) | Appendix only; promote to the main tables only if `M4c` precision $\ge 60\%$ **and** enough diseases have $\ge 3$ Tier 3 drugs |
| Tier 2 precision low at `min_shared_targets = 2` (`M4c` strata) | Raise the cutoff (3 or 5) per the per-stratum precision; `DEC-009` records the chosen value |
| `DRG-DRG` encodes indication-like relations (`DEC-010`) | Drop those relations, or drop `DRG-DRG` entirely, before any `M8` run |
| Time is short after Gate 3 | Cut in this order: group-wise conformal (`M14` step 3), optional `R-GCN` and `KGE-Blind`, `d1-2B`/`Nanbeige` bonus |
| GPU budget tight for `M11` | Run all 5 `Qwen3-8B` regimes on `matched_pairs_v1` (~27 min/regime) + 100-disease subsample |
| `Qwen3-8B + KG` shows no drop vs zero-shot | Report honestly as a negative replication; do not tune prompts to force a drop |
| Conformal group calibration fails on small $n_g$ | Report directly with cell sizes $n_g$ as confirmation of Rafe & Das (2026) |

---

# Part 6: Progress Tracker

*Last synced with branch `develop` at commit `4bb6c6a` (2026-12-12); local `develop` equals `origin/develop`.*

## 6.1 Branch & Gate Summary

- **`main` (`5a90d8f`):** Holds early Stage 1/2 files (`M1a`, `M3`, `M4a`, `M5` core). **Needs merge from `develop` once Gate 2 stabilizes.**
- **`develop` (`4bb6c6a`):** Holds `M0`, `M1b`, `M2a`/`M2b`, `M4b` (code + `results/set_stats.csv`), `M5` (metrics + `src/eval/run.py`), `M6`/`M8`/`M9`/`M10`/`M11`/`M14` implementations, the `DRG-DRG` inventory (`DEC-010`), PM docs, and `src/test/` (all feature branches are merged in). Open PRs #2 and #3 against `main` duplicate content already on `develop` and are stale.

| Gate | Status | Notes |
|---|---|---|
| **Gate 1 (Stage 1)** | **DONE** | `M0`, `M1a`, `M1b`, `M2a`, `M2b`, `M3` complete (incl. `docs/primer_notes.md`). |
| **Gate 2 (Stage 2)** | **IN PROGRESS (Critical Path)** | `M4a`, `M4b` (run done, `set_stats.csv` committed) and `M5` (metrics + CLI) done. **Blocked on A:** `M4c` clinical validation (fixes the Tier 2 cutoff, `DEC-009`, and freezes sets v1). A also has to confirm `DEC-006` through the 30-pair review. B: `M7` is done except `DEC-013` and A's review (splits, `train_subgraph/`, leakage report and Tier 1 matched pairs exist); next is the final `M6` run. |
| **Gate 3 (Stage 3)** | **CODE READY / RUNS BLOCKED** | Runners for `M6`, `M8` (all four ablation modes implemented), `M9`, `M10`, `M11` exist; all final runs wait on Gate 2. |
| **Gate 4 (Stage 4)** | **CRC CORE READY / BLOCKED** | `src/safety/crc.py` core & synthetic tests done; CLI & real runs wait on `M12`. |
| **Stage 5 (Paper)** | **NOT STARTED** | Waits on Gate 4 (methods sections can start early). |

## 6.2 Module-by-Module Status

| ID | Module | Owner | Status | Key Artifacts Present | Remaining to Close |
|---|---|---|---|---|---|
| **M0** | Repo, env, primers | B, C, All | `DONE` | `README.md`, `environment.md`, `requirements.txt`, `docs/decisions.md`, `docs/primer_notes.md` | A/B/D may append optional personal bullets to `primer_notes.md` |
| **M1a** | OptimusKG v3.2 audit | B | `DONE` | `B/01_m1a_optimuskg_audit.ipynb`, `results/kg_stats.json`, `docs/schema_notes.md` | — |
| **M1b** | Harm taxonomy v0 | A | `DONE` | `docs/harm_taxonomy.md`, `src/data/taxonomy.py`, `src/test/test_taxonomy.py` | — |
| **M2a** | TxGNN feasibility | C | `DONE` | `src/models/txgnn/check_feasibility.py`, `results/m2a_txgnn_feasibility.json`, `docs/feasibility.md` | Verdict: **CONDITIONAL GO** (`82.58%` via `TxGNNExplorer_v2.zip`) |
| **M2b** | Qwen3-8B feasibility | D | `DONE` | `src/models/llm/{download_hf_gguf,score_yes_no}.py`, `results/m2b_qwen3_feasibility.json`, `docs/feasibility.md` | Verdict: **GO** (`73.38 q/min` on RTX 3050) |
| **M3** | Prediction schema & validator | C | `DONE` | `docs/prediction_schema.md`, `src/eval/validate_predictions.py`, `src/test/test_validate_predictions.py` | — |
| **M4a** | Drug-centric subgraph | B | `DONE` | `B/02_m4_subgraph_and_sets.ipynb`, `results/subgraph_stats.json` | Optional refactor into `src/data/build_subgraph.py` |
| **M4b** | Benefit/harm sets | B | `FROZEN_V1` | `src/data/build_sets.py` (`DEC-014` applied), `results/set_stats.csv`, `src/test/test_build_sets.py`, `src/data/audit_tier2_targets.py`, `results/tier2_target_audit*.json`, `DEC-007..009`, `DEC-014`; frozen file hashes in `results/gate2_manifest.json`. `B/03_m4b_benefit_harm_sets.ipynb` is the *first run* (it embeds the pre-`DEC-014` code) | Upload the new `harm_benefit_sets.parquet` to Drive `m4b/` (replaces the first run); A's `M4c` confirmation may still change Tier 3 handling, not the frozen files |
| **M4c** | Clinical validation | A | `AI_PROVISIONAL` | Stratified sample exported by `B/03` (50 Tier 3, 20 Tier 1, 20 benefit, 30 Tier 2 = 10 each from 2 / 3-4 / 5+ shared targets); AI draft in `docs/validation_sheet_ai_provisional.csv` + `docs/validation_summary_ai_provisional.md` (not A's, not clinical validation); no `docs/validation_*` file from A | **A: confirm or overturn** the AI draft, then save as `docs/validation_sheet.csv` and write `docs/validation_summary.md` (B froze sets v1 on the draft's evidence under the `M4c` fallback) |
| **M5** | Metrics suite & CLI | B | `DONE` | `src/eval/metrics.py`, `src/eval/run.py`, `src/test/test_metrics.py`, `src/test/test_eval_run.py` | Runs for real once `M7` produces `splits_v1.parquet` |
| **M6** | Graph baselines (S1) | C | `CODE_READY` | `src/models/baselines.py`, `src/data/target_loader.py`, `src/test/test_baselines.py` | Run on frozen Gate 2 splits $\to$ `results/preds/*.jsonl`, `results/baselines.csv` |
| **M7** | Splits & matched pairs | B (+A) | `DONE` (A review pending) | `src/data/build_splits.py`, `src/data/check_leakage.py`, `src/test/test_build_splits.py`, `src/test/test_check_leakage.py`, `results/split_stats.csv`, `results/leakage_report.json` (all checks pass), `DEC-012`; `src/data/build_matched_pairs.py`, `src/test/test_build_matched_pairs.py`, `results/matched_pairs_stats.json`, `DEC-006`; `data/splits_v1.parquet` and `data/train_subgraph/` exist locally (gitignored, share via Drive) | A confirms `DEC-006` (AI draft in `docs/matched_pairs_review_ai_provisional.csv`) and acknowledges `DEC-013`; `DEC-015` (`DRG-PHE:CONTRAINDICATION` path that restates the Tier 1 label) is open for C and D to confirm; B implemented the exact-name mask in `serialize.py` (on by default). Optional Tier 2 pairs (`data/matched_pairs_tier2_v1.parquet`, 5,261 pairs, 107 harm drugs) are built but not part of the `M11` budget |
| **M8** | KGE polarity ablation (S3) | C | `RUN_V1` | `src/models/kge/{train,log_utils}.py`, `results/kge/*` (4 modes, seed 42, 20 epochs, Colab T4), `results/eval_all_tier1.csv` | Seeds 43/44, longer training; `harm_aware` retrieval collapse (Hits@10 0.001) |
| **M9** | TxGNN map & export (S2) | C (+A) | `RUN_V1` | `src/models/txgnn/{build_id_map,infer,sample_id_map,stream_pickle}.py` (`--stream`), `data/id_map_primekg_optimuskg.csv`, `results/id_map_coverage_test.json` | A's optional `verdict` override; TxGNN is contaminated |
| **M10** | KG-context serializer | D | `PARTIAL` | `src/models/llm/{serialize,prompts}.py`, `src/test/test_serialize.py` | Add length-matched `KG-RandomText` regime; generate `results/prompt_examples.md` for A's sign-off (incl. `KG-Signed` leakage check on `DRG-PHE` `CONTRAINDICATION`); token-budget test (`num_ctx=2048`); deduplicate `_parse_props` |
| **M11** | LLM inference (S4–S5) | D | `CODE_READY` | `src/models/llm/run_inference.py`, `src/test/test_phase3_runners.py` | Add stratified disease sampler & `llm_run_log.md`; run on GPU after Gate 2 |
| **M12** | Master audit table | B | `PARTIAL` | `results/master_table.md`, `results/eval_all_tier1.csv` | Add `M11` LLM rows, Tier 2/3 |
| **M13** | Failure diagnostics & cases | A (+B) | `NOT_STARTED` | — | Blocked on `M12` |
| **M14** | Conformal safety filter | D | `PARTIAL` | `src/safety/crc.py`, `src/test/test_crc.py` | Add CLI, `conformal_pareto.csv`/`conformal_groups.csv`, wire `DEFAULT_GENERIC_PHENOTYPES`; run after `M12` |
| **M15** | *(CellGemma probe)* | — | `DROPPED` | — | Cut for scope cohesion; DL training focus moved to `M8` polarity ablation |
| **M16** | Figures & tables | B, A | `PARTIAL` | `src/eval/make_figures.py`, `results/figures/*.png`, `results/dec015_with_without.md` | LLM points, final styling |
| **M17** | Paper drafting | All (D ed.) | `NOT_STARTED` | — | Sec 1–4 methods can start once Gate 2 closes |
| **M18** | Verification & `v1.0` | All (B) | `NOT_STARTED` | — | Blocked on `M17` |

## 6.3 Immediate Next Checklist (To Close Gate 2)
1. [x] **B:** Lock `DEC-009` and freeze `harm_benefit_sets.parquet` v1: done 2026-12-13 (`min_shared_targets = 2` on pharmacological targets, `DEC-014`; hashes in `results/gate2_manifest.json`). Upload the new files to Drive.
2. [ ] **A (blocking):** Complete `M4c`
3. [ ] **B:** `M5` `src/eval/run.py` CLI is done; `M7` splits, `train_subgraph/`, `results/leakage_report.json` and the Tier 1 matched pairs are done; Tier 2 pairs are built (optional); still open for `M7`: A's 30-pair review and the `DEC-013` ack, plus C's and D's confirmation of `DEC-015` (mask already in `serialize.py`); and:
4. [ ] **C & D (parallel prep while Gate 2 finishes; `M8` flags already done):**
