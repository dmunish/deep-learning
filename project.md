# Cure or Cause? Auditing Polarity Blindness in Biomedical Knowledge Graph Drug Repurposing

**Project plan for a 4-person Deep Learning course team** (3 CS undergraduates + 1 biotech undergraduate with a CS minor).
**Goal:** a workshop-style paper or technical report with almost no model training: evaluation, existing checkpoints, post-hoc methods, and LLM inference.
**Size:** roughly one week of focused team effort. Order is set by dependencies between modules, not by calendar days.

> **How to read this document.** Part 1 builds the idea from zero, one concept at a time. Part 2 turns it into a precise study design. Part 3 says who does what. Part 4 is the work breakdown: every module lists its owner, inputs, numbered steps, the exact file it produces, and a "done when" test. Part 5 covers the paper, risks and fallbacks. If you only want to start working, read Part 1.1–1.6, then jump to Part 4 and find your module.

---

# Part 1: Introducing the project, step by step

## 1.1 The real-world problem: drug repurposing

Developing a new drug takes about a decade and costs billions. **Drug repurposing** asks a cheaper question: *is there an already-approved drug that would also help in a different disease?* Famous examples: sildenafil (angina → erectile dysfunction), thalidomide (morning sickness → multiple myeloma).

Computers can help by scanning thousands of drugs and thousands of diseases and proposing a **ranked list** for each disease: "for disease D, here are the 20 drugs most likely to help." Humans then check the top of the list in the lab.

**Key point:** the quality of the top of that list matters most. A list that looks good on average but contains a dangerous drug at rank 3 is a bad list.

## 1.2 What is a knowledge graph?

A **knowledge graph (KG)** stores facts as a network:

- **Nodes** are things: drugs, diseases, genes, phenotypes (symptoms and side effects), pathways.
- **Edges** are typed relationships between them.

Tiny example:

```
Levodopa --INDICATION--> Parkinson's disease
Haloperidol --ANTAGONIST--> DRD2 (gene)
DRD2 (gene) --ASSOCIATED_WITH--> Parkinson's disease
Haloperidol --ADVERSE_DRUG_REACTION--> Parkinsonism (phenotype)
```

Look at the last two lines. Haloperidol is connected to Parkinson's disease through a gene *and* through a side effect, yet haloperidol **causes** parkinsonism; it does not treat it. Hold that thought.

## 1.3 How a model uses the graph (link prediction)

**Link prediction** means: given a disease node, predict which drug nodes are likely to have a "treats" edge to it, using the rest of the graph as evidence. Models include:

- **Simple heuristics**: rank drugs by how many connections they have (popularity), or by how close they are to the disease in the graph.
- **Knowledge-graph embedding models (KGE)**, e.g., RotatE, ComplEx: learn a vector per node so that connected nodes sit near each other.
- **Graph neural networks (GNN)**, e.g., TxGNN: pass messages along edges to build node representations.
- **Large language models (LLMs)**: ask "does drug X treat disease Y?", optionally pasting in facts from the graph (this is called KG-RAG).

The standard score is **Hits@10**: do the known true treatments appear in the model's top 10?

## 1.4 The problem: "connected" is not "therapeutic"

Most of these models learn *closeness*. Closeness can come from a drug that **cures** the disease, but equally from a drug that **causes** it, **worsens** it, or is **contraindicated** for it (should not be given). An antagonist and an agonist of the same receptor look alike to a model that ignores the sign of the effect. A drug whose side effects mimic a disease's symptoms also sits right next to that disease.

We call this **polarity blindness**: the model cannot tell the *direction* of the relationship.

Why Hits@10 hides it: Hits@10 only checks whether the true treatments are near the top. It never asks what *else* is near the top. A list can score well on Hits@10 and also contain three drugs that cause the disease.

## 1.5 Evidence that this really happens

A NeurIPS 2026 *workshop* paper (Lam, Yan, Zhou: "Adding a Biomedical KG Can Make an LLM Worse at Drug Repurposing") reports, for **one disease (Parkinson's, 90 drugs)**:

- Qwen3-8B alone: AUROC **0.807**.
- Qwen3-8B with undirected knowledge-graph context (ChEMBL + Open Targets): AUROC **0.562** (drop of 0.243, 95% CI [−0.466, −0.021]).
- Shuffled or target-permuted graphs made it even worse.
- Association ranked parkinsonism-inducing D2 antagonists above every drug that entered a Parkinson's trial. A GNN showed the same mismatch on breast cancer and glioblastoma.

Caveats: this is one disease (plus two for the GNN), not a systematic study, and we only read the abstract. It is a warning, not proof of a general phenomenon. **Testing whether it generalises is exactly our project.**

## 1.6 What is already done, and what is open

Our literature check (seven Asta reports plus first-hand reading of key papers) found:

| Topic | Status | What it means for us |
|---|---|---|
| Systematic count of how many top repurposing candidates are known to cause or be contraindicated for the disease | **Open** (confirmed by three independent reports) | This is our gap |
| Signed multi-omics KG foundation model (SIGMA-KG / FLASH, Mottaqi et al. 2026) | Exists; it does not study contraindications or adverse events | We do **not** build our own signed GNN; weak novelty and needs training |
| Post-hoc conformal risk control to bound unwanted items in ranked lists (De Toni et al., RecSys 2025) | Published for generic recommenders | We *apply* it to drug repurposing; we don't claim the mechanism |
| Group-wise (Mondrian) conformal calibration (Rafe & Das 2026) | Gets *worse* when calibration groups are small (n ≈ 32–45) | We treat group guarantees as an **empirical question**, not a promise |
| LLM literature agents as checkers (BioKGBench) | Unreliable (61.5–64.5% on a task where chance is 50%) | We do not use LLM judges as ground truth |

## 1.7 Our project in one paragraph

> We use **OptimusKG**, a new open biomedical knowledge graph, to build, for each disease, a **benefit set** (drugs that treat it) and a **harm set** (drugs that are contraindicated, withdrawn/black-boxed, or cause matching side effects). We then **audit** five kinds of systems (simple heuristics, a pretrained GNN, a quick embedding model, a zero-shot LLM, and an LLM given graph context, including a shuffled-graph control) and measure whether each ranks benefit drugs above harm drugs. Finally we test a **post-hoc conformal safety filter** that removes risky candidates while keeping most true treatments. Almost nothing is trained from scratch.

Our four research questions:

1. **RQ1 (prevalence):** How often do standard systems place known-harmful drugs in a disease's top-k, compared with degree-matched random drugs?
2. **RQ2 (polarity):** For the same disease, do systems score benefit drugs above harm drugs (polarity AUROC), and does Hits@10 predict this? (We expect it does not.)
3. **RQ3 (does context help?):** For LLMs, does adding graph context with direction/sign information (signed) help, while unlabeled context (undirected) and shuffled context hurt?
4. **RQ4 (fix):** Can a calibrated filter cut Harm@10 to a target level α with a small loss of true treatments, overall and within disease groups?

Everything is reported honestly, including negative results. If RQ1–RQ2 show no polarity problem, that is also a publishable finding.

## 1.8 What is OptimusKG, and what do we take from it?

OptimusKG (Zitnik Lab, arXiv 2604.27269, *Scientific Data* 2026) has about 191K nodes of 10 types and about 21.8M edges of 27 types. It succeeds PrimeKG. Fields we use (names as given in the paper and README; **verify them after loading**, since release builds differ slightly):

| Need | Where it lives |
|---|---|
| Treats / contraindicated / off-label | `DRG-DIS` edges labelled `INDICATION`, `CONTRAINDICATION`, `OFF_LABEL_USE`, with `highest_clinical_trial_phase` and `reference_ids` (70,380 edges; per-label counts are not published, so we compute them) |
| Drug safety flags | `black_box_warning`, `has_been_withdrawn` on drug nodes |
| Side effects | `DRG-PHE` edges with `ADVERSE_DRUG_REACTION` (from OnSIDES) |
| Disease symptoms | `DIS-PHE` edges |
| Direction of drug action on genes | `DRG-GEN` relation types (`AGONIST`, `ANTAGONIST`, `INHIBITOR`, `ACTIVATOR`, `INVERSE_AGONIST`, ...) and `mechanisms_of_action` text |
| Chemistry | drug SMILES / InChI |
| Grouping | disease `therapeutic_areas`; edge `sources` (provenance) |
| Loading | `pip install optimuskg`; `optimuskg.load_graph(lcc=True)` returns Polars frames |

No link-prediction benchmark or baseline has been published for OptimusKG, so a careful first audit is useful on its own.

## 1.9 Where CellGemma fits (optional side experiment, not the core)

CellGemma (`google/cellgemma-e4b`, Dec 2026) is an 8B-parameter language model that predicts how a cell's gene expression changes after a perturbation (drug, gene knockdown, cytokine). It is **not** a knowledge-graph model, and retraining it is out of reach (500B-token pretraining, 512 TPU chips; its numeric decoder is per-dataset).

We use it in two ways:

1. **Core (free):** borrow three evaluation ideas from the paper: (a) report both *Normalized Recovery* (score over the cases a system can handle) and a *Benchmark Score* (penalises systems that can't handle many cases); (b) **analogue-aware splits**, because holding out a drug while keeping its chemical analogues in training inflates results; (c) always report the **trivial baseline on every split**, since many deep models fail to beat a population mean.
2. **Optional (inference only):** ask whether the drug's *predicted transcriptional effect* separates benefit drugs from harm drugs in cases where graph models fail. Cut this first if time is short.

## 1.10 Glossary

| Term | Plain meaning |
|---|---|
| Benefit set B_d | Drugs known to treat disease d |
| Harm set H_d | Drugs known to cause, worsen, or be contraindicated for d (3 tiers, Part 2.1) |
| Polarity AUROC | Probability that a random benefit drug is scored higher than a random harm drug for the same disease. 0.5 = blind, 1.0 = perfect |
| Harm@k | Share of a disease's top-k list that is in H_d |
| Degree | Number of edges a node has (a popularity proxy) |
| ATC | WHO drug classification code (drug class) |
| MedDRA | Standard medical vocabulary used for side-effect terms |
| Tanimoto similarity | Chemical similarity of two drugs from their fingerprints (0–1) |
| Conformal risk control (CRC) | A recipe that picks a filter threshold on held-out data so that the *expected* loss (here: harm in the list) stays below a chosen α |
| Calibration split | Held-out diseases/drugs used only to choose the CRC threshold |
| KG-RAG | Giving an LLM facts retrieved from a KG inside its prompt |

---

# Part 2: Study design

## 2.1 Ground truth: benefit and harm sets

For each disease *d*, from OptimusKG:

- **Benefit set B_d:** drugs with a `DRG-DIS` `INDICATION` edge, plus `OFF_LABEL_USE` edges with `highest_clinical_trial_phase` ≥ 3.
- **Harm set H_d**, three tiers kept separate in all reporting:
  - **Tier 1 (explicit contraindication):** `DRG-DIS` `CONTRAINDICATION` edges. **This is the primary harm definition.**
  - **Tier 2 (safety flags):** drugs with `has_been_withdrawn = True` or `black_box_warning = True` that are connected to d or share targets with B_d.
  - **Tier 3 (iatrogenic / phenocopy):** drugs whose `ADVERSE_DRUG_REACTION` phenotypes match d (direct MedDRA→Mondo mapping, or phenotype overlap with d's `DIS-PHE` profile above a threshold).
- **Conflicts:** a drug appearing in both B_d and H_d for the same disease is removed from both and counted in the dataset statistics.
- **Eligible disease:** at least 1 benefit drug and at least 1 harm drug in the test split (for stable per-disease numbers we also report results restricted to diseases with ≥3 of each).

**Important honesty note on circularity.** Tier 3 is *defined* from graph content (side-effect and symptom edges) that models can also see. A model or filter that uses those edges will look good on Tier 3 partly by construction. So: Tier 1 is the headline; Tier 2 and 3 are reported separately and interpreted as "does the system use safety information", not as independent clinical truth. Likewise, **the queried drug-disease edge itself must never appear in any model's input or LLM context** (otherwise a `CONTRAINDICATION` edge simply gives away the answer).

## 2.2 Leakage-safe splits (borrowed from CellGemma)

Random edge splits let a model see a drug's near-twin in training. We build **analogue-aware splits**:

1. Cluster all drugs that have SMILES by Morgan-fingerprint Tanimoto similarity (and group drugs sharing the same primary target or ATC level-4 class).
2. Assign **whole clusters** to `train`, `cal` (calibration for conformal) or `test`, roughly 60/20/20 by number of drugs.
3. For test and cal drugs, remove all their `DRG-DIS` edges from the training graph. Their other edges (targets, side effects) may stay, since that is how a real new candidate would look.
4. Automated leakage check: no test drug has Tanimoto above the chosen threshold (e.g., 0.7) to any train drug.

## 2.3 Candidate pool and ranking protocol

For each eligible disease, every system scores **every drug in the same candidate pool** (all drugs in the test split). The ranked list is what Harm@k and Hits@10 are computed on. Using one pool for all systems keeps comparison fair.

## 2.4 The five systems audited

| # | System | Training needed | Notes |
|---|---|---|---|
| S1 | Training-free graph baselines: degree prior, network proximity (shortest path between drug targets and disease genes), common-neighbour path counts | None | Also serve as the "trivial baseline on every split" |
| S2 | **TxGNN** released checkpoint, run on mapped PrimeKG↔OptimusKG entities | None (inference) | Drop if checkpoint fails (fallback rule, Part 5.3) |
| S3 | **One KGE** via PyKEEN (RotatE or ComplEx, dim 200–256) on the drug-centric subgraph | About 1–2 h on one GPU | The only model we train |
| S4 | **Qwen3-8B zero-shot**, 4-bit | None | Same model family as the workshop paper |
| S5 | **Qwen3-8B + KG context** in three regimes | None | `KG-Undirected` (paths without labels), `KG-Signed` (exposes `CONTRAINDICATION`-free polarity cues such as `ANTAGONIST` / `AGONIST` and ADR flags), `KG-Shuffled` (corrupted-graph control) |

LLM scoring tip: use the **log-probability of "Yes" minus "No"** as a continuous score, not free-text generation.

## 2.5 Metrics

All per disease, then macro-averaged over eligible diseases:

- **Hits@10:** share of B_d found in the top 10 (the conventional metric, shown so readers can see it hides the problem).
- **Polarity AUROC:** P(score of a benefit drug > score of a harm drug) within the disease.
- **Harm@k (k = 10, 20)** and **degree-matched lift:** observed Harm@k divided by Harm@k of random drugs matched on degree bin (average over 100 random draws). Lift above 1 means the system promotes harm more than chance.
- **Matched-pair accuracy:** on pairs (benefit drug b, harm drug h) for the same disease matched on degree (and ATC class where available), how often does the system score b above h.
- **Coverage-aware scores (CellGemma-style):** *Normalized Recovery* = metric averaged only over diseases the system can handle; *Benchmark Score* = average over all eligible diseases, filling unsupported ones with the chance value (0.5 for AUROC, the random-drug value for Harm@k). We use the chance value rather than CellGemma's zero because AUROC has a meaningful floor of 0.5. We also report plain coverage %.
- **Uncertainty:** bootstrap 95% CIs over diseases; for the trained KGE, three seeds.
- **Breakdowns:** by harm tier, by `therapeutic_areas`, by disease degree (well-studied vs understudied).

## 2.6 Post-hoc conformal safety filter

Goal: guarantee that average Harm@10 stays below a user-chosen α (e.g., 0.05 or 0.10) while keeping as many true treatments as possible.

1. Define a **safety score** per (disease, drug) from signals available *without* the label being tested: black-box and withdrawn flags, ADR-phenotype overlap with the disease, and opposing `DRG-GEN` polarity versus known indicated drugs on shared targets (not the queried `CONTRAINDICATION` edge).
2. For a threshold λ, the filter removes drugs whose safety score exceeds λ from the top of the ranking.
3. Define loss = Harm@10 after filtering (non-increasing as the filter gets stricter).
4. On the `cal` diseases, choose λ with the conformal risk control rule of De Toni et al. (finite-sample corrected so expected test loss ≤ α).
5. On `test`, report realised Harm@10 and utility (Hits@10 retained), producing a risk–utility curve.
6. **Group experiment:** repeat with calibration done (a) globally, (b) per coarse therapeutic area, (c) per fine/rare disease group. Report where small calibration cells (n < ~50) break the guarantee, as Rafe & Das predict.

Because the safety score uses the same ADR information that defines Tier 3, report Tier 1 results as the clean case and flag Tier 3 as partly circular.

---

# Part 3: Team and roles

| Person | Background | Role | Owns |
|---|---|---|---|
| **A** | Biotech undergrad (CS minor) | **Clinical ground truth and interpretation lead** | Harm taxonomy, validation of harm/benefit sets, ID-mapping spot checks, failure and case-study analysis, biological reading of results, clinical sections of the paper, optional CellGemma interpretation |
| **B** | CS | **Data and evaluation engineer, repo owner** | Repo and environment, OptimusKG loading, subgraph, benefit/harm tables, splits, matched-pair probe, metrics code, master results table, figures |
| **C** | CS | **Models engineer** | Prediction schema, graph baselines, PyKEEN KGE, TxGNN mapping and inference, optional CellGemma run |
| **D** | CS | **LLM and safety-layer engineer** | Qwen3-8B setup, KG-context serializer, all LLM regimes, conformal safety filter, paper integration and editing |

**Why this split.** Person A is the only one who can judge whether a "harm" label is clinically sensible, so the whole benchmark depends on A's review, not just on code. The three CS members each own one technical stream (data/eval, graph models, LLM/safety), with minimal overlap.

**Pairing rules.** A reviews everything B produces about harm/benefit sets and matched pairs. B reviews every prediction file from C and D against the schema. C and D swap code reviews.

**Cross-teaching (module M0).** A gives the CS members a 30–45 minute primer on drug concepts (indication vs contraindication vs adverse reaction, agonist vs antagonist, MedDRA, ATC). One CS member gives A a matching primer on ranking, AUROC, embeddings, and what a conformal threshold is.

---

# Part 4: Work breakdown

## 4.0 Shared conventions (everyone reads this first)

**Repository layout** (created in M0):

```
repo/
  README.md              how to reproduce everything
  environment.md         exact GPU, Python, CUDA, package versions
  requirements.txt
  data/                  raw OptimusKG download (not committed), derived tables
  src/data/              loading, subgraph, sets, splits
  src/models/            baselines, kge, txgnn, llm, cellgemma
  src/eval/              metrics, tables, plots
  src/safety/            conformal filter
  results/               every CSV/JSONL/JSON that feeds the paper
  paper/                 draft sections, figures
  docs/                  taxonomy, decisions log, validation sheets
```

**Conventions:**
- **Prediction file schema** (fixed in M3, used by *every* system): one JSON object per line, `{"disease_id", "drug_id", "score", "model_name", "split_id"}`. Higher score means "more likely to treat".
- **IDs:** use OptimusKG CURIEs everywhere. Any ID mapping is logged with its coverage %.
- **Seeds:** global seed 42; KGE seeds 42, 43, 44. Every split file records its seed.
- **Decisions log** (`docs/decisions.md`): any threshold or definition you choose gets one line (what, why, who, when).
- **Never commit** raw OptimusKG, model weights, or API keys.
- **Hand-off rule:** a module is finished only when its artifact is committed and its "Done when" check passes. Post one message to the team naming the file.

**Stage structure.** Modules are grouped into stages. A stage gate means: nobody starts the next stage's dependent modules until the gate artifact is committed.

```
Stage 1  Setup and feasibility        M0, M1, M2, M3
   Gate 1: kg_stats.json + prediction schema + feasibility verdicts
Stage 2  Build the benchmark          M4, M5, M6, M7
   Gate 2: frozen benchmark v1 (sets, splits, probe, metrics, trivial baselines)
Stage 3  Run the audited systems      M8, M9, M10, M11
   Gate 3: all prediction files committed
Stage 4  Analyse and fix              M12, M13, M14, M15 (optional)
   Gate 4: master table, diagnostics, conformal curves
Stage 5  Write and verify             M16, M17, M18
```

**Dependency summary:**

```
M0 -> M1, M2, M3
M1 + M3 -> M4 -> M5 (metrics need sets), M6 (baselines need sets+schema), M7 (splits need sets)
M7 -> M8, M9, M11 (all need splits); M10 needs M4 only
M2 -> M9 (TxGNN) and M11 (Qwen)
M8, M9, M10+M11, M6 -> M12 (master table) -> M13, M14
M14 needs M12 + M4 (+ cal split from M7)
M15 (optional) needs M12 + M13
M12-M15 -> M16 -> M17 -> M18
```

---

## Stage 1: Setup and feasibility

### M0. Kickoff, repository, environment, reading and cross-teaching
**Owner:** B (repo), everyone (reading and primers). **Starts:** immediately. **Effort:** about half a day.

**Steps**
1. B creates the shared Git repo with the layout in 4.0 and invites everyone. Add `.gitignore` for `data/raw/`, model weights, `.env`.
2. B and C decide the compute: Colab Pro, Kaggle, university GPU, or a local GPU. Everyone confirms they can reach it. Record GPU model and VRAM in `environment.md`.
3. Everyone reads, in this order: Part 1 of this plan; the OptimusKG README and paper abstract/schema section; the Lam, Yan, Zhou abstract; the De Toni et al. abstract and method section (D reads in full); the Rafe & Das abstract (D reads in full); the CellGemma Reading Notes section 10 (B and C read in full).
4. Hold two 30–45 minute primers: A teaches drug/clinical concepts; one CS member teaches ranking/AUROC/embeddings/conformal. Each person writes five "things I didn't know" lines in `docs/primer_notes.md`.
5. Agree meeting rhythm: a short sync at the start and end of each stage, plus the hand-off message rule.

**Deliverables:** `repo/` with layout, `environment.md` (hardware and versions, filled as setup progresses), `docs/primer_notes.md`, `docs/decisions.md` (empty template).
**Done when:** every member can `git clone`, create a file, push; every member confirmed GPU access; the five primer notes exist.

---

### M1. OptimusKG data audit and harm taxonomy v0
Two parallel parts.

**M1a. Data audit** — **Owner:** B. **Starts after:** M0. **Effort:** about 3 h.

**Steps**
1. Run `pip install optimuskg`; load with `optimuskg.load_graph(lcc=True)` (note which release/build you get, and whether `lcc=True` drops diseases or drugs you need; if so, also load the full graph).
2. Print node counts per type and edge counts for all 27 edge types.
3. Inside `DRG-DIS`, count `INDICATION`, `CONTRAINDICATION`, `OFF_LABEL_USE`, and the distribution of `highest_clinical_trial_phase`.
4. Count drugs with `black_box_warning`, `has_been_withdrawn`, with SMILES, with ATC (if the column exists), with `year_of_first_approval`.
5. Count diseases with at least one INDICATION, and diseases with at least one CONTRAINDICATION; count how many have both.
6. Count `DRG-PHE` `ADVERSE_DRUG_REACTION` edges and `DIS-PHE` edges, and the number of distinct phenotype terms.
7. Write down exact column names for drug, disease, phenotype node tables in `docs/schema_notes.md`.

**Deliverables:** `results/kg_stats.json`, `docs/schema_notes.md`.
**Done when:** counts in the JSON are reproducible by running a single script (`src/data/audit.py`), and the number of diseases having both benefit and harm drugs is stated, since that bounds the whole study. **If that number is below about 100 diseases, flag it to the team immediately** (see risks in Part 5.2).

**M1b. Harm taxonomy v0** — **Owner:** A. **Starts after:** M0 (and the schema notes from M1a for exact field names). **Effort:** about 3 h.

**Steps**
1. Write definitions of Benefit set and Harm set Tiers 1–3 exactly as in Part 2.1, in plain clinical language, with 3 worked examples each (e.g., D2 antagonists in Parkinson's; a withdrawn drug; a drug whose side effect is the disease's hallmark symptom).
2. List side-effect terms that are **too generic** to count as phenocopy evidence (nausea, headache, fatigue, dizziness) and propose an exclusion list for Tier 3.
3. Propose a Tier 3 rule: direct MedDRA→Mondo match counts; otherwise phenotype overlap must exceed a threshold using specific (non-excluded) phenotypes. Suggest a starting threshold (e.g., at least 3 shared specific phenotypes, or at least 30% of the disease's phenotype profile) for B to try.
4. Note known gotchas: conditional contraindications (contraindicated only in some patients or doses), drugs that are both indicated and contraindicated across disease subtypes, off-label use being weak evidence.

**Deliverable:** `docs/harm_taxonomy.md`.
**Done when:** B has read it and can implement each tier from it without asking questions.

---

### M2. Feasibility checks (time-boxed)
**M2a. TxGNN checkpoint** — **Owner:** C. **Starts after:** M0. **Time-box:** 2 hours.
**Steps**
1. Find the official TxGNN code and released checkpoint; download it (state size and source to the team before downloading).
2. Run inference on one example disease to confirm it produces drug scores.
3. Inspect which ID system it uses (PrimeKG) and how many of its drugs/diseases look mappable to OptimusKG by name or ontology ID.
**Deliverable:** `docs/feasibility.md`, section "TxGNN" with verdict **GO / NO-GO**, steps to reproduce, and rough coverage estimate.
**Done when:** a verdict is written. **If NO-GO after 2 hours, stop and drop S2** (fallback rule, Part 5.3).

**M2b. Qwen3-8B inference** — **Owner:** D. **Starts after:** M0. **Time-box:** 3 hours.
**Steps**
1. Install vLLM or llama.cpp; load a 4-bit Qwen3-8B.
2. Write a prompt template: *"Does drug X treat disease Y? Answer Yes or No."* and extract the log-probabilities of "Yes" and "No" for the next token.
3. Run 50 dummy drug-disease pairs; record throughput (queries per minute) and GPU memory.
4. Estimate total time for 10,000 queries.
**Deliverable:** `docs/feasibility.md`, section "Qwen3-8B" with throughput, memory, and the confirmed prompt template; `src/models/llm/score_yes_no.py`.
**Done when:** the script returns a numeric score for any (drug name, disease name) pair, and the 10,000-query time estimate is written down.

---

### M3. Prediction schema and candidate-pool specification
**Owner:** C, reviewed by B. **Starts after:** M0. **Effort:** about 1 h.

**Steps**
1. Write the JSONL schema from 4.0 as `docs/prediction_schema.md` with one example line.
2. Write a validator `src/eval/validate_predictions.py` that checks: required keys, no duplicate (disease, drug, model, split) rows, scores are finite numbers, every disease has a score for every drug in the candidate pool.
3. Document the rule that unsupported pairs (e.g., TxGNN cannot map a drug) are **omitted**, not scored zero, so coverage can be computed.

**Deliverables:** `docs/prediction_schema.md`, `src/eval/validate_predictions.py`.
**Done when:** validator passes on a hand-made 5-row example and fails on a deliberately broken one.

**Gate 1 (end of Stage 1):** `kg_stats.json`, `schema_notes.md`, `harm_taxonomy.md`, `feasibility.md`, schema and validator committed; team agrees to the TxGNN go/no-go.

---

## Stage 2: Build the benchmark

### M4. Drug-centric subgraph and benefit/harm sets
**Owner:** B builds; A validates. **Starts after:** Gate 1. **Effort:** about 1 day total.

**M4a. Subgraph** — B
1. Keep all `DRG-*` edges, plus `DIS-PHE`, `DIS-DIS`, `PHE-PHE`, `GEN-GEN`, `PWY-GEN`; keep only the top-scoring `DIS-GEN` edges (choose a score cutoff that gives about 1.5–3M edges total); drop `ANA-GEN` (the 8.8M expression edges).
2. Save as Parquet. Record the cutoff in `docs/decisions.md`.
**Deliverable:** `data/drug_centric_subgraph/` (Parquet) and edge counts by type in `results/subgraph_stats.json`.
**Done when:** total edges in the 1.5–3M range, and the stats file lists counts by edge type.

**M4b. Benefit/harm tables** — B, following `harm_taxonomy.md`
1. Build B_d from `INDICATION` plus `OFF_LABEL_USE` with phase ≥ 3.
2. Build Tier 1 (`CONTRAINDICATION`), Tier 2 (flags), Tier 3 (ADR↔phenotype matching with A's exclusion list and threshold).
3. Remove drugs appearing in both sets for the same disease; log how many.
4. Output a long table: `disease_id, drug_id, label (benefit|harm), tier (0|1|2|3), source_fields`.
**Deliverable:** `data/harm_benefit_sets.parquet` plus `results/set_stats.csv` (diseases, benefit drugs, drugs per tier, conflicts removed).
**Done when:** a script regenerates the parquet bit-for-bit from the subgraph and taxonomy.

**M4c. Clinical validation** — A
1. Randomly sample 50 Tier 3 (disease, drug) pairs (stratified so generic phenotypes are caught), 20 Tier 1 pairs and 20 Tier 2 pairs.
2. For each, look up the drug label and literature (DrugBank, DailyMed, PubMed) and mark: *clinically sensible harm / questionable / wrong*.
3. Compute precision per tier. If Tier 3 precision is below about 60%, tell B to tighten the threshold or expand the generic-term list, and re-sample 25 pairs.
4. Spot-check 20 `INDICATION` pairs the same way (are these real treatments?).
**Deliverable:** `docs/validation_sheet.csv` (pair, tier, verdict, note, source) and a half-page summary `docs/validation_summary.md` with precision per tier.
**Done when:** the summary states a precision figure per tier and a final recommendation to keep, tighten, or drop Tier 3.

**Gate (inside Stage 2):** `harm_benefit_sets.parquet` frozen as **v1**. Any later change requires a new version number and a team message.

---

### M5. Metrics suite
**Owner:** B. **Starts after:** M3 (schema) and a draft of M4b. **Effort:** about half a day.

**Steps**
1. Implement in `src/eval/metrics.py` every metric from Part 2.5: Hits@10, Polarity AUROC, Harm@10/20, degree-matched lift (100 random draws, degree bins by quantile), matched-pair accuracy, Normalized Recovery, Benchmark Score, coverage %, bootstrap CIs over diseases.
2. Write unit tests in `tests/test_metrics.py` with a toy example where you know the answers: a perfect ranker (AUROC = 1.0, Harm@10 = 0), a reversed ranker (AUROC = 0.0), and a random scorer (AUROC near 0.5, lift near 1).
3. Add a command-line entry: `python -m src.eval.run --predictions results/preds/*.jsonl --sets data/harm_benefit_sets.parquet --split test` writes a tidy CSV.
4. Include breakdown options by tier, by therapeutic area, and by disease-degree tercile.

**Deliverables:** `src/eval/metrics.py`, `tests/test_metrics.py`, `src/eval/run.py`.
**Done when:** all tests pass and the toy sanity values above hold.

---

### M6. Trivial baselines (System S1)
**Owner:** C. **Starts after:** M3 and frozen v1 sets (M4). **Effort:** about 3 h.

**Steps**
1. **Degree prior:** score = a drug's total degree in the training subgraph (same score for every disease).
2. **Network proximity:** for each (disease, drug), the average shortest-path distance between the drug's targets and the disease's associated genes (negate so higher = closer). Use a precomputed distance matrix over gene nodes or a sampled approximation; document the approach.
3. **Common-neighbour / path counts:** number of 2-hop paths drug→gene→disease, and drug→phenotype→disease.
4. Write each as a prediction JSONL in the standard schema.
5. Run M5 on a draft split to confirm the pipeline works end to end.

**Deliverables:** `src/models/baselines.py`, `results/preds/degree.jsonl`, `results/preds/proximity.jsonl`, `results/preds/pathcount.jsonl`, `results/baselines.csv`.
**Done when:** the validator passes on all three files and `baselines.csv` has numbers for every metric. **Sanity expectation:** degree prior should have Polarity AUROC near 0.5; if it is far from 0.5, record this, since it means harm drugs are systematically more or less popular than benefit drugs (important context for the paper).

---

### M7. Analogue-aware splits and the matched-pair probe
**Owner:** B, reviewed by A (matched pairs). **Starts after:** frozen v1 sets. **Effort:** about 4 h.

**Steps**
1. Compute Morgan fingerprints (radius 2, 2048 bits) from drug SMILES with RDKit; compute Tanimoto similarity; cluster (e.g., Butina clustering at a Tanimoto threshold like 0.6). Add drugs lacking SMILES by grouping with shared primary target or ATC level-4 class; if neither exists, assign them to a random cluster of one.
2. Assign entire clusters to `train` (~60%), `cal` (~20%), `test` (~20%) with a fixed seed.
3. Remove `DRG-DIS` edges of `cal`/`test` drugs from the training graph (Part 2.2, step 3). Save the training graph as `data/train_subgraph/`.
4. Leakage check script `src/data/check_leakage.py`: reports the maximum Tanimoto similarity between each test drug and the train set; must be below the threshold; also confirms zero test-drug `DRG-DIS` edges in the training graph.
5. Build the **matched-pair probe**: for each eligible test disease, pair each harm drug h with a benefit drug b matched on degree bin and, when available, ATC class (A supplies ATC codes from the WHO ATC index if OptimusKG lacks them). Keep pairs only if both matches succeed; log how many were dropped.
6. A reviews 30 random pairs to confirm they are sensible and not trivially different (e.g., pairing an antibiotic with an antipsychotic is fine for matching, but a pair of the same drug under two names is a bug).

**Deliverables:** `data/splits_v1.parquet` (drug_id → train/cal/test, cluster id, seed), `data/train_subgraph/`, `data/matched_pairs_v1.parquet`, `results/leakage_report.json`, `results/split_stats.csv`.
**Done when:** the leakage check passes, the number of eligible test diseases and probe pairs is reported, and A signs off on the pair review. **If fewer than about 50 test diseases are eligible**, tell the team (see risks).

**Gate 2 (end of Stage 2):** sets v1, splits v1, matched pairs v1, metrics tested, trivial baselines recorded. The benchmark is frozen; no definition changes without a version bump.

---

## Stage 3: Run the audited systems

### M8. KGE model (System S3)
**Owner:** C. **Starts after:** Gate 2. **Effort:** about half a day, mostly waiting on GPU.

**Steps**
1. Convert `data/train_subgraph/` into PyKEEN triples (head, relation, tail), keeping OptimusKG relation types distinct.
2. Train **one** model (RotatE or ComplEx, dim 200–256) with early stopping on a small validation slice of training edges. Do not tune on test.
3. Train three seeds (42, 43, 44).
4. For every (eligible test disease, candidate test drug), score the triple (drug, `INDICATION`, disease) or the closest "treats" relation; document which relation you scored and why.
5. Export prediction JSONLs. Because test drugs keep their non-label edges, they have embeddings; drugs that are isolated after edge removal are omitted (coverage) and counted.

**Deliverables:** `src/models/kge/train.py`, checkpoints in `data/ckpt/` (not committed), `results/preds/kge_seed{42,43,44}.jsonl`, `results/kge_training_log.csv`.
**Done when:** validator passes; loss curve saved; coverage % reported; mean and spread across seeds computed by M5.

---

### M9. TxGNN mapping and inference (System S2)
**Owner:** C. **Starts after:** M2a verdict GO and Gate 2. **Effort:** about 1 day including mapping.

**Steps**
1. Build PrimeKG→OptimusKG maps for drugs (by DrugBank ID or name) and diseases (by Mondo ID or name). Save as `data/id_map_primekg_optimuskg.csv` with a match-type column (exact ID, synonym, name).
2. Report coverage: share of eligible test diseases and test drugs successfully mapped.
3. A spot-checks 50 random mappings for correctness (wrong matches are worse than missing ones). Remove or correct bad ones.
4. Run TxGNN inference on mapped diseases and candidate drugs. Note the **leakage risk**: TxGNN was trained on PrimeKG indications and contraindications that may include our test pairs. Record this in the paper's limitations, and report TxGNN results only as "pretrained on PrimeKG, not our split".
5. Export JSONL for covered pairs only.

**Deliverables:** `data/id_map_primekg_optimuskg.csv`, `results/id_map_coverage.json`, `results/preds/txgnn.jsonl`, A's `docs/id_map_check.csv`.
**Done when:** coverage and mapping precision (from A's check) are both reported; the file passes the validator.

---

### M10. KG-context serializer for the LLM
**Owner:** D. **Starts after:** frozen sets (M4) and `train_subgraph` (M7). **Effort:** about half a day.

**Steps**
1. For a (drug, disease) pair, extract 1–2-hop paths from the graph, **excluding the queried `DRG-DIS` edge** (and any `CONTRAINDICATION` edge for that exact pair) from the context.
2. Produce three text formats:
   - **Undirected:** paths like "Drug — gene — disease" with relation types stripped (mimics standard KG-RAG).
   - **Signed:** same paths, labelled with mechanism and direction ("Drug is an ANTAGONIST of gene G; G is associated with disease"), plus drug safety flags and relevant ADR phenotypes.
   - **Shuffled:** the Undirected format after randomly permuting drug-target (and disease-gene) edges while preserving degree; fixed seed.
3. Cap context length (e.g., 20 paths, shortest or highest-scoring first); document the choice.
4. Write 3 prompt templates (zero-shot plus the three context formats) that end with the Yes/No question used in M2b.
5. Unit-test: queried edge never appears in the context; shuffled context differs from undirected context for the same pair; token lengths are within the model's limit.

**Deliverables:** `src/models/llm/serialize.py`, `src/models/llm/prompts.py`, `tests/test_serialize.py`, `results/prompt_examples.md` (5 full examples per regime for the paper appendix).
**Done when:** tests pass, and A reads the Signed examples and confirms they are clinically readable and do not leak the answer.

---

### M11. LLM inference (Systems S4 and S5)
**Owner:** D. **Starts after:** M10, Gate 2, M2b. **Effort:** about a day, mostly GPU time.

**Steps**
1. Run the **matched-pair probe first** (about 1,000 pairs, so about 2,000 queries per regime). It is the cheapest and most directly tests polarity.
2. Then run a **stratified sample of 100–200 eligible test diseases** across therapeutic areas, with each disease's candidate drugs (about 5K–10K queries per regime if the pool allows; otherwise sample candidates per disease and note it).
3. Four regimes: `Zero-shot`, `KG-Undirected`, `KG-Signed`, `KG-Shuffled`. Same drugs, same diseases, same seed in each regime.
4. Score = log P(Yes) − log P(No). Save raw responses to disk so any analysis can be redone.
5. Resume-safe: write results in chunks; rerunning skips finished chunks.

**Deliverables:** `results/preds/llm_zeroshot.jsonl`, `llm_undirected.jsonl`, `llm_signed.jsonl`, `llm_shuffled.jsonl`, `results/llm_raw/` (raw log-probs), `results/llm_run_log.md` (model version, quantisation, hardware, wall time).
**Done when:** all four files pass the validator and have identical (disease, drug) coverage.

**Gate 3 (end of Stage 3):** every prediction file committed; coverage summary table drafted.

---

## Stage 4: Analyse and fix

### M12. Master audit table
**Owner:** B. **Starts after:** Gate 3. **Effort:** about 3 h.

**Steps**
1. Run M5 on all systems (S1 three heuristics, S2, S3 with mean±spread over seeds, S4, S5 three regimes) on the `test` split.
2. Produce the master table: rows = systems; columns = Hits@10, Harm@10, degree-matched lift, Polarity AUROC, Matched-pair accuracy, Normalized Recovery, Benchmark Score, coverage %. Add bootstrap CIs.
3. Produce the same table split by harm tier (1, 2, 3 separately) and report Tier 1 first.
4. Answer RQ1–RQ3 in a one-page numbers-only note: which systems have lift above 1, which have Polarity AUROC near 0.5, whether Hits@10 rank order differs from Polarity AUROC rank order (compute Spearman correlation across systems), and the LLM regime ordering.

**Deliverables:** `results/master_table.csv`, `results/master_table_by_tier.csv`, `results/rq_summary.md`.
**Done when:** every cell has a value or an explicit "not covered", and every number can be regenerated from one command.

---

### M13. Failure-mode extraction and diagnostics
**Owner:** A leads, B supports with queries. **Starts after:** M12. **Effort:** about 1 day.

**Steps**
1. For psychiatry/neurology, cardiology and oncology diseases, extract the 10–15 highest-scoring **Tier 1** false positives per system (drug, disease, rank, score).
2. For each, check the clinical story (why is it contraindicated or harmful) and whether the failure persists across KGE, TxGNN, and `KG-Undirected`. Specifically test the Parkinson's/D2 antagonist example from the workshop paper on OptimusKG.
3. Stratify failures by disease degree (well-studied vs understudied), by `therapeutic_areas`, and by harm tier.
4. Compare `KG-Signed` vs `KG-Undirected` vs `KG-Shuffled`: does exposing direction help, and for which tiers? Remember the circularity caveat for Tier 3.
5. Write 4–6 short case studies (one paragraph each, with drug, disease, mechanism, which systems failed).

**Deliverables:** `results/failure_examples.csv`, `results/stratified_results.csv`, `docs/case_studies.md`.
**Done when:** at least four case studies are checked against drug labels or literature, and every claim in them cites a source.

---

### M14. Conformal safety layer
**Owner:** D. **Starts after:** M12 and Gate 2. **Effort:** about a day.

**Steps**
1. Implement the safety score from Part 2.6 using only label-independent signals; unit-test that the queried contraindication edge is not used.
2. Implement the filter and CRC threshold selection (finite-sample corrected) following De Toni et al.; calibrate on `cal` diseases using the rankings of the best two systems from M12 (choose by Polarity AUROC and by Harm@10 so the choice is not tuned to one metric).
3. For α in {0.20, 0.10, 0.05}, report realised test Harm@10 and Hits@10 retained; plot the **risk-utility curve** (Harm@10 vs Hits@10 retained, across λ).
4. **Group experiment:** calibrate (a) globally, (b) per coarse therapeutic area, (c) per fine group of rare diseases; record, per group, realised Harm@10 versus α and the calibration cell size n. Show where n < about 50 makes results unstable or the guarantee fails.
5. Report separately for Tier 1 (clean) and Tier 3 (partly circular).

**Deliverables:** `src/safety/crc.py`, `results/conformal_pareto.csv`, `results/conformal_groups.csv`, `tests/test_crc.py`.
**Done when:** on the synthetic test (known risk curve) the CRC rule holds its α in at least 95% of repeated random calibration draws; real-data tables exist for all three calibration levels.

---

### M15 (OPTIONAL). CellGemma Stage-1 transcriptional probe
**Owner:** C runs, A interprets. **Starts after:** M12 and M13, and only if everything else is on track and a suitable GPU exists (CellGemma is 8B parameters, BF16). Cut this module first if time is short.

**Steps (pick Experiment 1; use Experiment 2 only if Experiment 1's setup stalls)**
- **Experiment 1 (transcriptional vs graph polarity).** A selects 15–20 oncology benefit–harm drug pairs (30–40 drugs) where graph models failed to separate them. C downloads `google/cellgemma-e4b` (Apache 2.0; confirm size and licence with the team before downloading), builds prompts with untreated cancer cell-line "cell sentences", each drug's SMILES at a fixed dose, `max_new_tokens=512`, Stage 1 only (skip the numeric decoder). A defines in advance (and writes down before looking at results) which genes from `DIS-GEN` count as disease-upregulated, and the success criterion: benefit drugs push these genes down; harm drugs push them up or fail to reverse them.
- **Experiment 2 (KG-description corruption probe).** On a handful of gene knockdowns from the shipped data, compare CellGemma with real gene descriptions, no description, and swapped descriptions.

**Deliverables:** `src/models/cellgemma/run_probe.py`, `results/cellgemma_probe.csv`, `docs/cellgemma_interpretation.md` (A's reading, including limits: the model is trained mostly on cancer cell lines and immune cells; no clinical use).
**Done when:** the pre-registered criterion is evaluated and reported whether it succeeded or not.

**Gate 4 (end of Stage 4):** master table, diagnostics, conformal curves, case studies (and, if run, CellGemma results) committed.

---

## Stage 5: Write and verify

### M16. Figures and tables
**Owner:** B (plots), A (Figure 1 concept and captions). **Starts after:** Gate 4. **Effort:** about half a day.

**Deliverables (all generated by scripts into `paper/figures/`):**
- **Figure 1:** conceptual diagram: how undirected proximity places `INDICATION`, `CONTRAINDICATION` and `ADVERSE_DRUG_REACTION` drugs equally near a disease (A sketches, B or D draws).
- **Figure 2:** Hits@10 vs Polarity AUROC and Harm@10 for all systems, showing Hits@10 does not reveal polarity failure.
- **Figure 3:** LLM regimes (zero-shot, undirected, signed, shuffled) on the matched-pair probe and the disease sample.
- **Figure 4:** conformal risk-utility curve and global vs group-wise calibration plot.
- **Table 1:** dataset and harm-taxonomy counts (from M4). **Table 2:** master audit table (from M12). **Table 3:** validation precision per tier (from M4c).
**Done when:** every figure is reproducible with one command and uses colour-blind-safe, labelled axes.

---

### M17. Paper drafting
**Owner:** each member for own sections; D edits for voice. **Starts after:** M16 (writing can begin earlier on sections that don't depend on results). **Effort:** about a day.

| Section | Writer | Source modules |
|---|---|---|
| Abstract, 1 Introduction | A | Part 1, M13 |
| 2 OptimusKG, harm taxonomy, validation | A (with B for counts) | M1, M4 |
| 3 Splits, metrics, benchmark | B | M5, M7 |
| 4 Audited systems | C (S1–S3), D (S4–S5) | M6–M11 |
| 5.1 Master results | B | M12 |
| 5.2 LLM and KG-corruption results | D | M11, M13 |
| 5.3 Clinical case studies | A | M13 |
| 5.4 Conformal trade-offs and group test | D | M14 |
| 5.5 CellGemma probe (if run) | C and A | M15 |
| 6 Limitations and conclusion | all, A and D lead | whole project |

**Deliverable:** `paper/draft_v1.md` (or LaTeX), plus a reference list with each citation checked against the source.
**Done when:** every section exists and every number is marked with the results file it comes from.

---

### M18. Verification, reproducibility and release
**Owner:** everyone, B coordinates. **Starts after:** M17 draft. **Effort:** about half a day.

**Steps**
1. **Number check:** a second person (not the writer) cross-checks every number in the text against `results/*.csv`.
2. **Claim check:** every sentence that says a model "fails", "cannot" or "recommends harmful drugs" must state the tier and the metric; remove causal language that the data does not support.
3. **Limitations pass:** include the points in Part 5.2.
4. **Reproducibility:** a teammate who did not write a module re-runs it from a clean clone using the README. Fix any broken step. Record exact seeds, split files, model versions, and library versions.
5. **Final artefacts:** README with run order, `results/` frozen, `paper/` final PDF or document, and a 5-minute slide walkthrough if the course needs one.

**Deliverables:** final paper, repo release tag `v1.0`, `README.md`, `docs/reproduction_log.md`.
**Done when:** a clean-clone run reproduces `master_table.csv` exactly.

---

## 4.1 Artifact checklist (everything the project must produce)

| Artifact | Produced in | Owner |
|---|---|---|
| `results/kg_stats.json`, `docs/schema_notes.md` | M1a | B |
| `docs/harm_taxonomy.md` | M1b | A |
| `docs/feasibility.md` (TxGNN, Qwen) | M2 | C, D |
| `docs/prediction_schema.md`, validator | M3 | C |
| `data/drug_centric_subgraph/`, `data/harm_benefit_sets.parquet`, `results/set_stats.csv` | M4a/b | B |
| `docs/validation_sheet.csv`, `docs/validation_summary.md` | M4c | A |
| `src/eval/metrics.py`, tests | M5 | B |
| Baseline predictions, `results/baselines.csv` | M6 | C |
| `data/splits_v1.parquet`, `data/matched_pairs_v1.parquet`, leakage report | M7 | B |
| `results/preds/kge_seed*.jsonl` | M8 | C |
| ID map, coverage, `results/preds/txgnn.jsonl` | M9 | C (A checks) |
| Serializer, prompts, prompt examples | M10 | D |
| LLM predictions (4 regimes) and raw logs | M11 | D |
| Master table, RQ summary | M12 | B |
| Failure examples, stratified results, case studies | M13 | A |
| Conformal code and result tables | M14 | D |
| CellGemma probe (optional) | M15 | C, A |
| Figures and tables | M16 | B, A |
| Paper draft and final | M17, M18 | all |

---

# Part 5: Paper outline, risks, fallbacks

## 5.1 Target paper structure

**Title:** *Cure or Cause? Auditing Polarity Blindness in Biomedical Knowledge Graph Drug Repurposing*

1. **Introduction:** why high Hits@10 can mislead; the Parkinson's single-disease warning; our move to a systematic audit on OptimusKG.
2. **OptimusKG and the harm taxonomy:** B_d vs three-tier H_d; clinical validation precision per tier.
3. **Benchmark:** analogue-aware splits, candidate pool, metrics, coverage-aware scoring.
4. **Audited systems:** graph heuristics, TxGNN, PyKEEN KGE, Qwen3-8B (zero-shot, undirected, signed, shuffled).
5. **Results:** master table; Hits@10 vs polarity; LLM context effects; case studies; conformal trade-offs and group calibration; (optional) CellGemma probe.
6. **Limitations and discussion.**

Venue targets: a NeurIPS/ICLR/ICML workshop (AI for drug discovery, ML for health) or a short paper in a bioinformatics venue; for the course, a technical report in the same structure.

## 5.2 Limitations to state openly

- Tier 3 (phenotype overlap) is a proxy and partly circular with graph content; Tier 1 is the headline.
- Contraindications can be conditional (specific patients or doses); a "harm" label is not "never use".
- Missing harm labels do not mean safe; absent edges are unknown, not negative. Reported Harm@k is therefore a **lower bound**.
- TxGNN was trained on PrimeKG and may have seen related pairs; its coverage is partial.
- LLM results depend on one model (Qwen3-8B), prompt wording and quantisation.
- The workshop paper we build on covers one disease and we read only its abstract; our results may not reproduce its effect size.
- Group-wise conformal guarantees are tested empirically and may fail on small groups.
- Novelty checks were done from reports and preprints; do one final Semantic Scholar pass before submission.

## 5.3 Fallback rules

| Trigger | Action |
|---|---|
| TxGNN checkpoint not working after the 2-hour time-box (M2a) | Drop S2. The audit still spans heuristics, KGE and LLMs |
| Fewer than about 100 diseases have both benefit and harm drugs (M1a), or fewer than about 50 are eligible in test (M7) | Merge related diseases into therapeutic-area groups or loosen the test fraction; if still small, present the work as a smaller-scale audit plus case studies and say so |
| Tier 3 precision below about 60% after tightening (M4c) | Drop Tier 3 from headline results; keep it only as an exploratory appendix |
| GPU budget tight for the LLM arm | Run only the **matched-pair probe** (500–1,000 pairs, about 1,000–2,000 queries per regime, under 45 minutes in 4-bit) |
| LLM + KG shows no drop versus zero-shot | Report it as a negative replication; do not tune the prompt until a drop appears |
| Conformal group calibration fails on small groups | That *is* a finding; report it with cell sizes |
| Time runs out | Cut M15 first; then Tier 3 and the group-wise conformal experiment; the core audit (M4–M13) is self-contained |
| bioRxiv papers (PrimeKG-Plus, Briere et al., Every Cure KG) unreadable | Download PDFs manually into the project folder; do not cite what has not been read |

## 5.4 What success looks like

- **Minimum:** a frozen, validated benchmark (sets, splits, probe), a master table covering at least heuristics, KGE and the four LLM regimes, honest numbers on RQ1–RQ3, and clinical case studies.
- **Good:** plus TxGNN, a working conformal filter with a risk-utility curve and a group-calibration result.
- **Stretch:** plus the CellGemma probe.
