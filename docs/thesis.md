# Therapeutic polarity blindness: thesis, evidence, and implementation

This document explains what the project claims, why the claim is believable (and where it is not yet), and exactly how
each part is implemented. It is written so that a reader who has not seen the code can reproduce the reasoning, and so
that a reviewer can find the weakest point quickly. Numbers quoted here come from files in `results/`; anything that
needs a GPU run is marked **[pending GPU]** and is not claimed.

---

## 1. The thesis in one paragraph

Drug-repurposing link predictors are trained to recover _indications_ and judged by whether known indications rank high
(Hits@k) or by AUROC against unlabeled pairs. Under that objective a drug that _harms_ a disease (a contraindication, a
withdrawal, a boxed warning) is, to the model, just another _plausible_ drug–disease pair, because the same properties
that make a drug plausible (many targets, heavy study, high connectivity) also make it likely to have a harmful
interaction. We call the resulting failure **therapeutic polarity blindness**: the model scores harmful drugs next to
beneficial ones. The obvious fix, adding known contraindications as negatives, appears to work, but our controlled
experiments show that much of the apparent gain can be a **drug-level shortcut** ("this drug tends to be harmful")
rather than learning the drug–disease interaction, and that the shortcut survives matching on an observable proxy such as
node degree. The contribution is therefore (i) the mechanism, (ii) a benchmark and metric suite that can tell shortcut
from interaction, (iii) an honest test of whether a decoupled curriculum loss does better than plain contraindication
negatives, and (iv) a temporal test on labels that appeared after training.

What we do **not** claim: that the synthetic mechanism is what happens in OptimusKG (it is shown to be _sufficient_, not
shown to _occur_), that the labels are clinically validated (they are not), or any deep-model result before the GPU runs.

---

## 2. Background and the precise failure

**Setting.** Entities are drugs and diseases in a biomedical knowledge graph (OptimusKG v3.2). A pair `(drug, disease)`
carries a _tier_: `indication`, one of four headline harm tiers (`contraindication_abs`, `contraindication_rel`,
`warning_boxed`, `withdrawn`), the weaker `adr_signal`, `dual_polarity_overlap` (both benefit and harm labels, excluded
from training signal and from evaluation denominators), or `unknown`.

**Why blindness arises.** A model trained with indications as positives and uniformly sampled _unknown_ pairs as negatives
learns `P(related | drug, disease)`. A contraindicated pair is _related_ (the drug acts on the disease's biology, in the
wrong direction), so it scores high. Nothing in the objective distinguishes the sign. This is a positive–unlabeled
problem where the unlabeled set contains a hidden, structured subpopulation (harmful pairs) that is _more_ plausible than
average.

**Why degree makes it look worse than chance.** On the real benchmark a disease-blind score equal to a drug's degree
separates harm from benefit with AUROC **0.34** on the warm split (harmful drugs are better connected, so a degree score
ranks them _above_ beneficial ones). A model that absorbs connectivity therefore lands below 0.5 on polarity, which is
the Phase 1 observation (degree prior AUROC 0.37 unmatched, +2.6 log2 degree inversion).

---

## 3. Metrics and why each exists

| Metric | Definition | What it guards against |
|---|---|---|
| Hits@10 (filtered) | other known benefit drugs removed from the rank before testing each | rewarding a model for ranking _other_ true indications first |
| Harm@10, ordinal Harm@10 | fraction (weighted 3/2/1 by tier) of the top 10 that are labeled harmful | the safety-relevant failure itself |
| Polarity AUROC | per disease, benefit drugs vs harm drugs, macro over diseases | plain separation of the two classes |
| Matched polarity (degree / #train contraindications / #train indications) | same AUROC inside quantile bins (8) of a drug covariate, pooled by pair count | a score that only encodes that covariate |
| **Within-drug polarity** | for a drug indicated for disease A and harmful for disease B: is its within-disease percentile higher at A? | **any** drug-level shortcut: a score constant per drug scores exactly 0.5 |
| Prior baselines | degree, low-degree, contraindication-count, indication-count scores that never look at the disease | defines the floor a model must beat |

Implemented in `polarity/eval/harness.py` and `polarity/eval/shortcut.py`. The matched metric returns `None` (never 0.5) when a
covariate is constant, which is the case for label-count covariates on cold-drug splits (held-out drugs have no train
labels).

**Sanity checks the code enforces.** The degree prior's degree-matched score must be ≈0.5; on the real benchmark it is 0.499
on the warm split. The indication-count prior's indication-matched score must be ≈0.5; it is 0.513. If either failed, the
matching would be wrong.

---

## 4. Mechanism: the synthetic world (`polarity/experiments/mechanism.py`)

**Construction.** Each drug has a latent activity `a_d`; a pair is related with probability `σ(z_d·w_j/√k + γ a_d − offset)`;
a related pair is harmful with probability `σ(ρ a_d + β u_d·v_j/√k)`. `ρ` is the connectivity–harm confound and `β` is a
learnable interaction signal. Because the world is built from known latent factors, we can compute an **oracle-matched**
polarity AUROC (matching on the true `a_d`) that the real data cannot offer.

**Arms.** Same embedding scorer, three objectives: indications vs unlabeled; contraindications also as negatives;
decoupled IND and CONTRA heads (score = IND − CONTRA); plus the degree prior. 8 seeds × 5 values of ρ.

**Result** (`results/pilot/mechanism/sweep.md`), polarity AUROC at ρ = 2:

| arm | overall | degree-matched | oracle-matched |
|---|---|---|---|
| indications only | 0.571 | 0.595 | 0.500 |
| joint contraindication negatives | 0.710 | 0.600 | 0.507 |
| decoupled heads | 0.711 | 0.586 | 0.500 |
| degree prior | 0.262 | 0.490 | 0.496 |

**What it shows.**
1. Indication-only training is at or below chance (0.45 at ρ = 0.5–1).
2. Contraindication-aware arms raise overall polarity with ρ, **but under oracle matching every arm is at 0.50**: the gain is
   a drug-level propensity, not an interaction.
3. Degree matching leaves 0.53–0.60, so an observable proxy **under-corrects**; degree-matched metrics alone can reward a
   shortcut learner.
4. At ρ = 0, with more capacity (dim 16, weaker weight decay), joint negatives reach 0.534: a small real interaction effect
   exists; an MLP scorer does not help and the decoupled head stays ≈0.51.
5. Decoupled ≈ joint everywhere: the world gives no support for the curriculum loss beating plain negatives.

**Limits.** The world is designed to have the property it exhibits. It proves sufficiency, not occurrence, and its numbers
depend on tuned regularisation (the first settings left even the baseline near chance). Treat the exact values as
illustrative; the _ordering_ (overall > degree-matched > oracle-matched) is the finding.

---

## 5. Benchmark v2 (`polarity/data/`)

A frozen seven-file contract (`polarity/core/schemas.py`): `nodes`, `triples`, `labels_safety`, `matched_pairs`, `drug_features`,
`disease_features`, `manifest.json` (sha256 of every file, leakage report), plus `target_vocab.json`.

**Labels** (`inputs.py`). OptimusKG indications and contraindications; the two drug-level flags (`has_been_withdrawn`,
`black_box_warning`) become pair labels only for diseases whose benefit drugs share a _pharmacological_ target with the
flagged drug (DEC-017; propagating to every disease gave ~2.5 M mostly non-specific rows). External tables (DrugCentral
contraindications, SIDER side effects) are mapped by id / ChEMBL / InChIKey / name and UMLS CUI / xref / name, unmapped
rows counted not guessed. Precedence rule `resolve_tier`: an `indication` that also carries any headline harm tier becomes
`dual_polarity_overlap`; `indication` + `adr_signal` stays `indication`.

**Splits** (`splits.py`). `warm`; three cold-drug splits grouping drugs by connected components of Morgan-fingerprint
Tanimoto similarity (threshold raised until no component exceeds 25% of drugs), a UMAP embedding partition, and
target/ATC groups; and `double_cold` (both drug and disease unseen; pairs whose partitions disagree are `excluded`).
Structure-less drugs are forced to train in structure-based splits.

**Matched pairs** (`matching.py`). For each disease, harm drugs are 1:1 matched to benefit drugs under a degree caliper
(log2 degree within 0.5; fallback ladder relaxes target count, then degree to 1.0) so evaluation compares drugs of similar
connectivity. Flags: degree bin, reachable-but-invalid, rare disease (≤5 indications).

**Leakage suite** (`leakage.py`, enforced by `build`): triples contain no drug–disease label relation (the
`DRG-PHE:CONTRAINDICATION` edge is namespaced); no inverse-edge leak; cold drugs disjoint across partitions; maximum
component fraction bounded; Tanimoto cross-partition similarity below threshold; double-cold entities unseen; matched pairs
consistent with labels.

**Real build** (datasheet: `docs/benchmark_v2_datasheet.md`): 45,338 indication, 11,379 `contraindication_abs`, 13,896
`contraindication_rel` (DrugCentral rows OptimusKG's mapping missed), 173,250 `warning_boxed`, 50,860 `withdrawn`, 35,419
`adr_signal` (SIDER) and 12,497 `dual_polarity_overlap` pairs; all leakage checks pass. Splits use real UMAP (40 clusters) and
DrugCentral ATC groups. Matched test pairs per split: 5,567 (Tanimoto), 5,509 (ATC), 5,540 (UMAP), 1,142 (double-cold), 2,437 (warm).

**Known gaps (disclosed, see §11).** Label quality is not clinically adjudicated; the label audit
(`label_audit.py`) reports cross-source agreement and writes an expert-review sample for a clinician.

---

## 6. Models under test

### 6.1 Knowledge-graph embeddings (`polarity/models/kge/`) — **[pending GPU]**
Pure-PyTorch RotatE (γ − L1 of the modulus) and ComplEx (N2 regulariser); self-adversarial negative-sampling loss
(`losses.py`). The trainer builds the training graph from background triples plus **train-partition** labels only; held-out
drugs keep background edges (drug–gene, drug–phenotype) so they can be embedded but have no label edges. Drug–drug edges
are excluded everywhere except an explicit warm-split ablation.

**Two ways to combine the three streams** (`TrainConfig.stream_mode`):
* `joint`: one mixed batch of background (BG), indication (IND) and contraindication (CONTRA) triples, loss averaged over
  all triples.
* `decoupled`: `L = L_BG + λ_IND · L_IND + λ_CONTRA · L_CONTRA`, each stream averaged separately, so the (very large) BG stream
  cannot drown the label streams, and per-stream losses and gradient norms are logged for diagnosis.

**Negative sampling** (`sampling.py`), applied to the IND stream: `uniform`; `contra` (a fraction α of negatives are known
train contraindications relabeled as IND negatives); `degree` (Comic-style degree^0.75); `pu` (PU-style: drop the candidates
the current model finds most plausible). α is constant or follows a **curriculum** `α(e) = α_max·min(1, e/ramp)`; `static`
fixes each positive's hard negatives once, `dynamic` redraws every step. All randomness flows from one seeded generator whose
state is checkpointed, so resumed runs are bit-identical (tested).

**Grid** (`grid.py`): stage 1 ≈ 30 cells (uniform / anchor / contra × α × static / dynamic × joint / decoupled, degree, PU),
stage 2 re-runs promoted cells with 3 seeds, plus the proposed decoupled-curriculum cells. Cell selection uses the **cal**
partition, never test. Checkpoints are atomic per epoch (`last.pt`), so Colab disconnects only cost the current epoch.

### 6.2 Inductive two-tower (`twotower.py`) — **[pending GPU]**
A drug tower reads a 1024-bit Morgan fingerprint plus a signed target-action bag; a disease tower reads a gene bag. No
per-entity embedding, so unseen drugs and diseases still get a representation. Two heads (IND, CONTRA); variants
`ind_only`, `joint_contra`, `decoupled` (score = IND − CONTRA).

### 6.3 Tabular check (`twotower.fit_gbdt`, CPU)
Gradient-boosted trees on pair-structure features (#targets, #disease genes, #shared genes, #shared inhibited / activated).
**Clean by default.** An earlier version included the drug's training contraindication count as a feature; with
contraindication negatives every explicit negative has count ≥ 1 by construction, which hands the model the drug-level
shortcut. That feature is now opt-in and reported as a separate, explicitly leaky row.

### 6.4 Symbolic baseline (`symbolic.py`, CPU)
Signed-path composition over KEGG pathways: `effect(u,d) = Σ_g a(u,g) Σ_h w(d,h) Σ_paths ∏signs · decay^len`; score = −effect.
Pairs with no path are omitted (coverage), never scored 0.

### 6.5 LLM probe (`llm/`) — **[script built; waiting for its GPU run, tasks L1 and L2]**
Six context regimes (zero-shot, undirected, signed, shuffled, random text, name-masked) × three templates; yes/no logit
score; a masked prompt that still leaks the drug name aborts the run. One script runs on any single GPU (`transformers`, or `vllm` if installed).

---

## 7. Evaluation, statistics and the pre-registered gate

`eval/stats.py`: bootstrap CI over diseases, paired bootstrap differences, exact paired permutation test (n ≤ 14),
Benjamini–Hochberg. `eval/cli.py` scores any prediction JSONL (TxGNN export, Drive files, LLM output) on the benchmark.

**Decision gate** (`decision_gate.py`, fixed before results; DEC-022). Representative cell per family chosen on **cal** by
`cal[within-drug] + cal[hits@10]`. On **test**, paired by seed, the proposed loss "wins" only if _all_ hold:
within-drug polarity gain ≥ 0.01 with degree-matched gain ≥ 0 (or Harm@10 falls ≥ 0.01); Hits@10 falls by ≤ 0.02; the gain
is positive in ≥ 2/3 of seeds; and ≥ 3 paired seeds exist. Otherwise the loss is reported as a negative or partial result and
the paper leads with the mechanism and the audit. The rule is code, not prose, so it cannot be tuned after the fact.

---

## 8. Prospective (temporal) validation (`prospective.py`, `external_fetch.py`)

**Question.** For (drug, disease) pairs that _became_ harmful after the training snapshot, did a model trained earlier
already rank them below comparable unlabeled pairs?

**Data.** Open Targets `drug_warning` (withdrawn, boxed warning) releases 25.03 and 26.06. Drugs flagged in the new release
but not the old one **and not already flagged in the benchmark** form the delta (excluding benchmark-known drugs is what
makes it prospective for a model trained on the benchmark). Drug-level flags become pairs by the same pharmacological
target-overlap rule (DEC-017); any pair carrying a benchmark label is removed. Controls: same disease, drug with log2 degree
within 1, no label of any tier. Metrics: harm AUROC (P(control > future)), the same inside degree bins, paired accuracy, and
within-disease percentile of the future-harm drug, always next to the disease-blind priors. Limitation: the two releases
are ~15 months apart and drug-level flags, not pair-level adjudications, define "harm".

---

## 9. Evidence so far

### 9.1 Real benchmark, CPU baselines (`results/pilot/cpu_baselines/table.md`, `results/pilot/symbolic_cpu/`)
Test partition, macro over diseases; GBDT rows are mean±sd over 3 seeds on a 150-disease / 1,500-drug subsample.

| split | model | polarity | matched: degree | matched: #indic. | within-drug | Harm@10 |
|---|---|---|---|---|---|---|
| warm | degree prior | 0.333 | 0.475 | 0.169 | 0.500 | 0.030 |
| warm | indication-count prior | **0.944** | 0.967 | **0.522** | 0.500 | 0.001 |
| warm | GBDT, indications only | 0.556±0.014 | 0.595±0.017 | 0.532±0.024 | 0.677±0.015 | 0.052±0.007 |
| warm | GBDT, + contraindication negatives | 0.625±0.011 | 0.650±0.009 | 0.630±0.023 | 0.649±0.030 | 0.042±0.005 |
| cold (Tanimoto) | degree prior | 0.434 | 0.567 | n/a | 0.500 | 0.100 |
| cold (Tanimoto) | GBDT, indications only | **0.445±0.012** | 0.464±0.003 | n/a | 0.603±0.057 | 0.099±0.004 |
| cold (Tanimoto) | GBDT, + contraindication negatives | **0.548±0.006** | 0.546±0.032 | n/a | 0.629±0.011 | 0.075±0.005 |
| cold (Tanimoto) | KEGG signed paths (no labels) | 0.570 | 0.573 | n/a | 0.542* | 0.112 |

\* support-limited (covers 82% of diseases, 33% of drugs): within-drug is only comparable between scorers with identical support;
the degree prior on the same support reaches 0.601.

What this supports, in order of strength:
1. **Warm polarity is a drug-level shortcut.** A disease-blind indication count scores 0.944 and falls to 0.522 when matched on that
   count. Sanity check passes (a matching that failed would not return ≈0.5).
2. **On cold drugs, where no label-count shortcut exists, indications-only training is below chance (0.445)** and contraindication
   negatives lift it to 0.548, also under degree matching (0.464 → 0.546), with Harm@10 0.099 → 0.075 at a Hits@10 cost
   (0.127 → 0.110, about one SD).
3. **The lift is not proof of interaction.** On the warm split contraindication negatives raise every drug-covariate-matched metric
   (indication-matched 0.532 → 0.630) but not within-drug polarity (0.677 → 0.649, within one SD).
4. The leaky variant (training contraindication count as a feature) is reported but not interpreted: it contains the label by construction.
5. The label-free KEGG baseline reaches 0.570 on cold drugs and 0.494 warm: explicit sign composition helps only where embeddings have
   nothing to memorise.

Earlier single-seed numbers (blind GBDT at 0.44 indication-matched on warm) came from a benchmark build without DrugCentral/ATC/UMAP and a
GBDT that included the leaky count feature in the contraindication-negative arm; they are superseded and should not be quoted.

### 9.2 Phase 1 findings that carry over
Degree inversion (+2.6 log2); paired probe differences over 164 diseases (signed − shuffled +0.097 [0.036, 0.162],
p_BH 0.006; signed − random-text +0.127; signed − zero-shot +0.053 [−0.001, 0.111]; signed − undirected +0.039): the _sign_
carries information beyond the presence of graph text but not beyond a model's own prior knowledge (DEC-020).

### 9.3 External data ingested and the label audit (CPU)
| source | rows used | role |
|---|---|---|
| DrugCentral (2026-09 dump, 1.4 GB) | 48,883 contraindication rows (24,543 mapped), 4,963 ATC codes, 20,496 indication rows | `contraindication_rel`, ATC split, audit |
| SIDER 4.1 | 141,100 (drug, preferred-term) rows (43,153 mapped) | `adr_signal` |
| KEGG human pathways | 373 pathways, 35,751 signed edges, 4,005 genes | symbolic baseline |
| Open Targets `drug_warning` 25.03 and 26.06 | 1,676 → 2,304 warnings | drug-flag audit and temporal delta |

`results/pilot/label_audit/label_audit.json`: all 19,657 OptimusKG `CONTRAINDICATION` edges are sourced from DrugCentral and 55,378 of 61,399
`INDICATION` edges from Open Targets, so agreement with DrugCentral (98.6% on covered drugs) is mapping consistency, not validation
(DEC-024). OptimusKG drug flags vs Open Targets: withdrawn precision 0.995 / recall 0.692, boxed warning 0.978 / 0.929 (both trace to
ChEMBL). No clinician or annotator is available (DEC-036), so the labels are database assertions and are **not** clinically validated. Release 1.0 is checked against SIDEKICK instead, by a rule fixed beforehand in [label_validity.md](label_validity.md) (`results/1.0/label_audit/label_audit.json`; numbers in the paper come from that file).

### 9.3b Prospective test on the CPU models (`results/pilot/prospective_cpu/summary.json`)
92 newly withdrawn + 59 newly boxed-warning drugs (not flagged in the benchmark) → 6,908 future-harm pairs, 40,938 queries including
plausibility-matched controls (DEC-026). Harm AUROC (95% CI, resampling the 151 drugs): GBDT indications-only 0.502 (0.487–0.522),
GBDT + contraindication negatives 0.501 (0.486–0.520), degree prior 0.477 (0.449–0.492), contraindication-count prior 0.490
(0.385–0.623). No CPU model flags future harm. With random (non-plausibility-matched) controls the same GBDT scores 0.399, which is why the
controls matter.

### 9.4 Pending GPU
Everything in §6.1, §6.2 and §6.5, the decision-gate verdict, the TxGNN reference row, and the deep-model rows of the prospective
test (`prospective_models.py` is written and tested on CPU; it needs the checkpoints). The paper marks each as a `#todo`.

---

## 10. Why a reviewer might still reject this, and what the design does about it

| Objection | Response in the design |
|---|---|
| "Synthetic evidence proves nothing." | Stated as sufficiency only; real-data priors and the clean GBDT check test the same prediction. |
| "Degree-matching is standard." | We show (oracle-matched simulation) it under-corrects, and add within-drug polarity, which cannot be passed by a drug-level score. |
| "Labels are noisy." | ~30% of OptimusKG edges lack literature support; label-audit agreement with DrugCentral is reported; expert sample prepared; clinical validation is **not** done and is said so. |
| "The curriculum loss is just tuning." | The win condition is fixed in code before results; failure is reported as a negative result. |
| "Prior work already uses contraindication negatives." | Cited (PrimeKG R-GCN thesis, ChEMBL clinical-failure negatives, ARNS curriculum); our grid isolates _where_ negatives enter the loss and judges them by shortcut-controlled polarity. |
| "TxGNN is the right baseline." | Included as a reference row only; its PrimeKG training graph already holds most benchmark indications, so it is not leakage-free. |

---

## 11. Limitations

* Synthetic world: sufficiency, not occurrence; numbers sensitive to regularisation.
* Labels: database-derived, not clinician-adjudicated; harm tiers are heterogeneous (drug-level flags propagated by target
  overlap vs disease-specific contraindications), so per-tier results are required.
* `contraindication_rel` is filled only from DrugCentral; the SIDEKICK and WITHDRAWN tables the plan named were not obtained.
* UMAP split uses an SVD+KMeans stand-in unless `umap-learn` is installed; target/ATC split uses DrugCentral ATC where mapped,
  primary target otherwise.
* Prospective window is short (two releases) and defined at drug level.
* The tabular checks are CPU subsamples, not headline results.

---

## 12. Reproduction map

CPU, in order (all verified):
```
python -m polarity.data.sources all        # SIDER, KEGG, DrugCentral, Open Targets  (data/external, gitignored)
python -m polarity.data.build --data-dir data --out-dir data/releases/pilot
python -m polarity.data.label_audit
python -m polarity.experiments.mechanism --seeds 8
python -m polarity.experiments.baselines_cpu
python -m polarity.experiments.prospective_cpu                      # prospective test with priors and the tabular models
python -m polarity.experiments.symbolic_cpu                         # KEGG signed-path baseline on the real benchmark
python -m pytest tests                                # full suite
```
GPU machines: [runbook.md](runbook.md).

| Module | Role |
|---|---|
| `schemas.py` | frozen contract, tiers, validators |
| `benchmark/` | `inputs`, `features`, `splits`, `matching`, `leakage`, `build`, `external_fetch`, `external_check`, `label_audit`, `datasheet` |
| `mechanism.py` | synthetic world and sweep |
| `eval/` | `harness`, `shortcut`, `stats`, `cli` |
| `kge/` | models, data, losses, sampling, trainer, grid, diagnostics, cli |
| `twotower.py` | two-tower model, tabular check, CLI |
| `symbolic.py` | KEGG signed-path baseline |
| `llm/` | masking, regimes, scoring, probe script |
| `decision_gate.py` | pre-registered win rule |
| `prospective.py`, `prospective_cpu.py`, `prospective_models.py` | temporal test: delta, controls, CPU models, deep-model scoring |
| `symbolic_cpu.py` | KEGG baseline on the real benchmark |
| `benchmark/external_fetch.py`, `benchmark/label_audit.py` | public-data ingestion, provenance and agreement audit |
| `baselines_cpu.py` | priors and tabular models on the real benchmark |
| `reporting.py` | figures and tables |
| `diagnostics/phase1.py` | Track 0 audit of Phase 1 artifacts |

Decisions are recorded in `docs/decisions.md` (DEC-017 … DEC-023 for Phase 2).
