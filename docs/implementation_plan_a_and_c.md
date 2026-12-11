# Detailed Implementation Plan: Person A & Person C

**Project:** *Cure or Cause? Auditing Polarity Blindness in Biomedical Knowledge Graph Drug Repurposing*  
**Branch Purpose:** Actionable engineering & clinical workflow plan for **Person A** (Clinical ground truth & interpretation lead) and **Person C** (Models engineer), grounded in the current `main` codebase and aligned with **Person B** and **Person D** to prevent redundant work.

---

## 1. Current Repository Baseline & Schema Reality Check

### 1.1 Already Implemented on `main`
| Module | Owner | Status | Existing Files | Notes for A & C |
|---|---|---|---|---|
| **M0 (partial)** | B | Partial | `project.md`, `.gitignore` | `environment.md`, `requirements.txt`, `docs/primer_notes.md`, and `docs/decisions.md` do **not** exist yet. `.gitignore` does not yet ignore `data/`, `*.parquet`, `*.ckpt`, `.env`. |
| **M1a** | B | **Done** | `B/01_m1a_optimuskg_audit.ipynb`, `results/kg_stats.json`, `docs/schema_notes.md` | Full OptimusKG v3.2 LCC audit completed (191,737 nodes; 21,833,630 edges). |
| **M3** | C | **Done** | `docs/prediction_schema.md`, `src/eval/validate_predictions.py` | JSONL schema & CLI validator (`validate_file`, `--pool`, `--strict-pool`) are ready. |
| **M4a** | B | **Done** | `B/02_m4_subgraph_and_sets.ipynb`, `results/subgraph_stats.json` | Drug-centric subgraph built (`95,896` nodes, `2,881,436` edges, `DIS-GEN evidence_score >= 0.30`). Saved to Colab/Google Drive (`/content/drive/MyDrive/cure_or_cause/m4a`), not committed to Git. |
| **M4b** | B | **Blocked on A (M1b)** | — | `02_m4_subgraph_and_sets.ipynb` only covers M4a. M4b (`harm_benefit_sets.parquet`) cannot start until A finalizes `docs/harm_taxonomy.md`. |
| **M5** | B | **Core Done** | `src/eval/metrics.py`, `src/test/test_metrics.py` | Core metric functions & pytest tests exist (`evaluate_predictions`, `polarity_auroc`, `hits_at_k`, `harm_at_k`, `matched_pair_accuracy`, `expected_random_harm_at_k`, `bootstrap_ci`). Missing `src/eval/run.py` CLI and tier/area/degree breakdown options. |

### 1.2 Critical OptimusKG v3.2 Findings from `M1a` That Affect A & C
Before writing any new code or taxonomy rules, A and C must account for five facts discovered in `docs/schema_notes.md` and `results/kg_stats.json`:

1. **Eligibility count is healthy:** **396** diseases have both `INDICATION` and `CONTRAINDICATION` edges (well above the `>= 100` threshold).
2. **OnSIDES `ADVERSE_DRUG_REACTION` is disconnected in v3.2:** LCC has **0** `ADVERSE_DRUG_REACTION` edges. All 574 `ADVERSE_DRUG_REACTION` edges in the full graph live in isolated `RXNORM:* -> meddra:*` components (62 drugs, 164 phenotypes) with **0 overlap** with `DIS-PHE` edges. Connected `DRG-PHE` edges in the LCC (`13,184` total) are `CONTRAINDICATION` (`8,278`), `ASSOCIATED_WITH` (`3,677`), `INDICATION` (`1,028`), and `OFF_LABEL_USE` (`201`) from `DRUG_CENTRAL` and `OPEN_TARGETS`.
   - **Action for A (`M1b`):** Tier 3 cannot use `DRG-PHE` `ADVERSE_DRUG_REACTION` as originally written in `project.md`. A must inspect sample `DRG-PHE` (`ASSOCIATED_WITH` / `CONTRAINDICATION`) edges and revise Tier 3 accordingly (or decide whether Tier 3 uses `DRG-PHE` `ASSOCIATED_WITH` overlap with `DIS-PHE`, or RXNORM/MedDRA crosswalks).
3. **All `OFF_LABEL_USE` phases are `null`:** All 827 `DRG-DIS` `OFF_LABEL_USE` edges have `highest_clinical_trial_phase = null`.
   - **Action for A (`M1b`):** Decide explicitly whether to exclude `OFF_LABEL_USE` from $B_d$ or include it without a phase filter, and whether `INDICATION` edges should exclude preclinical/unknown phases (`-1.0`, `0.5`, `None`).
4. **Silent source conflicts inside `DRG-DIS`:** `339` `DRG-DIS` rows have `relation = "INDICATION"` while `properties.relation_conflict = true` and `properties.relation_assertions` contains **both** `INDICATION` and `CONTRAINDICATION` (plus `234` with `INDICATION` + `OFF_LABEL_USE`).
   - **Action for A (`M1b`) & B (`M4b`):** Conflict filtering must inspect `properties.relation_conflict` / `relation_assertions`, not just distinct edge rows.
5. **No `atc` field on `DRG` nodes (`has_atc: 0`):** `DRG` properties include `name`, `canonical_smiles`, `inchi`, `inchi_key`, `source_ids`, `synonyms`, `chemical_abstracts_service_number`, `unique_ingredient_identifier`, `fda_labels` (an integer count), etc.—but no ATC column.
   - **Action for A (`M7` prep) & C (`M9`):** A must plan an external WHO ATC mapping (or agree with B to match pairs using shared targets/scaffolds instead). C can use `source_ids`, `inchi_key`, `name`, and `synonyms` for PrimeKG↔OptimusKG mapping.

---

## 2. Readiness Matrix: What Can Start NOW vs. What Must Wait

### 2.1 Person A Readiness
| Work Item | Can Start Now? | Depends On | Priority |
|---|---|---|---|
| **M0:** Clinical primer + `docs/primer_notes.md` | **YES (Now)** | None | Immediate |
| **M1b:** `docs/harm_taxonomy.md` | **YES (Now — URGENT)** | `M1a` (`schema_notes.md` — **Done**) | **Critical path blocker** for B's M4b & M7 |
| **M7 prep:** External ATC code lookup for OptimusKG `DRG` nodes | **YES (Now)** | `DRG` node IDs/names/InChIKey from M4a subgraph | High (unblocks M7 matched-pair probe) |
| **M17 (early):** Intro & OptimusKG/Taxonomy draft text (Sec 1–2) | **YES (Now)** | `M1a`, `M1b` | Low/Parallel |
| **M4c:** Clinical validation of Tier 1–3 & `INDICATION` samples | **WAIT** | B finishing **M4b** (`harm_benefit_sets.parquet`) | After M4b |
| **M7 review:** Sign off on 30 matched pairs | **WAIT** | B finishing **M7** (`matched_pairs_v1.parquet`) | After M7 |
| **M9 review:** Spot-check 50 PrimeKG↔OptimusKG mappings | **WAIT (or partial)** | C finishing **M9** ID map (`id_map_primekg_optimuskg.csv`) | Can start as soon as C builds map |
| **M10 review:** Check `KG-Signed` LLM prompt examples | **WAIT** | D finishing **M10** (`results/prompt_examples.md`) | After M10 |
| **M13:** Failure-mode extraction & clinical case studies | **WAIT** | B finishing **M12** (`master_table.csv`) | Stage 4 |
| **M15 (optional):** CellGemma gene selection & interpretation | **WAIT** | **M12 + M13** | Stage 4 (last) |

### 2.2 Person C Readiness
| Work Item | Can Start Now? | Depends On | Priority |
|---|---|---|---|
| **M0:** Confirm shared GPU/compute with B; create `environment.md`, `requirements.txt`, `docs/primer_notes.md` | **YES (Now)** | Team sync with B/D | Immediate |
| **M2a:** TxGNN checkpoint feasibility (2h time-box) + `docs/feasibility.md` | **YES (Now)** | None (uses OptimusKG node list from M4a) | **Critical path (Gate 1)** |
| **M3:** Prediction schema & validator | **DONE** | — | Complete (add unit/CLI test if needed) |
| **M9 (part 1):** Build PrimeKG↔OptimusKG ID map (`data/id_map_primekg_optimuskg.csv`) | **YES (if M2a = GO)** | `M2a = GO` + `nodes.parquet` from M4a | High (allows early review by A) |
| **M6 (code only):** Implement & unit-test `src/models/baselines.py` on toy/M4a graph | **YES (Scaffolding)** | `M3` (**Done**), `M4a` (**Done**) | High (ready to run as soon as M7 lands) |
| **M8 (code only):** Implement & dry-run `src/models/kge/train.py` (PyKEEN pipeline) | **YES (Scaffolding)** | `M4a` (**Done**) | Medium |
| **M6 (final runs):** Export `degree.jsonl`, `proximity.jsonl`, `pathcount.jsonl` | **WAIT** | **M4b** (sets) & **M7** (`train_subgraph/` + test pool) | **Cannot run final preds before M7**, or `DRG-DIS` edges will leak |
| **M8 (final training):** Train PyKEEN (seeds 42, 43, 44) & export `kge_seed*.jsonl` | **WAIT** | **Gate 2** (`train_subgraph/`, `splits_v1.parquet`, eligible diseases) | Stage 3 |
| **M9 (part 2):** Run TxGNN inference on test pool & export `txgnn.jsonl` | **WAIT** | **M2a = GO**, **Gate 2** (test pool + eligible diseases), A's spot check | Stage 3 |
| **M15 (optional):** CellGemma Stage-1 inference | **WAIT** | **M12 + M13** (failure pairs) | Stage 4 (optional) |

---

## 3. Detailed Implementation Plan for Person A

### A-Step 1: `M0` — Primer & Decisions Setup (Day 1, ~1–2 h)
1. Prepare and deliver the 30–45 minute clinical primer covering:
   - `INDICATION` vs. `OFF_LABEL_USE` vs. `CONTRAINDICATION` (including conditional contraindications).
   - Drug–gene mechanisms (`AGONIST`, `PARTIAL_AGONIST`, `ANTAGONIST`, `INVERSE_AGONIST`, `INHIBITOR`, `ACTIVATOR`, `BLOCKER`, `POSITIVE/NEGATIVE_ALLOSTERIC_MODULATOR`) and why undirected models confuse opposing mechanisms.
   - Phenotypes/MedDRA/Mondo and WHO ATC hierarchy.
2. Add 5 takeaways from the CS ranking/conformal primer to `docs/primer_notes.md`.

### A-Step 2: `M1b` — Harm Taxonomy v0 (`docs/harm_taxonomy.md`) (Immediate Priority, ~3 h)
Unblocks B's `M4b` (`harm_benefit_sets.parquet`) and `M7`. Must explicitly specify machine-implementable rules for OptimusKG v3.2:
1. **Benefit Set ($B_d$):**
   - Primary rule: `DRG-DIS` edges where `relation == "INDICATION"` AND `properties.relation_conflict == false` (or `relation_assertions` does not include `CONTRAINDICATION`).
   - Address `OFF_LABEL_USE` (`827` edges, all `phase = null`): explicitly decide whether to exclude `OFF_LABEL_USE` from $B_d$ or include as a separate sensitivity flag, and whether to filter `INDICATION` by `highest_clinical_trial_phase` (`-1.0`, `0.5`, `None` vs. `>= 1` or `>= 3`). Log decision in `docs/decisions.md`.
2. **Harm Set ($H_d$) — 3 Separate Tiers:**
   - **Tier 1 (Primary headline):** `DRG-DIS` edges with `relation == "CONTRAINDICATION"`.
   - **Tier 2 (Safety flags):** Drugs with `black_box_warning == true` (`870` drugs) or `has_been_withdrawn == true` (`221` drugs) that are connected to disease $d$ or share a `DRG-GEN` target with any drug in $B_d$. Define exact connection/sharing rule (e.g., 2-hop `DRG -> GEN <- DIS` or shared target with $B_d$, excluding drugs already in $B_d$).
   - **Tier 3 (Phenocopy / Iatrogenic — revised for v3.2):**
     - Because `ADVERSE_DRUG_REACTION` has 0 edges in the LCC, inspect 20–30 sample rows of `DRG-PHE` (`ASSOCIATED_WITH` `3,677` edges, `CONTRAINDICATION` `8,278` edges) from `M4a` to verify clinical meaning.
     - Define either:
       - Option A: `DRG-PHE` (`ASSOCIATED_WITH`) phenotype overlap with `DIS-PHE` (`PHENOTYPE_PRESENT`), **after removing generic phenotypes** (nausea, vomiting, headache, fatigue, dizziness, rash, diarrhea, fever, insomnia, etc. — provide exact CURIE/name exclusion list) and requiring a minimum count/Jaccard/proportion threshold (e.g., `>= 3` shared specific phenotypes or `>= 30%` of disease phenotypes).
       - Option B: Attempt RXNORM/MedDRA crosswalk on the 574 OnSIDES edges + fallback to Option A if coverage is too low (`< 50` drugs).
3. **Conflict Resolution & Gotchas:**
   - Remove any `(disease_id, drug_id)` pair appearing in both $B_d$ and $H_d$ (including the `339` silent `relation_conflict` edges).
   - Provide 3 worked clinical examples per tier (e.g., Haloperidol/D2 antagonists in Parkinson's; withdrawn/black-boxed drugs; phenocopy drugs).

### A-Step 3: `M7` Prep — WHO ATC Mapping (`docs/atc_mapping_notes.md` / `data/drug_atc_map.parquet`) (~3 h)
Since `has_atc = 0` on `DRG` nodes:
1. Inspect `DRG` node properties (`source_ids`, `inchi_key`, `canonical_smiles`, `unique_ingredient_identifier`, `name`) for the `~4,000` approved drugs / `DRG-DIS` drugs.
2. Either map drugs to WHO ATC level-4 codes via ChEMBL/RxNorm/UNII lookup (save `drug_id -> atc_level4` table) **or** formalize a fallback matching rule with B (e.g., degree bin + shared primary `DRG-GEN` target or Tanimoto scaffold cluster) and record it in `docs/decisions.md`.

### A-Step 4: `M4c` — Clinical Validation (After B finishes `M4b`, ~3–4 h)
1. Write/run a stratified sampling helper (or ask B to export a blind review CSV) pulling:
   - `20` `INDICATION` pairs ($B_d$)
   - `20` Tier 1 (`CONTRAINDICATION`) pairs
   - `20` Tier 2 (safety-flag) pairs
   - `50` Tier 3 (phenocopy) pairs, stratified by shared phenotype count/frequency so generic terms are surfaced.
2. Verify each pair against DailyMed/FDA labels, DrugBank, or PubMed; label as `sensible` / `questionable` / `wrong` with citation in `docs/validation_sheet.csv`.
3. Compute precision per tier in `docs/validation_summary.md`. If Tier 3 precision `< 60%`, tighten exclusion list/threshold with B and re-sample `25` pairs; otherwise recommend keep or drop-from-headline. Freeze **Benchmark v1** (`harm_benefit_sets.parquet`) with B.

### A-Step 5: `M7`, `M9`, `M10` Reviews (Stage 2–3 Checkpoints, ~1–2 h each)
- **M7:** Review 30 random `(benefit_drug, harm_drug)` pairs from `data/matched_pairs_v1.parquet` to verify no duplicate/synonym drugs or broken matches.
- **M9 (if TxGNN is GO):** Spot-check 50 random rows of C's `data/id_map_primekg_optimuskg.csv` -> output `docs/id_map_check.csv` with precision %.
- **M10:** Review `results/prompt_examples.md` (5 examples per LLM regime) to confirm `KG-Signed` is clinically accurate and does not leak `CONTRAINDICATION` labels.

### A-Step 6: `M13` — Failure-Mode Diagnostics & Case Studies (After B's `M12`, ~1 day)
1. Query `results/master_table.csv` and prediction JSONLs (with B's query support) for top 10–15 Tier 1 false positives per system in:
   - Psychiatry / Neurology (specifically test **Parkinson's disease + D2 antagonists** e.g. Haloperidol, Metoclopramide, Risperidone)
   - Cardiology
   - Oncology
2. Check whether failures persist across S1 (baselines), S2 (TxGNN), S3 (KGE), and S5 (`KG-Undirected`), and whether `KG-Signed` fixes them.
3. Produce `results/failure_examples.csv`, `results/stratified_results.csv`, and `docs/case_studies.md` (4–6 sourced clinical paragraphs).

### A-Step 7: `M15` (Optional), `M16`, `M17`, `M18`
- **M15 (if time & GPU permit):** Pre-register 15–20 oncology benefit–harm pairs & `DIS-GEN` upregulated gene lists before C runs CellGemma; interpret output in `docs/cellgemma_interpretation.md`.
- **M16:** Sketch Figure 1 (polarity blindness conceptual diagram) and write captions.
- **M17–M18:** Draft Abstract, Sec 1, Sec 2, Sec 5.3, Sec 6; run claim/number cross-checks.

---

## 4. Detailed Implementation Plan for Person C

### C-Step 1: `M0` — Compute & Environment Setup (Day 1, ~1–2 h)
1. Coordinate with B on the shared GPU environment (Colab Pro / Kaggle / local or university GPU).
2. Create `environment.md` (GPU model, VRAM, CUDA, Python version) and `requirements.txt` (pin `polars`, `numpy`, `pykeen`, `torch`, `rdkit`, `networkx`/`scipy`, `pytest`, etc. — verify exact versions used in B's notebooks).
3. Write 5 primer notes in `docs/primer_notes.md`.

### C-Step 2: `M2a` — TxGNN Feasibility Check (Immediate Priority, 2-hour strict time-box)
1. Locate official TxGNN repository and released pretrained checkpoint (record source URL and file size before downloading).
2. Test loading the checkpoint and running inference for 1 sample disease in the agreed GPU environment.
3. Inspect PrimeKG node IDs/names used by TxGNN vs. OptimusKG `DRG` (`17,747` nodes) and `DIS` (`36,740` nodes) in `M4a`'s `nodes.parquet`, and estimate % coverage.
4. Document reproduction steps, runtime/VRAM, coverage estimate, and verdict (**GO** or **NO-GO**) in `docs/feasibility.md`.
   - **Rule:** If still failing after 2 hours, mark **NO-GO**, drop System S2 (`M9`), and move directly to `M6`/`M8`.

### C-Step 3: Shared Subgraph & Split Loader + `M6` Trivial Baselines (`src/models/baselines.py`)
**Scaffolding can be written NOW against M4a `drug_centric_subgraph/`; final JSONL generation MUST wait for `M7` (`train_subgraph/` + `splits_v1.parquet`).**
1. Build a clean CLI script `src/models/baselines.py` accepting `--train-edges`, `--sets`, `--splits`, `--out-dir`, `--split-id`:
   - **Degree Prior (`degree_prior`):** Total degree of each `DRG` node in `train_subgraph/` (same score across all eligible test diseases for every drug in the candidate test pool).
   - **Network Proximity (`network_proximity`):** For each `(disease, drug)`, compute average shortest-path distance in `train_subgraph/` over the gene/protein interaction network (`GEN-GEN`, optionally `PWY-GEN`) between drug targets (`DRG-GEN`) and disease genes (`DIS-GEN`). Negate distance so higher = closer. Handle unreachable pairs consistently (either omit if drug/disease has 0 gene connections or use a documented max-distance cap; note: M3 rule prefers omitting unmappable/isolated entities or documenting exact convention). Precompute all-pairs/source-target shortest paths via `scipy.sparse.csgraph.shortest_path` on the `20,260`-node `GEN` subgraph for fast vectorized lookup.
   - **Common-Neighbour / 2-Hop Path Counts (`path_count`):** Sum (or separate + combined) of 2-hop paths `DRG -> GEN <- DIS` and `DRG -> PHE <- DIS` in `train_subgraph/`. (Exclude direct `DRG-DIS` edges—already stripped for test drugs in `train_subgraph/`).
2. Export `results/preds/degree.jsonl`, `results/preds/proximity.jsonl`, `results/preds/pathcount.jsonl` adhering strictly to `docs/prediction_schema.md`.
3. Validate all 3 files with `python -m src.eval.validate_predictions results/preds/*.jsonl --pool <test_pool> --strict-pool`.
4. Evaluate with B's `src/eval/metrics.py` (`evaluate_predictions`) and save `results/baselines.csv`. Verify `degree_prior` Polarity AUROC (flag if far from `0.5`).

### C-Step 4: `M8` — PyKEEN KGE Model (`src/models/kge/train.py`)
**Scaffolding can be written NOW; final training MUST wait for Gate 2 (`data/train_subgraph/` and `data/splits_v1.parquet`).**
1. Convert `data/train_subgraph/edges.parquet` into PyKEEN triples `(from, f"{label}:{relation}", to)` so OptimusKG relation types remain distinct (`DRG-GEN:ANTAGONIST` vs `DRG-GEN:AGONIST`, etc.).
2. Assert zero `cal`/`test` `DRG-DIS` edges exist in the training triples.
3. Split a small validation slice (e.g. 5%) from `train` edges for early stopping (never touch `cal` or `test` edges).
4. Train **one** architecture (**RotatE** or **ComplEx**, embedding dim `200` or `256`) for 3 seeds (`42`, `43`, `44`). Save checkpoints locally in `data/ckpt/` (gitignored) and metrics to `results/kge_training_log.csv`.
5. Score `(drug, "DRG-DIS:INDICATION", disease)` for every `(eligible test disease, candidate test drug)` where both nodes appear in `train_subgraph/` (isolated drugs are omitted per M3 schema, and coverage % is logged).
6. Export `results/preds/kge_seed42.jsonl`, `kge_seed43.jsonl`, `kge_seed44.jsonl` and validate with `src/eval/validate_predictions.py`.

### C-Step 5: `M9` — TxGNN Mapping & Inference (`src/models/txgnn/`) *(Only if `M2a == GO`)*
1. **Part 1 (Can start immediately after `M2a == GO`):**
   - Build PrimeKG↔OptimusKG mapping (`data/id_map_primekg_optimuskg.csv` with columns: `entity_type`, `optimus_id`, `primekg_id`, `match_type` [`exact_id`, `inchi_key`, `synonym`, `name`]).
   - Match drugs via `source_ids` (DrugBank IDs), `inchi_key`, and normalized `name`/`synonyms`. Match diseases via Mondo ID (`MONDO:*` CURIEs / `xrefs`) and normalized `name`/`exact_synonyms`.
   - Hand 50 random mappings to **A** for spot-check (`docs/id_map_check.csv`) and remove/fix errors.
2. **Part 2 (After Gate 2):**
   - Compute and save exact coverage over eligible test diseases and test candidate drugs in `results/id_map_coverage.json`.
   - Run TxGNN inference on covered pairs only (omit unmapped pairs per M3; never pad with `0.0`).
   - Export `results/preds/txgnn.jsonl`, validate with `validate_predictions.py`, and document the PrimeKG pretraining leakage caveat.

### C-Step 6: `M15` (Optional), `M17`, `M18`
- **M15 (only if M12–M14 are done and GPU/time allow):** Implement `src/models/cellgemma/run_probe.py` using `google/cellgemma-e4b` (BF16, Stage 1 only, `max_new_tokens=512`) on A's 15–20 oncology pairs -> `results/cellgemma_probe.csv`.
- **M17–M18:** Write Sec 4 (S1–S3) and Sec 5.5 (with A); participate in clean-clone reproducibility testing.

---

## 5. Collaboration Protocol: Avoiding Redundant Code & Sync Failures

### 5.1 Shared Data & Code Contracts (Do Not Reimplement!)
| Responsibility | Single Source of Truth | Rule for Teammates |
|---|---|---|
| **Prediction format & validation** | `docs/prediction_schema.md`, `src/eval/validate_predictions.py` (C) | B, C, D must run `validate_predictions.py` before committing any `.jsonl` under `results/preds/`. |
| **Metric calculation** | `src/eval/metrics.py` (B) | C and D must **not** write custom AUROC/Hits@10/Harm@k code in model scripts; call `evaluate_predictions` or B's `src/eval/run.py`. |
| **Subgraph & properties I/O** | Shared helper `src/data/io.py` (B/C agree on API) | Instead of copy-pasting Colab/Drive paths and `json.loads(properties)` in 4 places, put `load_subgraph(data_dir)` and `parse_node_props()` in one shared module with configurable `--data-dir` / env var `CURE_DATA_DIR`. |
| **Benchmark v1 freeze** | `data/harm_benefit_sets.parquet`, `data/splits_v1.parquet`, `data/train_subgraph/`, `data/matched_pairs_v1.parquet` (B) | All final runs (M6, M8, M9, M11, M12, M14) must record the exact `split_id` (e.g., `test_v1`) and verify hashes/counts match Gate 2. |
| **Decisions & thresholds** | `docs/decisions.md` | Any threshold change (Tier 3 rule, `OFF_LABEL_USE` handling, Tanimoto cutoff, proximity max-dist, KGE relation choice) gets a 1-line dated entry. |

### 5.2 Recommended Git Branching & PR Workflow
1. **Update `.gitignore` first (B/C):** Add `data/`, `*.parquet`, `*.ckpt`, `*.pt`, `.env`, `results/llm_raw/` so large binaries/weights are never committed accidentally.
2. **Branch per module/owner:**
   - A: `feat/a-m1b-taxonomy`, `feat/a-m4c-validation`, `feat/a-m13-diagnostics`
   - B: `feat/b-m4b-sets`, `feat/b-m5-cli`, `feat/b-m7-splits`
   - C: `feat/c-m2a-txgnn`, `feat/c-m6-baselines`, `feat/c-m8-kge`, `feat/c-m9-txgnn`
   - D: `feat/d-m2b-qwen`, `feat/d-m10-serializer`, `feat/d-m11-llm`, `feat/d-m14-crc`
3. **Required PR Reviews (from `project.md` pairing rules):**
   - `A <-> B` review all harm/benefit rules, sets, and matched pairs.
   - `B` reviews every prediction file / generator from `C` and `D` against M3 schema.
   - `C <-> D` review each other's modeling/safety code (`baselines.py`, `kge/train.py`, `serialize.py`, `crc.py`).

### 5.3 Execution Timeline & Synchronization Gates
```
NOW (Parallel Unblocked Work)
  ├── A: M0 primer + M1b (harm_taxonomy.md)  ──┐
  ├── B: M5 run.py CLI + M7 prep              ├──► [A finishes M1b] ──► B: M4b sets ──► A: M4c validation
  ├── C: M0 env + M2a (TxGNN GO/NO-GO) + M6/M8 scaffolding                 │
  └── D: M0 + M2b (Qwen3-8B feasibility) + M10 scaffolding                 ▼
                                                                    B: M7 splits + matched pairs
                                                                           │
                                              ═════════════════════════════╧═════════════════════════════
                                              GATE 2: Benchmark v1 Frozen (sets + splits + train_subgraph)
                                              ═════════════════════════════╤═════════════════════════════
                                                                           ▼
                                              ┌────────────────────────────┼────────────────────────────┐
                                              ▼                            ▼                            ▼
                                       C: M6, M8, M9                D: M10 (finalize), M11       A: M7/M9/M10 reviews
                                              └────────────────────────────┼────────────────────────────┘
                                                                           ▼
                                              ═══════════════════════════════════════════════════════════
                                              GATE 3: All prediction JSONLs validated & committed
                                              ═══════════════════════════════════════════════════════════
                                                                           │
                                              ┌────────────────────────────┼────────────────────────────┐
                                              ▼                            ▼                            ▼
                                       B: M12 Master Table          D: M14 Conformal Filter      A: M13 Case Studies
```
