# System Architecture & Module Contracts

*Aligned with [project.md](../../project.md) plan v2 (2026-12-12): one thesis, "does polarity supervision (weights) or signed context (prompts) fix polarity blindness?"*

## 1. End-to-End Architecture

```mermaid
flowchart TD
    OKG["OptimusKG v3.2 LCC<br/>(191,737 nodes / 21.8M edges)"] --> M1a["M1a: Audit (B - Done)"]
    M1a --> M1b["M1b: Harm Taxonomy (A - Done)<br/>harm_taxonomy.md, taxonomy.py"]
    OKG --> M4a["M4a: Drug-Centric Subgraph (B - Done)<br/>2.88M edges, DIS-GEN >= 0.30"]
    M4a --> M4b["M4b: Benefit & Harm Sets (B - Run done)<br/>build_sets.py -> harm_benefit_sets.parquet"]
    M1b --> M4b
    M4b --> M4c["M4c: Clinical Validation (A)<br/>Tier 2 precision per stratum"]
    M4c -->|"locks DEC-009, freezes v1"| M4b
    M4b --> M7["M7: Splits, train_subgraph, matched pairs (B+A)<br/>DEC-006 + DEC-010 (DRG-DRG check)"]

    M7 -->|"Gate 2"| S1["M6 / S1: Heuristics (C)<br/>degree, proximity, pathcount"]
    M7 -->|"Gate 2 + GPU OK"| S3["M8 / S3: KGE polarity ablation (C)<br/>undirected | typed | harm_aware (+blind)<br/>seeds 42-44"]
    M7 -->|"Gate 2 + M2a=GO"| S2["M9 / S2: TxGNN reference (C)"]
    M7 -->|"Gate 2 + M2b"| M10["M10: KG Serializer (D)"] --> S45["M11 / S4-S5: Qwen3-8B (D)<br/>zeroshot | undirected | signed | shuffled | randomtext"]

    S1 --> M3["M3: validate_predictions.py (Done)"]
    S2 --> M3
    S3 --> M3
    S45 --> M3

    M3 -->|"Gate 3: Validated JSONLs"| M12["M12: Master Audit Table (B)<br/>metrics.py + run.py; Tier 1 headline,<br/>Tier 2/3 as transfer"]
    M12 --> M13["M13: Diagnostics & Case Studies (A+B)"]
    M12 --> M14["M14: Conformal Safety Filter (D)<br/>global CRC; group experiment = stretch"]
    M7 -->|"cal split"| M14
```

*(M15 CellGemma probe: dropped.)*

---

## 2. Module Specifications & Contracts

### 2.1 Existing Modules (Verified from Code on `develop`)

#### `M1a` & `M4a` — Audit & Subgraph (`B/01_m1a_optimuskg_audit.ipynb`, `B/02_m4_subgraph_and_sets.ipynb`)
* **Inputs:** `optimuskg` Dataverse v3.2 LCC parquets.
* **Outputs:** `results/kg_stats.json`, `docs/schema_notes.md`, `results/subgraph_stats.json`, plus `drug_centric_subgraph/{nodes,edges}.parquet` (on B's Drive).
* **Improvement needed:** export notebook cells as parameterized scripts `src/data/audit.py` / `src/data/build_subgraph.py` (no `/content/drive/...` paths).

#### `M1b` — Taxonomy (`docs/harm_taxonomy.md`, `src/data/taxonomy.py`)
* **Contract:** `classify_drg_dis_edge`, `qualifies_tier2_safety_flag`, `qualifies_tier3_phenocopy`, `resolve_pair_conflicts`, `DEFAULT_GENERIC_PHENOTYPES`, `parse_properties`. `taxonomy.py` is the single source of truth for property parsing.

#### `M4b` — Benefit/Harm Sets (`src/data/build_sets.py`, `B/03_m4b_benefit_harm_sets.ipynb`, `src/test/test_build_sets.py`)
* **Inputs:** `nodes.parquet` + `edges.parquet` of the drug-centric subgraph (only `DRG-DIS`, `DRG-GEN`, `DIS-GEN`, `DRG-PHE`, `DIS-PHE` are read).
* **Output schema (`data/harm_benefit_sets.parquet`):** `disease_id`, `drug_id`, `label` (`benefit|harm`), `tier` (`0|1|2|3`), `source_fields`, `all_tiers`, `phase`. One row per `(disease_id, drug_id)`; a pair keeps its strongest tier (`1 > 2 > 3`) and `all_tiers`/`source_fields` record every reason.
* **Knobs (CLI):** `min_shared_targets` (Tier 2, `DEC-009`, frozen at 2), `--tier2-count-pk-genes` (turns off `DEC-014`: by default only pharmacological `DRG-GEN` relations count, i.e. not `ENZYME` / `TRANSPORTER` / `CARRIER`, the constant `PK_RELATIONS` in `taxonomy.py`), `min_shared` / `min_overlap` (Tier 3), `include_phe_contra`.
* **Checks:** `python -m src.data.audit_tier2_targets` (Tier 2 pairs without a pharmacological shared gene: 4,107 before `DEC-014`, 0 after; the audit tool reads `shared_targets=` from `source_fields`); `python -m src.data.check_phenotype_path_leak` (`DEC-015`: drug-phenotype-disease paths that restate the label, before and after the mask); `python -m src.models.llm.check_mask_consistency` (serializer and leak checker agree); `python -m src.data.gate2_manifest` (hashes of the frozen files, `--verify` for copies).
* **Stats output:** `results/set_stats.csv` (counts, conflicts, Tier 2 shared-target histogram, parquet sha256, parameters).
* **Rules enforced:** Tier 2/3 only for diseases with ≥ 1 clean benefit drug; conflicted pairs never re-enter as Tier 2/3; edge-direction sanity check raises `ValueError`.
* **Caveat:** `B/03` embeds a copy of `taxonomy.py` + `build_sets.py` as of the first run (before `DEC-014`); sets v1 were built with the CLI, not the notebook. Re-export the notebook before reusing it.

#### `M3` — Prediction Schema & Validator (`docs/prediction_schema.md`, `src/eval/validate_predictions.py`)
* **Contract (JSONL):** `disease_id`, `drug_id`, `score` (finite number, not `bool`), `model_name`, `split_id`. Higher = more likely to treat. Unsupported pairs are **omitted**, never scored `0`. No duplicate `(disease_id, drug_id, model_name, split_id)`.
* **CLI:** `python -m src.eval.validate_predictions <files...> [--pool <path>] [--strict-pool]`

#### `M5` — Evaluation Metrics (`src/eval/metrics.py`)
* **Functions:** `rank_drugs`, `hits_at_k`, `harm_at_k`, `polarity_auroc`, `matched_pair_accuracy`, `expected_random_harm_at_k`, `make_degree_bins`, `bootstrap_ci`, `evaluate_predictions`.
* **Contract for `evaluate_predictions`:** `preds_df` (Polars: `disease_id`, `drug_id`, `score`), `benefit_by_disease`, `harm_by_disease`, `drug_degrees` (from `train_subgraph/`), optional `matched_pairs_by_disease`; returns coverage, normalized recovery, benchmark score (chance fallbacks) with bootstrap CIs.
* **CLI (`src/eval/run.py`, done):** `python -m src.eval.run --predictions <jsonl...> --sets ... --splits ... --split test --train-edges ... [--nodes ...] [--matched-pairs ...] [--harm-tiers 1 2 3] [--breakdown area degree]`. Validates every file, restricts sets and predictions to the split's candidate pool, evaluates each harm tier separately (Tier 2/3 = transfer for KGE modes), and writes a long-format CSV (`model, tier, breakdown, group, scope, metric, mean, ci_lo, ci_hi, n_diseases, n_eligible_diseases, n_covered_diseases, coverage`). Disease-degree terciles are value-based (ties stay together); breakdown groups under `--min-group-diseases` (default 5) are skipped and listed.

#### Shared utility: `src/data/io.py` *(Implemented on `develop` / C; B to adopt in `M7`)*
Single loader for subgraph, `train_subgraph`, sets, splits, and matched-pairs Parquets (`load_nodes`, `load_edges`, `load_subgraph`, `load_sets`, `load_splits`, `load_matched_pairs`, `resolve_targets`, `resolve_data_paths`, and re-exported `parse_properties`); resolves base dir from `--data-dir` > `$CURE_DATA_DIR` > `data/` (with `m4a/`/`m4b/` Drive-mirror fallback). Already wired into `inventory_drg_drg.py`, `baselines.py`, `kge/train.py`, and `txgnn/infer.py`; tested in `src/test/test_io.py`.

---

### 2.2 Planned Modules (Contracts to Lock Before Coding)

#### `M7` — Splits, `train_subgraph`, Matched-Pair Probe (`src/data/build_splits.py`, `src/data/check_leakage.py`)
* **Status:** splits, `train_subgraph/` and the leakage report are done (`DEC-012`); Tier 1 matched pairs are built (`DEC-006`, `src/data/build_matched_pairs.py`); A's 30-pair review is the remaining step.
* **Method:** drugs are linked when Morgan(r2, 2048) Tanimoto >= 0.60 and when joined by a `DRG-DRG` `PARENT` edge; each connected component is one cluster (so max cross-split similarity < 0.60 holds by construction, unlike plain Butina). Whole clusters go 60/20/20 (seed 42). Clusters with no structured drug are `train`-only; a structure-less `PARENT` child moves with its structured parent.
* **CLI:** `python -m src.data.build_splits --subgraph-dir <M4a dir> --out-dir data --sets data/harm_benefit_sets.parquet` then `python -m src.data.check_leakage --splits data/splits_v1.parquet --train-subgraph data/train_subgraph --subgraph-dir <M4a dir>` (about 1 minute each).
* **Outputs:** `data/splits_v1.parquet` (`drug_id`, `split`, `cluster_id`, `seed`, `has_smiles`, `forced_train`); `data/train_subgraph/{nodes,edges}.parquet` (all `DRG-DIS` edges of `cal`/`test` drugs stripped); `data/matched_pairs_v1.parquet` (`disease_id`, `benefit_drug_id`, `harm_drug_id`, `tier`, `split`, `match_level`, `n_shared_targets`, `target_jaccard`, `degree_benefit`, `degree_harm`, `log2_degree_gap`, `same_drug_type`, `benefit_reused`, `seed`); `results/matched_pairs_stats.json`; `results/leakage_report.json`, `results/split_stats.csv`.
* **Leakage report (5 checks, CLI exits 1 on any failure):** max Tanimoto test/cal vs train < 0.60; zero `cal`/`test` `DRG-DIS` edges in `train_subgraph/`; zero `PARENT` edges bridging `train` and held-out drugs; no cluster spans two splits; only `DRG-DIS` edges were removed. It also lists **the relation types of every remaining edge touching a `cal`/`test` drug** (this is how `DEC-013` was found).
* **Matched pairs:** `python -m src.data.build_matched_pairs --sets data/harm_benefit_sets.parquet --splits data/splits_v1.parquet --train-subgraph data/train_subgraph --review-csv data/matched_pairs_review_for_A.csv` (about 10 seconds; `--tiers 1 2` for Tier 2 after `DEC-009`; `--split cal` for the calibration split). A harm drug is paired with ONE benefit drug of the same disease, with `abs(log2(1+degree)) gap <= 1.0` as a hard rule and a shared pharmacological target (`DRG-GEN` without `ENZYME`/`TRANSPORTER`/`CARRIER`) preferred; harm drugs with no benefit drug in range stay unmatched and are counted. Read `match_level` (`target` / `degree`) and `benefit_reused` to report subsets.
* **Open decision:** none for pairs; A confirms `DEC-006` through the review. Optional Tier 2 pairs: `--tiers 2 --out data/matched_pairs_tier2_v1.parquet --stats-json results/matched_pairs_tier2_stats.json` (5,261 pairs, but only 107 distinct harm drugs; not part of the `M11` budget).

#### `M6` — Heuristics (`src/models/baselines.py`)
`degree_prior`, `network_proximity`, `path_count` → `results/preds/{degree,proximity,pathcount}.jsonl`, `results/baselines.csv`. Run on frozen v1 (B, 2026-12-13): `python -m src.models.baselines --data-dir data --harm-tiers 1 2 3 --out-dir <dir for the three JSONL files, 30-52 MB each> --out-csv results/baselines.csv` (a few minutes on CPU).

#### `M8` — KGE Polarity Ablation (`src/models/kge/train.py`, `log_utils.py`)
* **Scored triple (all modes):** `(drug, "DRG-DIS:INDICATION", disease)`; RotatE or ComplEx, dim 200; seeds 42, 43, 44.
* **Modes (`--ablation-mode`), exactly as `project.md` Table 2.4a:**

| Mode | `DRG-GEN` | `INDICATION` / `CONTRAINDICATION` (train drugs) | Negatives |
|---|---|---|---|
| `blind` *(optional)* | collapsed to `TARGETS` | collapsed into one `ASSOCIATED` relation | uniform |
| `undirected` | collapsed to `TARGETS` | two relations | uniform |
| `typed` | full | two relations | uniform |
| `harm_aware` | full | two relations | uniform + train-drug `CONTRAINDICATION` pairs as hard negatives |

* **Guards:** `assert_no_drg_dis_leakage()`; `DEC-010` `DRG-DRG` inventory before any run; omit isolated test drugs (coverage).
* **Outputs:** `results/preds/kge_{mode}_seed{42,43,44}.jsonl`, `results/kge_training_log.csv`.

#### `M9` — TxGNN Mapping & Inference (`src/models/txgnn/`)
Reference system only (PrimeKG pretraining caveat). Outputs: `data/id_map_primekg_optimuskg.csv`, `results/id_map_coverage.json`, `results/preds/txgnn.jsonl`, `docs/id_map_check_provisional.csv` (non-clinical ontology audit), `docs/id_map_check.csv` (A's canonical override CSV; `infer.py` and `sample_id_map.py` merge them so A's filled rows take precedence).

#### `M4c` / `M7` Review Summary & `M13` Failure Extractor *(Pluggable Prep for A)*
* **`src/data/review_summary.py`** (`src/test/test_review_summary.py`): standalone CLI aggregating A's `M4c` (`validation_sample_for_A.csv`) and `M7` (`matched_pairs_review_for_A.csv`) verdicts into `DEC-009` / `DEC-006` / Tier 3 threshold reports without touching clinical inputs.
* **`src/eval/failure_analysis.py`** (`src/test/test_failure_analysis.py`): standalone CLI extracting top Tier 1 harm false positives + `train_subgraph/` shared-target mechanisms per therapeutic area into `results/failure_examples.csv` for A's `M13` `docs/case_studies.md` writeup.

#### `M10` & `M11` — LLM Serializer & Inference (`src/models/llm/`)
* **Regimes (5):** `zeroshot`, `undirected`, `signed`, `shuffled`, `randomtext` (length-matched irrelevant graph-like text, separates "graph content hurts" from "extra tokens hurt"). The queried `DRG-DIS` edge is never in any context. A confirms `signed` context does not leak disease-level harm through `DRG-PHE` `CONTRAINDICATION` edges.
* **`DEC-015` mask (on by default):** `KGContextSerializer(mask_exact_name_phenotype=True)` drops a `drug -> phenotype <- disease` path when the phenotype has the same normalized name as the queried disease, in every regime and for every relation (it never looks at the pair's label). Related phenotypes stay. `--no-mask-exact-name` (on `serialize.py` and `run_inference.py`) turns it off for the with/without ablation. `python -m src.models.llm.check_mask_consistency` runs the real serializer over `data/phenotype_path_flags_v1.parquet` and must report 0 mismatches against `src.data.check_phenotype_path_leak` (`results/dec015_mask_effect.json`).
* **Scoring:** `log P(Yes) − log P(No)` via `score_yes_no.py`.
* **Bonus (time-boxed, probe only):** `d1-2B` needs its own `P(yes)` scorer (custom `system_one()` API); `Nanbeige4.3-3B` with thinking off and first-token logits.
* **Outputs:** `results/preds/llm_{zeroshot,undirected,signed,shuffled,randomtext}.jsonl`, `results/llm_raw/`, `results/llm_run_log.md`.

#### `M14` — Conformal Safety Layer (`src/safety/crc.py`)
Label-independent safety score; finite-sample CRC on `cal`, applied to the best graph model + best LLM regime from `M12`. Outputs: `results/conformal_pareto.csv` (core), `results/conformal_groups.csv` (**stretch**). Tests: `src/test/test_crc.py`.

---

## 3. Codebase Improvements Needed

1. **Test directory:** `src/test/` is canonical (`python -m pytest src/test/`); remove remaining `tests/` references.
2. **Notebook-to-module migration:** `B/01`, `B/02` hardcode Colab paths; `B/03` embeds a copy of `src/data/*.py` (drift risk).
3. **`DEC-010` `PARENT` leak:** `M7` must merge clusters joined by `DRG-DRG` `PARENT` edges and `check_leakage.py` must report zero bridging `PARENT` edges; `M10` should not render `SYNERGISTIC_INTERACTION` as if it were synergy.
