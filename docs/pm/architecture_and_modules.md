# System Architecture & Module Contracts

## 1. End-to-End Architecture

```mermaid
flowchart TD
    OKG["OptimusKG v3.2 LCC<br/>(191,737 nodes / 21.8M edges)"] --> M1a["M1a: Audit (B - Done)<br/>kg_stats.json, schema_notes.md"]
    M1a --> M1b["M1b: Harm Taxonomy (A - Next)<br/>docs/harm_taxonomy.md"]
    OKG --> M4a["M4a: Drug-Centric Subgraph (B - Done)<br/>2.88M edges, DIS-GEN >= 0.30"]
    M4a --> M4b["M4b: Benefit & Harm Sets (B)<br/>harm_benefit_sets.parquet"]
    M1b --> M4b
    M4b --> M4c["M4c: Clinical Validation (A)<br/>validation_summary.md"]
    M4b --> M7["M7: Analogue-Aware Splits & Probe (B+A)<br/>splits_v1, train_subgraph, matched_pairs_v1"]

    M7 -->|"Gate 2: train_subgraph + test pool"| S1["M6 / S1: Baselines (C)<br/>degree, proximity, pathcount"]
    M7 -->|"Gate 2"| S3["M8 / S3: PyKEEN KGE (C)<br/>RotatE/ComplEx seeds 42-44"]
    M7 -->|"Gate 2 + M2a=GO"| S2["M9 / S2: TxGNN (C)<br/>PrimeKG map + inference"]
    M7 -->|"Gate 2 + M2b"| M10["M10: KG Serializer (D)"] --> S45["M11 / S4-S5: Qwen3-8B (D)<br/>0-shot, Undirected, Signed, Shuffled"]

    S1 --> M3["M3: validate_predictions.py (C - Done)"]
    S2 --> M3
    S3 --> M3
    S45 --> M3

    M3 -->|"Gate 3: Validated JSONLs"| M12["M12: Master Audit Table (B)<br/>src/eval/metrics.py + run.py"]
    M12 --> M13["M13: Diagnostics & Case Studies (A+B)"]
    M12 --> M14["M14: Conformal Safety Filter (D)<br/>src/safety/crc.py"]
    M7 -->|"cal split"| M14
```

---

## 2. Module Specifications & Contracts

### 2.1 Existing Modules (Verified from Code)

#### `M1a` & `M4a` — Audit & Subgraph (`B/01_m1a_optimuskg_audit.ipynb`, `B/02_m4_subgraph_and_sets.ipynb`)
* **Inputs:** `optimuskg` Dataverse v3.2 (`largest_connected_component_nodes.parquet`, `largest_connected_component_edges.parquet`).
* **Outputs:** `results/kg_stats.json`, `docs/schema_notes.md`, `results/subgraph_stats.json`, plus `drug_centric_subgraph/{nodes,edges}.parquet` (`95,896` nodes; `2,881,436` edges keeping `DRG-*`, `DIS-PHE`, `DIS-DIS`, `PHE-PHE`, `GEN-GEN`, `PWY-GEN`, and `DIS-GEN` with `evidence_score >= 0.30`).
* **Improvement needed:** Extract notebook cells into reproducible Python scripts `src/data/audit.py` and `src/data/build_subgraph.py` without hardcoded `/content/drive/...` paths.

#### `M3` — Prediction Schema & Validator (`docs/prediction_schema.md`, `src/eval/validate_predictions.py`)
* **Contract (JSONL):** Required keys `disease_id` (`str`), `drug_id` (`str`), `score` (finite `int|float`, not `bool`), `model_name` (`str`), `split_id` (`str`). Higher `score` = more likely to treat. Unsupported pairs are **omitted** (never scored `0`). No duplicate `(disease_id, drug_id, model_name, split_id)`.
* **CLI:** `python -m src.eval.validate_predictions <files...> [--pool <path>] [--strict-pool]`

#### `M5` — Evaluation Metrics (`src/eval/metrics.py`, `src/test/test_metrics.py`)
* **Implemented Functions:** `rank_drugs`, `hits_at_k`, `harm_at_k`, `polarity_auroc`, `matched_pair_accuracy`, `expected_random_harm_at_k`, `make_degree_bins`, `bootstrap_ci`, `evaluate_predictions`.
* **Contract for `evaluate_predictions`:**
  * `preds_df`: Polars DataFrame containing `disease_id`, `drug_id`, `score`
  * `benefit_by_disease: dict[str, set[str]]`, `harm_by_disease: dict[str, set[str]]`
  * `drug_degrees: dict[str, int]` (from `train_subgraph/`)
  * `matched_pairs_by_disease: dict[str, list[tuple[str, str]]] | None`
  * Returns `coverage`, `normalized_recovery`, and `benchmark_score` (using chance fallbacks: `0.5` for AUROC/matched-pair, `len(H_d)/pool_size` for Harm@k, `1.0` for lift) with 95% bootstrap CIs.
* **Improvement needed:** Implement `src/eval/run.py` CLI and add breakdown support by harm tier (`1`, `2`, `3`), `therapeutic_areas`, and disease-degree terciles.

---

### 2.2 Planned Modules (Contracts to Lock Before Coding)

#### Proposed Shared Utility: `src/data/io.py` *(B & C to align)*
* **Purpose:** Single source of truth for loading `nodes.parquet`, `edges.parquet`, `harm_benefit_sets.parquet`, `splits_v1.parquet`, `matched_pairs_v1.parquet`, and parsing JSON `properties` strings.
* **Config:** Read base directory from `--data-dir` CLI flag or `CURE_DATA_DIR` environment variable (default `./data`). Zero hardcoded personal Drive paths.

#### `M4b` — Harm/Benefit Sets (`src/data/build_sets.py`, Owner: B)
* **Output schema (`data/harm_benefit_sets.parquet`):** `disease_id`, `drug_id`, `label` (`benefit|harm`), `tier` (`0|1|2|3`), `source_fields`.
* **Stats output:** `results/set_stats.csv`.

#### `M7` — Splits & Matched-Pair Probe (`src/data/build_splits.py`, `src/data/check_leakage.py`, Owner: B)
* **Outputs:**
  * `data/splits_v1.parquet`: `drug_id`, `split` (`train|cal|test`), `cluster_id`, `seed`.
  * `data/train_subgraph/{nodes,edges}.parquet`: identical to `drug_centric_subgraph/` except all `DRG-DIS` edges involving `cal` or `test` drugs are stripped.
  * `data/matched_pairs_v1.parquet`: `disease_id`, `benefit_drug_id`, `harm_drug_id`, `tier`, `degree_bin`, `match_basis`.
  * `results/leakage_report.json` & `results/split_stats.csv`.

#### `M6` — Trivial Baselines (`src/models/baselines.py`, Owner: C)
* **Sub-models:** `degree_prior` (drug degree in `train_subgraph/`), `network_proximity` (negated mean shortest path over `GEN-GEN`/`PWY-GEN` between `DRG-GEN` targets and `DIS-GEN` genes), `path_count` (2-hop `DRG->GEN<-DIS` + `DRG->PHE<-DIS` counts).
* **Outputs:** `results/preds/{degree,proximity,pathcount}.jsonl`, `results/baselines.csv` (computed via `M5`).

#### `M8` — PyKEEN KGE (`src/models/kge/train.py`, Owner: C)
* **Triples:** `(from, f"{label}:{relation}", to)` from `data/train_subgraph/edges.parquet`.
* **Model:** RotatE or ComplEx (dim `200`–`256`), early stopping on train-edge validation slice, seeds `42, 43, 44`.
* **Scoring:** Score `(drug, "DRG-DIS:INDICATION", disease)` for all `(eligible test disease, candidate test drug)` present in `train_subgraph/`. Omit isolated drugs.
* **Outputs:** `results/preds/kge_seed{42,43,44}.jsonl`, `results/kge_training_log.csv`.

#### `M9` — TxGNN Mapping & Inference (`src/models/txgnn/`, Owner: C, conditional on `M2a=GO`)
* **Outputs:** `data/id_map_primekg_optimuskg.csv`, `results/id_map_coverage.json`, `results/preds/txgnn.jsonl`, `docs/id_map_check.csv` (A).

#### `M10` & `M11` — LLM Serializer & Inference (`src/models/llm/`, Owner: D)
* **Modules:** `score_yes_no.py` (`M2b`), `serialize.py` & `prompts.py` (`M10`), `infer.py` (`M11`).
* **Regimes:** `Zero-shot`, `KG-Undirected`, `KG-Signed`, `KG-Shuffled` (never include queried `DRG-DIS` edge).
* **Outputs:** `results/preds/llm_{zeroshot,undirected,signed,shuffled}.jsonl`, `results/llm_raw/`, `results/llm_run_log.md`.

#### `M14` — Conformal Safety Layer (`src/safety/crc.py`, Owner: D)
* **Inputs:** Label-independent safety features (black-box/withdrawn flags, `DRG-PHE` overlap, opposing `DRG-GEN` polarity vs. train indicated drugs), `cal` rankings from `M12`'s top two systems.
* **Outputs:** `results/conformal_pareto.csv`, `results/conformal_groups.csv`, `tests/test_crc.py`.

---

## 3. Codebase Improvements Needed (Observed During Audit)

1. **Test directory mismatch:** Existing tests sit in `src/test/test_metrics.py`, whereas `project.md` references `tests/test_metrics.py`, `tests/test_serialize.py`, and `tests/test_crc.py`. Team should agree on one convention (either `tests/` at repo root or `src/test/`) and configure `pytest.ini` / `pyproject.toml`.
2. **Notebook-to-module migration:** `B/01_m1a_optimuskg_audit.ipynb` and `B/02_m4_subgraph_and_sets.ipynb` are Colab-only notebooks with hardcoded `/content/drive/...` paths. Convert core logic to parameterized CLI modules under `src/data/` so `M18` clean-clone reproduction works outside Colab.
3. **Missing `src/eval/run.py`:** `M5` unit tests pass, but the CLI entry point (`python -m src.eval.run`) and tier/area/degree breakdowns are not yet implemented.
4. **Missing validator unit tests in `src/test/`:** `validate_predictions.py` is tested inside `src/test/test_metrics.py` (`test_validator_pass_and_fail`), but `strict_pool=True` and duplicate-across-splits edge cases should also have explicit tests.
