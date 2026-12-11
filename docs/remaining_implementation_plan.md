# Remaining Implementation & Integration Plan (Post-`Taimoor` Audit)

**Context:** This plan reflects the full codebase state across `main` (`5a90d8f`), PR #2 (`feat/a-m1b-harm-taxonomy`), PR #3 (`plan/a-and-c-implementation`), and branch `Taimoor` (`56811c7`).

---

## 1. Recommended Merge & Integration Order

To integrate everyone's work into `main` cleanly with minimal conflict:

1. **Merge PR #2 (`feat/a-m1b-harm-taxonomy` -> `main`):**
   - Adds `docs/harm_taxonomy.md`, `src/data/taxonomy.py`, `src/test/test_taxonomy.py`.
   - Zero file overlap with `Taimoor` or PR #3.
   - **Critical effect:** Unblocks **Person B** to implement `M4b` (`harm_benefit_sets.parquet`) and `M7` (`splits_v1.parquet`, `train_subgraph/`, `matched_pairs_v1.parquet`).
2. **Open & Merge PR for `Taimoor` (`56811c7` -> `main`):**
   - Adds `environment.md`, `requirements.txt`, `docs/feasibility.md`, `results/m2a_txgnn_feasibility.json`, `results/m2b_qwen3_feasibility.json`, `results/id_map_coverage.json`, `data/id_map_primekg_optimuskg.csv`, `src/models/{baselines.py,kge/,txgnn/,llm/}`, `src/safety/crc.py`, and 7 test files.
   - Note: `Taimoor` touches `.gitignore` (adding `*.gguf` and `*.zip`).
3. **Merge PR #3 (`plan/a-and-c-implementation` -> `main`):**
   - Adds `docs/pm/*`, `docs/decisions.md`, `docs/implementation_plan_a_and_c.md`, `docs/remaining_implementation_plan.md`, and `.gitignore` updates (`*.gguf` and `*.zip` aligned with `Taimoor`).
4. **Merge `feat/c-unblocked-hardening` -> `main`:**
   - Adds non-conflicting Person C utilities & tests (`src/data/target_loader.py`, `src/models/kge/log_utils.py`, `src/models/txgnn/sample_id_map.py`, `src/test/test_validate_predictions.py`, and unit tests).

After step 4, run `python -m pytest src/test/` in `.venv` (`environment.md`) to verify all unit tests pass together.

---

## 2. What Remains for Person C (and Can Be Done Now vs. Blocked)

### Already Done on `main` & `Taimoor`
- `M0`: `environment.md` (RTX 3050 6GB, Python 3.10.11, Ollama 0.32.0), `requirements.txt`.
- `M2a`: `src/models/txgnn/check_feasibility.py`, `docs/feasibility.md`, `results/m2a_txgnn_feasibility.json` (`TxGNNExplorer_v2.zip` = **CONDITIONAL GO**, `327/396 = 82.58%` eligible diseases mapped).
- `M3`: `docs/prediction_schema.md`, `src/eval/validate_predictions.py`.
- `M6` code: `src/models/baselines.py`, `src/test/test_baselines.py`.
- `M8` code: `src/models/kge/train.py`, `src/test/test_kge.py`.
- `M9` map & export code: `src/models/txgnn/build_id_map.py`, `src/models/txgnn/infer.py`, `data/id_map_primekg_optimuskg.csv` (`22,685` rows).

### Remaining Unblocked Person C Gaps (Implement on `feat/c-unblocked-hardening` + Post-Merge Wiring)
1. **`M3` (`src/test/test_validate_predictions.py`):** Expand tests for `--strict-pool`, `bool` score rejection, `Inf`, empty files, missing keys, and distinct `split_id` uniqueness.
2. **`M6` / `M8` / `M9` Gate-2 Target Loader (`src/data/target_loader.py`):** Current runners accept only `.txt` `--diseases`/`--pool` files. Add a loader extracting eligible diseases & candidate pool from `data/splits_v1.parquet` + `data/harm_benefit_sets.parquet` (plus `.txt` fallback) and add `assert_no_drg_dis_leakage()` before training/scoring.
3. **`M6` Evaluation Hook (`baselines.py` + `results/baselines.csv`):** Wire `evaluate_predictions()` from `src/eval/metrics.py` (or B's `src/eval/run.py`) to export `results/baselines.csv` and test isolated-drug omission & 0-gene diseases in `test_baselines.py`.
4. **`M8` Logging & Leakage Guard (`src/models/kge/log_utils.py` + post-merge `train.py` hook):** Add `results/kge_training_log.csv` + per-epoch loss curve export (`result.losses`), pre-training leakage assertion, and a synthetic CPU smoke test (`dim=8, epochs=2`) in `test_kge.py`.
5. **`M9` Spot-Check Sampler & Test-Pool Coverage (`src/models/txgnn/sample_id_map.py`):** Add a deterministic stratified 50-row sampler from `data/id_map_primekg_optimuskg.csv` for Person A's `docs/id_map_check.csv` review, validate 1-to-1 `optimuskg_id` uniqueness, and add `--out-coverage` JSON output to `infer.py`.

### Blocked Person C Work (Wait for Gate 2 / GPU Approval)
- **Final `M6` runs** (`results/preds/{degree,proximity,pathcount}.jsonl`, `results/baselines.csv`): Wait for Gate 2 (`M4b` + `M7` `train_subgraph/`).
- **Final `M8` GPU training** (`kge_seed{42,43,44}.jsonl`): Wait for Gate 2 (`train_subgraph/`) + **user GPU approval** (RTX 3050 or Colab).
- **Final `M9` export** (`results/preds/txgnn.jsonl`): Wait for Gate 2 + A's 50-row spot check + `full_graph_split1_eval.pkl` (`TxGNNExplorer_v2.zip`).
- **`M15` (Optional CellGemma probe):** Wait for `M12` + `M13` failure pairs + cloud GPU (`8B BF16` > 6 GB RTX 3050).

---

## 3. What Remains for Person D

### Already Done on `Taimoor`
- `M2b`: **100% DONE** (`download_hf_gguf.py`, `score_yes_no.py`, `test_score_yes_no.py`, `results/m2b_qwen3_feasibility.json`, `docs/feasibility.md` — `73.38 queries/min` on RTX 3050).
- `M10`: **~90% DONE** (`prompts.py`, `serialize.py`, `test_serialize.py`).
- `M11` runner: **~90% DONE** (`run_inference.py`, `test_phase3_runners.py` — resume-safe chunking + M3 JSONL export).
- `M14` core: **~85% DONE** (`src/safety/crc.py`, `test_crc.py` — `LabelIndependentSafetyScorer`, finite-sample CRC selection, synthetic 200-split guarantee verified).

### Remaining Unblocked Person D Gaps
1. **`M10` (`results/prompt_examples.md` + token-budget test):** Generate 5 full examples per regime (`zeroshot`, `undirected`, `signed`, `shuffled`) for A's clinical readability/non-leakage sign-off, and add an explicit token-count check against `num_ctx=2048` in `test_serialize.py`. Also deduplicate `_parse_props` with `src/data/taxonomy.py`.
2. **`M11` Stratified Disease Sampler & Run Logger (`run_inference.py`):** Add a helper to sample `100–200` eligible test diseases stratified by `therapeutic_areas` (for Step 2 after the matched-pair probe), automatically write `results/llm_run_log.md` (model tag, quantisation, hardware, wall time), and verify identical `(disease, drug)` coverage + `validate_predictions.py` across all 4 regimes.
3. **`M14` CRC CLI, Group Calibration & v3.2 Alignment (`src/safety/crc.py`):**
   - Add a CLI `main()` to `crc.py` that reads `M12`'s top two systems (`cal` + `test`), writes `results/conformal_pareto.csv`, and implements the 3-level **group experiment** (`global`, coarse `therapeutic_areas`, fine/rare groups with cell size `n`) outputting `results/conformal_groups.csv`.
   - Pass `DEFAULT_GENERIC_PHENOTYPES` from `src/data/taxonomy.py` by default into `LabelIndependentSafetyScorer` (currently defaults to `None` / empty set) and report Tier 1 (clean) separately from Tier 3 (partly circular).

### Blocked Person D Work (Wait for Gate 2 / `M12` / GPU Approval)
- **Final `M11` GPU inference** (`llm_{zeroshot,undirected,signed,shuffled}.jsonl`, `results/llm_raw/`): Wait for Gate 2 (`matched_pairs_v1.parquet`, `train_subgraph/`) + **user GPU approval** (`~27 min/regime` for 2K probe, `~2.3 h/regime` for 10K sample on RTX 3050).
- **Final `M14` calibration runs** (`conformal_pareto.csv`, `conformal_groups.csv`): Wait for `M12` (`master_table.csv`).
- **`M17` & `M18`:** Paper Sec 4 (S4–S5), Sec 5.2, Sec 5.4, co-lead Sec 6, full-paper voice edit.

---

## 4. What Remains for Person B & Person A (Critical Path Summary)
- **Person A (Unblocked NOW):** Merge PR #2 (`M1b`), run `M9` 50-row ID-map spot check into `docs/id_map_check.csv` (using `Taimoor`'s `data/id_map_primekg_optimuskg.csv`), and finalize ATC / target-fallback decision (`DEC-006`).
- **Person B (Unblocked once PR #2 merges):** Refactor `B/*.ipynb` into `src/data/io.py` / `build_subgraph.py`, implement `M4b` (`harm_benefit_sets.parquet`, `results/set_stats.csv`), finish `M5` `src/eval/run.py` CLI, and implement `M7` (`splits_v1.parquet`, `train_subgraph/`, `matched_pairs_v1.parquet`, `check_leakage.py`).
- **Stage 4–5 (After Gate 3):** B runs `M12` (`master_table.csv`, `rq_summary.md`); A+B run `M13` (`docs/case_studies.md`); B+A build `M16` figures; all draft & verify `M17`–`M18`.
