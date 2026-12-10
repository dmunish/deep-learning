# AI Agent & Developer Guidelines (Coding, Modularity, and Metric Integrity)

All human contributors and AI coding agents working in this repository must follow these rules.

---

## 1. Metric & Reporting Integrity (Non-Negotiable)
1. **Zero hardcoded or assumed real metrics:** Never hardcode, extrapolate, estimate, or invent metric values (AUROC, Hits@10, Harm@10, coverage %, precision, runtime) in documentation, commit messages, plots, or code.
2. **Programmatic generation only:** Tables and plots feeding reports or `paper/` must read directly from `results/*.csv` or `results/*.json` produced by committed scripts.
3. **State exact scope:** Whenever reporting a number, specify:
   - The exact Harm Tier (`Tier 1`, `Tier 2`, or `Tier 3` — flag Tier 3 circularity if applicable).
   - Whether it is `Normalized Recovery` (covered diseases only) or `Benchmark Score` (all eligible diseases with chance fallback).
   - Whether any subset/sample was used (e.g., matched-pair probe vs. full test pool, TxGNN PrimeKG pretraining caveat).
4. **Never relax assertions or fabricate passes:** Unit tests (e.g., `test_metrics.py`, `test_crc.py`) may use deterministic synthetic fixtures, clearly labeled as synthetic. Real benchmark checks must run end-to-end without mocked metric outputs.

---

## 2. Modular Code & Anti-Duplication Rules
1. **No production logic trapped in notebooks:** Exploratory notebooks (like `B/*.ipynb`) should be refactored into importable, CLI-capable modules under `src/`.
2. **Single source of truth for shared components:**
   - **Evaluation:** Always call `src/eval/metrics.py` (`evaluate_predictions`). Never write duplicate AUROC, Hits@10, Harm@k, or bootstrap functions inside model scripts.
   - **Validation:** Always validate `.jsonl` outputs using `src/eval/validate_predictions.py` before committing.
   - **Data Loading:** Share `src/data/io.py` for Parquet loading and `properties` JSON parsing. Do not hardcode Colab Drive paths (`/content/drive/...`) or local Windows/Linux paths; accept `--data-dir` / env var `CURE_DATA_DIR`.
3. **Small, focused functions:** Keep functions single-purpose with shallow nesting, explicit type annotations, and early returns. Parameterize variants (e.g., LLM regimes or baseline scorers) via configs/mappings instead of copy-pasted branches.
4. **Reproducibility:** Pin random seeds (`42` global; `42, 43, 44` for KGE), log `split_id` and hyperparameters, and ensure scripts produce deterministic outputs given the same inputs.

---

## 3. Data Leakage Prevention Rules
1. **Never expose `cal` or `test` `DRG-DIS` edges** in `train_subgraph/`, baseline adjacency/path computations (`M6`), KGE triples (`M8`), or LLM context retrieval (`M10`).
2. **Never include the queried `(drug, disease)` `CONTRAINDICATION` edge** in any model input, LLM prompt, or conformal safety score (`M14`).
3. **Omit unsupported pairs:** Per `docs/prediction_schema.md`, if a system cannot score a `(disease_id, drug_id)` pair (missing ID map, isolated node), omit the row—never impute `0.0`.

---

## 4. Documentation, Comments & Code Review Standards
1. **Docstrings & comments:** Give every new public class and function a concise docstring describing inputs, outputs, and invariants. Use inline comments to explain *why* (e.g., why `relation_conflict` must be checked inside JSON properties, or why chance fallback is `0.5`), not *what* the syntax does.
2. **Track technical debt explicitly:** If a script has a known limitation or temporary heuristic, add `# TODO(<owner>, <module>): <reason>` and mirror it in `docs/pm/progress_and_risk_log.md`.
3. **Decision logging:** Any threshold, cutoff, or deviation from `project.md` must be recorded in `docs/decisions.md` with rationale and owner.
4. **Pre-commit check:**
   - Run `pytest` and verify all tests pass without skipped/relaxed assertions.
   - Verify `.gitignore` covers any newly created data/checkpoint directories before staging files.
