# Monitoring, Stage-Gate Checklists, Risks & Improvement Backlog

## 1. Active Blockers & Critical Path
| Blocker | Impacted Modules | Owner Responsible | Resolution Needed |
|---|---|---|---|
| **Missing `docs/harm_taxonomy.md` (`M1b`)** | `M4b` -> `M4c` -> `M7` -> all Stage 3 final runs | **Person A** | Define v3.2 Tier 3 rule (since `ADVERSE_DRUG_REACTION` has 0 LCC edges), `OFF_LABEL_USE` (`phase=null`) rule, and `339` `relation_conflict` handling. |
| **No `atc` property on `DRG` nodes** | `M7` matched-pair probe | **Person A & B** | Supply external WHO ATC mapping or agree on target/scaffold matching fallback in `docs/decisions.md`. |
| **TxGNN feasibility unknown (`M2a`)** | `M9` (System S2) | **Person C** | Complete 2h time-box test and commit `docs/feasibility.md` with **GO / NO-GO** verdict. |
| **Qwen3-8B throughput unknown (`M2b`)** | `M11` (Systems S4/S5) | **Person D** | Complete 3h time-box test and commit `src/models/llm/score_yes_no.py` + `docs/feasibility.md`. |
| **Subgraph parquets live only on B's Colab Drive** | `M6`, `M7`, `M8`, `M10` | **Person B** | Share Drive access or commit reproducible `src/data/build_subgraph.py` + `src/data/io.py`. |

---

## 2. Stage-Gate Checklists

### Gate 1 (End of Stage 1)
- [x] `results/kg_stats.json` & `docs/schema_notes.md` committed (`M1a`, B)
- [x] `docs/prediction_schema.md` & `src/eval/validate_predictions.py` committed (`M3`, C)
- [x] `docs/harm_taxonomy.md` & `src/data/taxonomy.py` committed on PR #2 (`M1b`, A)
- [x] `environment.md`, `requirements.txt` committed on `Taimoor` (`M0`, Taimoor) — `docs/primer_notes.md` still pending
- [x] `docs/feasibility.md` completed on `Taimoor` with TxGNN **CONDITIONAL GO** (`M2a`) and Qwen3-8B **GO** (`M2b`) — awaiting PR merge to `main`

### Gate 2 (End of Stage 2 — Benchmark v1 Freeze)
- [x] Subgraph built & stats committed (`M4a`, B)
- [x] Core metrics & tests committed (`M5`, B)
- [ ] `src/eval/run.py` CLI + tier/area/degree breakdowns committed (`M5`, B)
- [ ] `data/harm_benefit_sets.parquet` & `results/set_stats.csv` frozen (`M4b`, B)
- [ ] `docs/validation_sheet.csv` & `docs/validation_summary.md` signed off (`M4c`, A)
- [ ] `data/splits_v1.parquet`, `data/train_subgraph/`, `data/matched_pairs_v1.parquet`, `results/leakage_report.json` frozen (`M7`, B+A)
- [ ] `results/baselines.csv` & baseline JSONLs validated (`M6`, C)

### Gate 3 (End of Stage 3 — Predictions Frozen)
- [ ] `results/preds/{degree,proximity,pathcount}.jsonl` validated (`M6`, C)
- [ ] `results/preds/kge_seed{42,43,44}.jsonl` & `kge_training_log.csv` validated (`M8`, C)
- [ ] `results/preds/txgnn.jsonl` & `docs/id_map_check.csv` validated, or S2 formally dropped (`M9`, C+A)
- [ ] `results/preds/llm_{zeroshot,undirected,signed,shuffled}.jsonl` & `results/prompt_examples.md` validated (`M10`–`M11`, D+A)

### Gate 4 (End of Stage 4 — Analysis & Fix Complete)
- [ ] `results/master_table.csv`, `master_table_by_tier.csv`, `rq_summary.md` (`M12`, B)
- [ ] `results/failure_examples.csv`, `stratified_results.csv`, `docs/case_studies.md` (`M13`, A+B)
- [ ] `src/safety/crc.py`, `conformal_pareto.csv`, `conformal_groups.csv`, `tests/test_crc.py` (`M14`, D)

---

## 3. Code & Process Improvement Backlog

| Area | Current Gap Observed | Recommended Improvement | Owner |
|---|---|---|---|
| **Notebook portability** | `B/01_m1a_optimuskg_audit.ipynb` & `B/02_m4_subgraph_and_sets.ipynb` use Colab Drive paths & `!pip install` | Extract into `src/data/audit.py`, `src/data/build_subgraph.py`, and shared `src/data/io.py` with `--data-dir` | B |
| **Test folder consistency** | `src/test/` is used across `main`, PR #2, and `Taimoor`, whereas `project.md` mentions `tests/` | Keep `src/test/` as the single canonical test root and document it | B / C |
| **Validator coverage** | `validate_predictions.py` has only 2 assertions inside `test_metrics.py` | Add `src/test/test_validate_predictions.py` covering `--strict-pool`, `bool`, `Inf`, missing keys | C |
| **Evaluation CLI** | `src/eval/metrics.py` lacks `src/eval/run.py` CLI and tier/area/degree-tercile stratification | Implement `src/eval/run.py` so C, D, and B can evaluate any `.jsonl` with one command | B |
| **Target loading (`M6`/`M8`/`M9`/`M11`)** | Runners on `Taimoor` accept `.txt` `--diseases`/`--pool`, while `M4b`/`M7` output `.parquet` | Add `src/data/target_loader.py` supporting both `.txt` and `splits_v1.parquet` + `harm_benefit_sets.parquet` | C |
| **KGE logging & guard (`M8`)** | `src/models/kge/train.py` prints JSON to stdout without saving `kge_training_log.csv`, loss curves, or asserting zero test `DRG-DIS` leakage | Add `src/models/kge/log_utils.py`, pre-training leakage assertion, and CPU smoke test | C |
| **CRC CLI & phenotype alignment (`M14`)** | `src/safety/crc.py` lacks a `main()` CLI, group-calibration CSV export (`conformal_groups.csv`), and defaults `generic_phenotypes=None` | Wire CLI + Mondrian group experiment and default to `DEFAULT_GENERIC_PHENOTYPES` from `src/data/taxonomy.py` | D |
| **JSON property parser duplication** | `_parse_props` is duplicated in `serialize.py` and `crc.py` alongside `parse_properties` in `taxonomy.py` | Unify on `src.data.taxonomy.parse_properties` after PR #2 + `Taimoor` merge | D / A |
| **`.gitignore` safety** | Original `.gitignore` lacked `data/`, `*.parquet`, checkpoint patterns | Harmonized across PR #3 (`plan/a-and-c-implementation`) and `Taimoor` (`*.gguf`, `*.zip`) | B / C |

---

## 4. Fallback Triggers (from `project.md` 5.3)
* **TxGNN fails 2h time-box (`M2a`):** Drop S2 (`M9`); audit proceeds with S1, S3, S4, S5.
* **Tier 3 clinical precision `< 60%` (`M4c`):** Tighten phenotype exclusions/thresholds and re-sample 25 pairs; if still `< 60%`, move Tier 3 to exploratory appendix and report Tier 1 (+ Tier 2) as headline.
* **Tight LLM GPU budget (`M11`):** Run only the matched-pair probe (`~500–1,000` pairs) across all 4 regimes (`< 45 min` in 4-bit).
* **Time runs short in Stage 4:** Cut `M15` (CellGemma) first, then Tier 3 & group-wise CRC (`M14` step 6); `M4`–`M13` + global CRC remain self-contained.
