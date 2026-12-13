# Task, Milestone & Dependency Tracker

Use this document to see **who owns what**, **what is already done**, **what blocks whom**, and **whether you can start a task right now**. Scope source of truth: [project.md](../../project.md) (plan v2, 2026-12-12).

> **Status legend:** `DONE` (merged on `develop` and verified) · `RUN_DONE` (code merged and executed once; final artifact still to commit/freeze) · `PARTIAL` (some deliverables committed) · `CODE_READY` (code + unit tests exist; real run waits on an upstream gate) · `READY` (prerequisites met, can start now) · `BLOCKED` (waiting on an upstream artifact/gate) · `NOT_STARTED` · `DROPPED`.

*Last synced with `develop` at commit `4bb6c6a` (2026-12-12). All feature branches (`Taimoor`, `feat/a-m1b-harm-taxonomy`, `feat/c-unblocked-hardening`, `plan/a-and-c-implementation`, `feat/c-m8-ablations-and-wiring`, `docs/c-dec010-signoff-and-pm-sync`) are merged into `develop`. `main` still holds only early Stage 1/2 files and is merged from `develop` at stage gates.*

---

## 1. Stage Gate Summary

| Gate | Required Artifacts | Current Status | Blocking Impact |
|---|---|---|---|
| **Gate 1** (Stage 1) | `kg_stats.json`, `schema_notes.md`, `harm_taxonomy.md`, `feasibility.md`, prediction schema + validator, `primer_notes.md` | **DONE** (all Gate 1 artifacts on `develop`; A/B/D can optionally append personal bullets to `primer_notes.md`) | None |
| **Gate 2** (Stage 2) | Frozen `harm_benefit_sets.parquet` v1, `validation_summary.md`, `splits_v1.parquet` + `train_subgraph/`, `matched_pairs_v1.parquet`, `leakage_report.json`, `run.py` CLI, `baselines.csv` | **B'S SIDE DONE 2026-12-13 (frozen v1, pending A's confirmation).** Sets v1 frozen (`DEC-009` = 2 on pharmacological targets, `DEC-014`); splits, `train_subgraph/`, `matched_pairs_v1`, `leakage_report.json` (6/6 pass), `run.py` and `results/baselines.csv` (real run, `M6` code) all built on it; hashes in `results/gate2_manifest.json`. Still open and **not B's to close:** A's `M4c` (`validation_summary.md`; only an AI-provisional draft exists), A's `DEC-006` review and `DEC-013` ack, and the team decision `DEC-015` (`KG-Signed` label restatement) | Blocks **all final Stage 3 runs** (`M6`, `M8`, `M9`, `M11`) |
| **Gate 3** (Stage 3) | All validated JSONLs in `results/preds/` (`degree`, `proximity`, `pathcount`, `kge_{undirected,typed,harm_aware}_seed*`, `txgnn`, `llm_{zeroshot,undirected,signed,shuffled,randomtext}`) | **CODE READY; RUNS BLOCKED ON GATE 2** | Blocks Stage 4 |
| **Gate 4** (Stage 4) | `master_table*.csv`, `rq_summary.md`, `case_studies.md`, `conformal_pareto.csv` (+ `conformal_groups.csv` if the stretch experiment runs) | **CRC CORE READY; ANALYSIS PENDING GATE 3** | Blocks Stage 5 |

**Who is blocking Gate 2 right now:**
* **A, `M4c` (clinical validation of the benefit/harm sets).** B froze sets v1 on 2026-12-13 using the AI-provisional draft as evidence (the documented fallback), so A's result can no longer change the frozen files; it confirms `DEC-009` = 2 and decides whether Tier 3 is promoted. A has pushed no `docs/validation_*` file. On 2026-12-13 B added **AI-provisional** drafts (`docs/validation_sheet_ai_provisional.csv`, 120 rows, and `docs/validation_summary_ai_provisional.md`) so A can confirm or overturn verdicts instead of starting from blank; they are not clinical validation. The Drive copy of the sample was not on B's machine, so the sheet was regenerated (rows may differ from A's Drive sheet; align by `disease_id` + `drug_id`).
* **A, confirm `DEC-006` (matched-pair grouping).** B built the Tier 1 pairs with degree as the hard rule and a shared target preferred (no ATC file); A's 30-pair review (`data/matched_pairs_review_for_A.csv`) confirms or changes it. An AI-provisional pass is in `docs/matched_pairs_review_ai_provisional.csv` (11 ok / 6 bad / 13 unsure; the bad pairs are doubtful benefit labels, not matching errors). Not blocking `M6`/`M8`; blocks the `M11` matched-pair probe being called final.
* *Not blocking yet, but also open for A:* `M9` ID check (`docs/id_map_check.csv`, 0 of 50 `verdict` cells filled by A; `docs/id_map_check_provisional.csv` covers 50/50 non-clinical ontology/name checks with 0 `wrong` and 8 `ambiguous` flagged, and A's CSV overrides it row-by-row) and the `M10` `KG-Signed` sign-off. B ran the quantitative leakage check on 2026-12-13 (`src/data/check_phenotype_path_leak.py`, `results/phenotype_path_leak.json`): a `DRG-PHE:CONTRAINDICATION` path shows for 11.5% of Tier 1 test pairs and 1.0% of benefit pairs, so `KG-Signed` can restate the label (`DEC-015` proposed). A still needs to sign off the rendered examples.
* **B, `M7`**: splits, `train_subgraph/` and the leakage report are DONE (all checks pass); matched pairs are built for Tier 1 (`DEC-006`, A confirms). `DEC-013` (stripping held-out `DRG-PHE:INDICATION`/`OFF_LABEL_USE` and `DRG-BPO:INDICATION`) is signed off by C & patched in `build_splits.py`/`check_leakage.py`, B re-ran `M7` twice on 2026-12-13 (after `DEC-013` and after `DEC-014`: splits unchanged, same fingerprint, 0 leaking edges, Tier 1 pairs byte-identical). Gate 2 is frozen; A's ack of `DEC-013` is a sign-off, not a blocker.

**What did NOT need to wait for A:** the splits use drugs only, not labels, so they did not change when sets v1 froze (checked: identical fingerprint after `DEC-014`). A's `M4c` result only fixes the Tier 2 cutoff and whether Tier 3 is promoted. (Measured: Tier 3 has only 11 eligible `test` diseases, 4 with >= 3 each, so it stays appendix-only.)

---

## 2. Full Module Tracker (`M0`–`M18`)

| ID | Module | Owner | Reviewer | Prerequisites | Status / Progress | Can owner start now? |
|---|---|---|---|---|---|---|
| **M0** | Repo, compute, primers, `environment.md`, `requirements.txt`, `primer_notes.md` | B (repo), C (compute), All | All | None | `DONE` (`README.md`, `environment.md`, `requirements.txt`, `decisions.md`, `docs/primer_notes.md` present; `.venv` has `requests` + PyKEEN) | Completed (A/B/D may append optional personal bullets) |
| **M1a** | OptimusKG v3.2 audit | B | A | M0 | `DONE` (`B/01_...ipynb`, `results/kg_stats.json`, `docs/schema_notes.md`) | Completed |
| **M1b** | Harm taxonomy v0 | A | B | M1a | `DONE` (`docs/harm_taxonomy.md`, `src/data/taxonomy.py`, tests) | Completed |
| **M2a** | TxGNN feasibility | C | Team | M0 | `DONE` (**CONDITIONAL GO** via `TxGNNExplorer_v2.zip` logits) | Completed |
| **M2b** | Qwen3-8B feasibility | D | Team | M0 | `DONE` (**GO**, throughput in `results/m2b_qwen3_feasibility.json`) | Completed |
| **M3** | Prediction schema + validator | C | B | M0 | `DONE` (+ `test_validate_predictions.py`) | Completed |
| **M4a** | Drug-centric subgraph | B | — | M1a | `DONE` (parquets on B's Drive; `results/subgraph_stats.json`) | Optional: export as `src/data/build_subgraph.py` |
| **M4b** | Benefit/harm sets | B | A | M4a, M1b | `FROZEN_V1` (`src/data/build_sets.py` with `DEC-014`, `results/set_stats.csv`, `results/tier2_target_audit.json` (before) and `results/tier2_target_audit_post_dec014.json` (after), `test_build_sets.py`, `DEC-007..009`, `DEC-014`; Tier 2 `35,283`, Tier 3 `936`; the `B/03` notebook is the first run and embeds pre-`DEC-014` code) | Upload the new `harm_benefit_sets.parquet` to Drive `m4b/`; verify copies with `python -m src.data.gate2_manifest --verify results/gate2_manifest.json` |
| **M4c** | Clinical validation | A | B | M4b outputs (`validation_sample_for_A.csv`: 50 Tier 3, 20 Tier 1, 20 benefit, 30 Tier 2 stratified by shared-target count; on the shared Drive) | `AI_PROVISIONAL` (`src/data/review_summary.py` CLI + tests ready; AI draft in `docs/validation_sheet_ai_provisional.csv` + `docs/validation_summary_ai_provisional.md`, not A's; after `DEC-014` it shows Tier 2 precision 82% (14/17 decided) on the 23 surviving sample pairs) | **A: confirm or overturn** (no longer changes the frozen files; keep the real source for each verdict; run `review_summary.py`) |
| **M5** | Metrics suite + CLI | B | C | M3 | `DONE` (`metrics.py`, `run.py` CLI with `--harm-tiers` and `--breakdown area degree`, `test_metrics.py`, `test_eval_run.py`) | Completed (needs `splits_v1.parquet` from `M7` to run for real) |
| **M6** | Trivial baselines (S1) | C | B | M3, M4a; M7 for final run | `RUN_DONE` (`baselines.py`, `target_loader.py`; B ran it on frozen v1 on 2026-12-13: `results/baselines.csv`, 108 rows, tiers 1-3, 3 baselines; the three `*.jsonl` prediction files (30-52 MB each, not committed) are written by the command in `docs/pm/architecture_and_modules.md`) | C: re-run to put `degree`/`proximity`/`pathcount` JSONL in `results/preds/` for Gate 3 and share on Drive |
| **M7** | Analogue-aware splits + matched pairs | B | A | M4b; `DEC-006`; `DEC-010` (done: `PARENT` drugs share a split) | `DONE` (A's review pending: splits, `train_subgraph/`, `results/leakage_report.json` and Tier 1 matched pairs done: 1,556 pairs, 85.2% coverage, `results/matched_pairs_stats.json`; optional Tier 2 pairs `data/matched_pairs_tier2_v1.parquet`: 5,261 pairs, 107 harm drugs, `results/matched_pairs_tier2_stats.json`; `build_splits.py`, `check_leakage.py`, `build_matched_pairs.py`, `DEC-012`, `DEC-006`) | **A: confirm `DEC-006` and ack `DEC-013`** (AI draft in `docs/matched_pairs_review_ai_provisional.csv`). B: upload `data/` files listed in `results/gate2_manifest.json` to Drive |
| **M8** | KGE polarity ablation (S3, DL core) | C | D | Gate 2 (final runs); `DEC-010` | `CODE_READY` (`kge/train.py --ablation-mode {blind,undirected,typed,harm_aware}`, hard negatives, `--drop-*-drg-drg`, `log_utils.py`, per-mode & CPU smoke tests passing) | **BLOCKED on Gate 2 + GPU confirmation** |
| **M9** | TxGNN mapping + export (S2) | C (A checks) | A | M2a (GO), Gate 2 | `PARTIAL` (`build_id_map.py`, `infer.py` coverage + review-override filtering wired, `sample_id_map.py`, `docs/id_map_check_provisional.csv` 50/50 audited, `docs/id_map_check.csv` preserved blank for A's override) | **A: OPTIONAL OVERRIDE** (`docs/id_map_check.csv` overrides provisional row-by-row); final JSONL after Gate 2 |
| **M10** | KG-context serializer | D | A, C | M4b, M7 | `CODE_READY` (`serialize.py` w/ `DEC-010` + CLI, `prompts.py` 5 regimes, `results/prompt_examples.md`, CPU tests passing; B's `check_phenotype_path_leak.py` shows a label-restating path on 11.5% of Tier 1 test pairs) | Decide `DEC-015` (mask exact-name phenotype paths and report with/without); regenerate `results/prompt_examples.md` on real `train_subgraph/`; A signs off `KG-Signed` |
| **M11** | LLM inference (S4–S5, 5 regimes) | D | B | M2b, M10, Gate 2 | `CODE_READY` (`run_inference.py` w/ stratified sampler, `--data-dir`, `validate_file()`, CLI tests, `results/llm_run_log.md`) | Runs on GPU after Gate 2 + user OK (optional `d1-2B` / `Nanbeige` bonus deferred) |
| **M12** | Master audit table + RQ summary | B | All | Gate 3, `M5` CLI | `NOT_STARTED` | BLOCKED |
| **M13** | Failure diagnostics + case studies | A (B supports) | D | M12 | `TOOL_READY` (`src/eval/failure_analysis.py` Tier 1 extractor + tests ready; clinical `case_studies.md` waits on `M12` + A) | BLOCKED (`M12` predictions) |
| **M14** | Conformal safety filter | D | C | Gate 2 (`cal`), M12 | `CODE_READY` (`crc.py` w/ `DEFAULT_GENERIC_PHENOTYPES`, multi-file/split CLI, `--data-dir`, `run_mondrian_crc()` + `conformal_groups.csv`, CPU tests passing) | Runs on `cal` -> `test` outputs after `M12` |
| **M15** | CellGemma probe | — | — | — | **`DROPPED`** (scope cohesion) | — |
| **M16** | Figures + tables | B, A | All | Gate 4 | `NOT_STARTED` | BLOCKED (Fig 1 sketch can start early) |
| **M17** | Paper drafting | All (D edits) | All | M16 for results; M1/M4 for methods | `NOT_STARTED` | **PARTIAL** (Sec 1–4 methods can start after Gate 2) |
| **M18** | Verification, clean-clone repro, `v1.0` | B (all) | All | M17 | `NOT_STARTED` | BLOCKED |

---

## 3. GPU-Intensive Tasks (Must Ask User Before Executing)

Build and unit-test on CPU/synthetic fixtures first, then **ask the user** whether to run locally or hand off to a teammate's GPU / Colab:

| Module | Owner | GPU task | Notes |
|---|---|---|---|
| **M8** | C | PyKEEN KGE: `undirected`, `typed`, `harm_aware` × seeds 42/43/44 (+ optional `blind`) | Up to 9–12 runs; see fallback in `progress_and_risk_log.md` |
| **M9** | C | TxGNN test-pool inference from `full_graph_split1_eval.pkl` | Mostly CPU/RAM (3.6 GB pickle) |
| **M11** | D | Qwen3-8B, **5 regimes** (`zeroshot`, `undirected`, `signed`, `shuffled`, `randomtext`) | ~27 min/regime for a 2K-query probe on the RTX 3050 |
| *Bonus* | D | `d1-2B` (own `P(yes)` scorer) / `Nanbeige4.3-3B` (thinking off) on the matched-pair probe | Time-box ~2 h each; drop if not runnable on 6 GB |

---

## 4. "What Should I Do Right Now?" Cheat-Sheet

* **Person A:** (1) `M4c`: review `docs/validation_sheet_ai_provisional.csv` (AI draft; keep or change each `verdict`, replace `source` with where you checked) or fill `validation_sample_for_A.csv` from Drive, then save as `docs/validation_sheet.csv` (run `python -m src.data.review_summary --m4c-csv ... --out-md docs/validation_summary.md` or summarize manually). (2) `M7`: confirm or change `verdict` (`ok` / `bad` / `unsure`) in `docs/matched_pairs_review_ai_provisional.csv` (AI draft of `data/matched_pairs_review_for_A.csv`, 30 pairs) to confirm `DEC-006`. (3) `M9` *(override ready)*: review the `8` `ambiguous` rows flagged in `docs/id_map_check_provisional.csv` and fill any desired overrides in `docs/id_map_check.csv` (which supersedes provisional rows automatically). (4) Later: sign off regenerated `KG-Signed` examples (`M10`) and write `docs/case_studies.md` (`M13`, assisted by `src/eval/failure_analysis.py`).
* **Person B:** (1) **Gate 2 is frozen (2026-12-13).** Upload the files in `results/gate2_manifest.json` to the shared Drive (`harm_benefit_sets.parquet` replaces the first run in `m4b/`; `splits_v1.parquet` is unchanged; the new `train_subgraph/` and `matched_pairs_v1.parquet` replace the `DEC-013`-era copies only if not already replaced; `matched_pairs_tier2_v1.parquet` is optional) and tell C and D to run `python -m src.data.gate2_manifest --data-dir <their data folder> --verify results/gate2_manifest.json`. (2) Settle `DEC-015` with C and D. (`DEC-009` and `DEC-014` are done.) (3) Lower priority: export notebooks to `src/data/` scripts (see backlog: the `B/03` notebook embeds a copy of `src/data/*.py`). *(Done: `set_stats.csv` committed, Drive folder shared with the team, `M5` CLI.)*
* **Person C:** (0) Gate 2 data is frozen (get it from B, then run the `gate2_manifest --verify` command): B already ran `M6` on it (`results/baselines.csv`); re-run `M6` to write `results/preds/{degree,proximity,pathcount}.jsonl` for Gate 3, smoke-test `M8` on `train_subgraph/`, and weigh in on `DEC-015`. (1) `M6`/`M8`/`M9` code, `DEC-010` inventory & sign-off, `M5` review, and `docs/primer_notes.md` (Gate 1) are complete (`78/78` tests passing on `develop`). (2) Optional unblocked prep while Gate 2 closes: align with B on `src/data/io.py` or `check_leakage.py` (`M7`), or review D's `M10`/`M14` PRs. (3) Execution waits on Gate 2 (`M7` splits, `M4c`, `M9` A-check) + GPU confirmation.
* **Person D:** Code & CPU tests complete (`M10` 5-regime serializer w/ `DEC-010`, `M11` CLI w/ stratified sampler + schema check, `M14` global + Mondrian CRC CLI). Waiting on Gate 2 + A's `KG-Signed` sign-off before GPU `M11` runs (bonus `d1-2B` / `Nanbeige` probes only if time remains).
