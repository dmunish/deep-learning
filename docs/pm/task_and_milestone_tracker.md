# Task, Milestone & Dependency Tracker

Use this document to see **who owns what**, **what teammates have already completed**, **what is blocking whom**, and **whether you can start a task right now**.

> **Status Legend:** `DONE` (committed & verified on `main`) · `PARTIAL` (some deliverables committed) · `IN_PROGRESS` (active branch) · `READY` (prerequisites met, can start now) · `SCAFFOLD_ONLY` (code/prep can start now, final run blocked) · `BLOCKED` (waiting on upstream artifact/gate)

---

## 1. Stage Gate Summary

| Gate | Required Artifacts | Current Status | Blocking Impact |
|---|---|---|---|
| **Gate 1** (Stage 1) | `kg_stats.json` (B), `schema_notes.md` (B), `harm_taxonomy.md` (A), `feasibility.md` (C/D), prediction schema & validator (C) | **PARTIAL** (B's M1a & C's M3 done; A's M1b, C's M2a, D's M2b pending) | A's `M1b` blocks Stage 2 (`M4b`); C's `M2a` blocks `M9`; D's `M2b` blocks `M11` |
| **Gate 2** (Stage 2) | Frozen `harm_benefit_sets.parquet` v1 (B+A), `splits_v1.parquet` + `train_subgraph/` (B), `matched_pairs_v1.parquet` (B+A), `metrics.py` + `run.py` (B), `baselines.csv` (C) | **PARTIAL** (M4a subgraph & M5 core metrics done; M4b, M4c, M6, M7 pending) | Blocks **all final Stage 3 runs** (`M6` final, `M8`, `M9` final, `M11`) |
| **Gate 3** (Stage 3) | All validated JSONLs in `results/preds/` (`degree`, `proximity`, `pathcount`, `kge_seed*`, `txgnn` if GO, `llm_*`) | **NOT_STARTED** | Blocks Stage 4 (`M12` master table, `M13`, `M14`) |
| **Gate 4** (Stage 4) | `master_table.csv`, `rq_summary.md`, `case_studies.md`, `conformal_pareto.csv`, `conformal_groups.csv` | **NOT_STARTED** | Blocks Stage 5 (`M16`–`M18` final figures & paper) |

---

## 2. Full Module Tracker (`M0`–`M18`)

| ID | Module | Owner | Reviewer | Prerequisites (Teammate Work) | Current Progress | Can Owner Start Now? | Target Branch |
|---|---|---|---|---|---|---|---|
| **M0** | Repo, compute, primers, `environment.md`, `requirements.txt`, `primer_notes.md` | B (repo), C (compute), All | All | None | **PARTIAL** (~30%: `project.md` & `.gitignore` exist; `environment.md`, `requirements.txt`, `primer_notes.md` missing) | **YES — Start Now** | `chore/m0-env-setup` |
| **M1a** | OptimusKG v3.2 audit | **B** | A | M0 | **DONE (100%)** (`B/01_m1a_optimuskg_audit.ipynb`, `results/kg_stats.json`, `docs/schema_notes.md`) | Completed | `main` |
| **M1b** | Harm taxonomy v0 (`docs/harm_taxonomy.md`) | **A** | B | **M1a** (`schema_notes.md` — **DONE**) | **NOT_STARTED (0%)** | **YES — START IMMEDIATELY (Unblocks B!)** | `feat/a-m1b-taxonomy` |
| **M2a** | TxGNN checkpoint feasibility (2h box) | **C** | Team | M0, M4a node list (helpful) | **NOT_STARTED (0%)** | **YES — START IMMEDIATELY** | `feat/c-m2a-txgnn-feasibility` |
| **M2b** | Qwen3-8B inference feasibility (3h box) | **D** | Team | M0 | **NOT_STARTED (0%)** | **YES — START IMMEDIATELY** | `feat/d-m2b-qwen-feasibility` |
| **M3** | Prediction schema & validator | **C** | B | M0 | **DONE (100%)** (`docs/prediction_schema.md`, `src/eval/validate_predictions.py`) | Completed | `main` |
| **M4a** | Drug-centric subgraph (`2.88M` edges) | **B** | — | M1a (**DONE**) | **DONE (100% logic)** (`B/02_m4_subgraph_and_sets.ipynb`, `results/subgraph_stats.json`; parquet stored on Colab Drive) | Completed (needs `src/data/` export script) | `main` |
| **M4b** | Benefit/harm tables (`harm_benefit_sets.parquet`) | **B** | A | M4a (**DONE**) + **A's M1b** | **NOT_STARTED (0%)** | **BLOCKED — Waiting on A's M1b** | `feat/b-m4b-sets` |
| **M4c** | Clinical validation of Tiers 1–3 & `INDICATION` | **A** | B | **B's M4b** | **NOT_STARTED (0%)** | **BLOCKED — Waiting on B's M4b** | `feat/a-m4c-validation` |
| **M5** | Metrics suite (`metrics.py`, tests, `run.py`) | **B** | C | M3 (**DONE**), draft M4b | **PARTIAL (~75%)** (`metrics.py` & `test_metrics.py` done; `src/eval/run.py` CLI & breakdown flags missing) | **YES — Finish `run.py` CLI now** | `feat/b-m5-cli` |
| **M6** | Trivial baselines (S1: degree, proximity, pathcount) | **C** | B | M3 (**DONE**), M4a (**DONE**), **M4b + M7** (for final run) | **NOT_STARTED (0%)** | **SCAFFOLD_ONLY** (code & unit test on M4a now; final JSONLs wait on **M7**) | `feat/c-m6-baselines` |
| **M7** | Analogue-aware splits + matched-pair probe | **B** | A | **M4b** (frozen v1) + **A's ATC mapping/decision** | **NOT_STARTED (0%)** | **SCAFFOLD_ONLY** (clustering script can be written; final split waits on **M4b** & **M1b/ATC**) | `feat/b-m7-splits` |
| **M8** | PyKEEN KGE training (S3, seeds 42/43/44) | **C** | D | **Gate 2** (`train_subgraph/`, `splits_v1.parquet`) | **NOT_STARTED (0%)** | **SCAFFOLD_ONLY** (`train.py` can be written/tested on M4a; final training waits on **M7**) | `feat/c-m8-kge` |
| **M9** | TxGNN PrimeKG mapping & inference (S2) | **C** | A | **M2a = GO**, **Gate 2** (for final inference) | **NOT_STARTED (0%)** | **PARTIAL READY** (Wait for `M2a = GO`; mapping CSV can start immediately after M2a, final preds wait on **Gate 2**) | `feat/c-m9-txgnn` |
| **M10** | KG-context serializer (Undirected/Signed/Shuffled) | **D** | A, C | M4b, M7 (`train_subgraph/`) | **NOT_STARTED (0%)** | **SCAFFOLD_ONLY** (serializer & unit tests can be built on M4a; final context runs wait on **M7**) | `feat/d-m10-serializer` |
| **M11** | LLM inference (S4 Zero-shot & S5 3 KG regimes) | **D** | B | **M2b**, **M10**, **Gate 2** | **NOT_STARTED (0%)** | **BLOCKED — Waiting on M2b, M10, Gate 2** | `feat/d-m11-llm` |
| **M12** | Master audit table & RQ1–RQ3 summary | **B** | All | **Gate 3** (all prediction JSONLs) + M5 `run.py` | **NOT_STARTED (0%)** | **BLOCKED — Waiting on Gate 3** | `feat/b-m12-master-table` |
| **M13** | Failure-mode diagnostics & clinical case studies | **A** (B supports) | D | **B's M12** | **NOT_STARTED (0%)** | **BLOCKED — Waiting on M12** | `feat/a-m13-diagnostics` |
| **M14** | Post-hoc conformal safety filter (`crc.py`) | **D** | C | **Gate 2** (`cal` split), **B's M12** (top 2 systems) | **NOT_STARTED (0%)** | **SCAFFOLD_ONLY** (`crc.py` + synthetic tests from `tests/test_crc.py` can start now; real calibration waits on **M12**) | `feat/d-m14-crc` |
| **M15** | *(Optional)* CellGemma Stage-1 probe | **C** (runs), **A** (interprets) | Team | **M12 + M13** | **NOT_STARTED (0%)** | **BLOCKED (and lowest priority; cut first if short on time)** | `feat/c-m15-cellgemma` |
| **M16** | Figures & tables scripts | **B** (plots), **A** (Fig 1) | All | **Gate 4** | **NOT_STARTED (0%)** | **BLOCKED — Waiting on Gate 4** (Fig 1 sketch can be drafted early) | `feat/b-m16-figures` |
| **M17** | Paper drafting | All (D edits) | All | M16 (results sections); M1/M4 (methods) | **NOT_STARTED (0%)** | **PARTIAL** (Background/Taxonomy methods can be drafted after M1b) | `docs/m17-paper` |
| **M18** | Verification, clean-clone reproduction, `v1.0` | **B** (coords), All | All | M17 | **NOT_STARTED (0%)** | **BLOCKED — Waiting on M17** | `release/v1.0` |

---

## 3. GPU-Intensive Tasks (Must Ask User Before Executing)

Before running any task below, the agent must build & unit-test on CPU/synthetic fixtures first, then **ask the user** whether to run locally or hand off to the teammate with a GPU PC / Google Colab:

| Module | Owner | GPU Task | Why Ask First |
|---|---|---|---|
| **M2a** | C | TxGNN checkpoint feasibility | Requires checkpoint download + GPU inference test |
| **M2b** | D | Qwen3-8B 4-bit inference benchmark | Requires 4-bit LLM VRAM + vLLM/llama.cpp |
| **M8** | C | PyKEEN KGE training (`3` seeds) | ~1–2 h GPU training on `2.88M`-edge subgraph |
| **M9** | C | TxGNN full test-pool inference | GPU inference across covered test pool (if `M2a=GO`) |
| **M11** | D | Qwen3-8B inference (4 regimes) | Heavy LLM batch inference (`2K`–`10K+` queries/regime) |
| **M15** | C | *(Optional)* CellGemma 8B (BF16) probe | 8B BF16 model weights + GPU inference |

---

## 4. "What Should I Do Right Now?" — Decision Cheat-Sheet

* **If you are Person A:**
  1. **Start `M1b` (`docs/harm_taxonomy.md`) immediately.** Every downstream data task (`M4b`, `M4c`, `M7`, and all Stage 3 models) is waiting on your rules for v3.2 Tier 3, `OFF_LABEL_USE` (`phase=null`), and the `339` silent `relation_conflict` edges.
  2. In parallel, start **WHO ATC mapping** (or propose a target/scaffold fallback to B) because `has_atc = 0` in OptimusKG v3.2.
* **If you are Person B:**
  1. Finish **M5's `src/eval/run.py` CLI** and breakdown hooks (tier, therapeutic area, disease degree tercile).
  2. Standardize `src/data/io.py` + migrate `B/01` & `B/02` notebook logic into modular `src/data/` scripts so C and D don't depend on personal Colab Drive paths.
  3. Prepare `M4b` & `M7` scripts so you can execute immediately once A commits `docs/harm_taxonomy.md`.
* **If you are Person C:**
  1. Run **M2a (TxGNN 2h time-box)** and commit `docs/feasibility.md` — this decides whether S2 stays in the study.
  2. Write `environment.md` + `requirements.txt` with B.
  3. Build and unit-test **`src/models/baselines.py` (`M6`)** and **`src/models/kge/train.py` (`M8`)** against the M4a subgraph and synthetic data. **Do NOT commit final `results/preds/*.jsonl` until Gate 2 (`train_subgraph/` + `splits_v1.parquet`) is frozen.**
  4. If `M2a == GO`, build `data/id_map_primekg_optimuskg.csv` (`M9` part 1) immediately so A can spot-check 50 rows before Gate 2.
* **If you are Person D:**
  1. Run **M2b (Qwen3-8B 3h time-box)** -> `src/models/llm/score_yes_no.py` + `docs/feasibility.md`.
  2. Scaffold **`M10` (`serialize.py`, `prompts.py`, `test_serialize.py`)** and **`M14` (`src/safety/crc.py` + synthetic `test_crc.py`)**. Wait for Gate 2 (`train_subgraph/`) before generating real LLM predictions (`M11`) and M12 before final CRC calibration.
