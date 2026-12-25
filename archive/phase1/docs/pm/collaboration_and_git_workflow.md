# Collaboration, Git Branches, `.gitignore` & Folder Structure Guide

## 1. Branching Strategy & Git Workflow

**`develop` is the integration branch; `main` only receives stage-gate merges** (a `develop` → `main` PR at each gate sign-off, tagged, e.g. `v0.1-stage1`). Never develop features directly on `main`. Every module or discrete deliverable gets its own short-lived branch merged into `develop` via Pull Request (PR). Small documentation or result-file commits by the repo owner (B) may go directly to `develop`.

### Branch Naming Convention
* `feat/<person>-<module>-<short-slug>` — new code or deliverables (e.g., `feat/a-m1b-taxonomy`, `feat/c-m2a-txgnn`, `feat/c-m6-baselines`, `feat/d-m10-serializer`).
* `fix/<person>-<short-slug>` — bug fixes or schema alignment fixes.
* `docs/<short-slug>` or `plan/<short-slug>` — documentation, project management, paper edits.

### Commit Discipline
1. Keep commits focused on one module/task.
2. Prefix commit messages with module ID when applicable: e.g., `M6: implement degree and proximity baselines`, `M1b: add harm taxonomy for OptimusKG v3.2`.
3. **Validate & Test Before Proceeding:**
   - Run `pytest` on `tests/` (`python -m pytest tests/`).
   - If committing any `.jsonl` prediction file, run `python -m src.eval.validate_predictions <file>` first.
   - For GPU-heavy tasks (`M8`, `M9`, `M11`, and the optional `d1-2B`/`Nanbeige` probes; `M2a`/`M2b` are done and `M15` is dropped), stop and ask the user before running so it can be redirected to a teammate's GPU PC or Google Colab.
   - Verify `git status` contains **no** `.parquet`, model checkpoints, raw downloads, or `.env` files.
   - `notebooks/03_m4b_benefit_harm_sets.ipynb` now imports `src.data.build_sets` directly from the repository; keep `src/data/` as the single source of truth.

### PR Pairing & Code Review Rules (from `project.md`)
| Change Type | Author | Required Reviewer | What Reviewer Checks |
|---|---|---|---|
| Harm/benefit rules, sets, matched pairs (`M1b`, `M4b`, `M7`) | A or B | **A <-> B** | Clinical validity, conflict removal, leakage check passes |
| Prediction `.jsonl` files or generators (`M6`, `M8`, `M9`, `M11`) | C or D | **B** | Passes `validate_predictions.py`, uses exact `split_id`, omits unsupported pairs instead of scoring `0` |
| Modeling & safety code (`M6`, `M8`, `M9`, `M10`, `M11`, `M14`) | C or D | **C <-> D** | Modularity, no `DRG-DIS` test leakage, unit tests pass, no hardcoded metric results |
| Paper numbers & claims (`M17`, `M18`) | Any | Non-author teammate | Every number matches `results/*.csv` or `results/*.json`; claims specify tier and metric |

---

## 2. `.gitignore` Policy

`.gitignore` at repo root must exclude:
* **Raw & derived large data:** `data/raw/`, `data/ckpt/`, `data/**/*.parquet`, `*.parquet`
* **Model weights & checkpoints:** `*.pt`, `*.pth`, `*.ckpt`, `*.bin`, `*.safetensors`
* **Secrets & local environments:** `.env`, `.env.*`, `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.ipynb_checkpoints/`, `scratch/`

### What *IS* Committed to Git
* All source code in `src/` and tests in `tests/` (Cookiecutter Data Science test root).
* Documentation in `docs/` and `docs/pm/`.
* Lightweight result summaries feeding the paper: `results/*.json`, `results/*.csv`, `results/*.md`, and validated prediction files in `results/preds/*.jsonl` (check file size first; if any single JSONL exceeds GitHub limits, compress or store via Git LFS / shared Drive with checksum logged in `docs/decisions.md`).

---

## 3. Canonical Folder Structure

```text
deep-learning/
├── README.md                  # Reproduction instructions & run order (M18)
├── environment.md             # GPU model, VRAM, CUDA, Python version (M0)
├── requirements.txt           # Pinned dependencies (M0)
├── .gitignore
├── config.yaml                # Central YAML configuration
├── Makefile                   # Automation targets
├── pyproject.toml             # Project & pytest configuration
├── project.md                 # Master project specification
├── notebooks/                 # Colab notebooks: 01 audit, 02 subgraph, 03 M4b sets
├── data/                      # GITIGNORED parquets & checkpoints (local/Drive mirror)
│   ├── raw/
│   ├── drug_centric_subgraph/ # nodes.parquet, edges.parquet (M4a)
│   ├── train_subgraph/        # nodes.parquet, edges.parquet without cal/test DRG-DIS (M7)
│   ├── ckpt/                  # PyKEEN / model checkpoints (M8)
│   ├── harm_benefit_sets.parquet (M4b, run done; freeze v1 after M4c)
│   ├── splits_v1.parquet      (M7)
│   └── matched_pairs_v1.parquet (M7)
├── src/
│   ├── data/                  # Shared I/O, subgraph builder, sets, splits, leakage check
│   ├── models/
│   │   ├── baselines.py       # S1 (M6)
│   │   ├── kge/               # S3 PyKEEN (M8)
│   │   ├── txgnn/             # S2 TxGNN (M9)
│   │   └── llm/               # S4 & S5 Qwen3-8B + serializer (M2b, M10, M11); optional d1-2B / Nanbeige probes
│   ├── eval/
│   │   ├── validate_predictions.py (M3 - Done)
│   │   ├── metrics.py              (M5 - Done)
│   │   └── run.py                  (M5 CLI - Pending)
│   └── safety/                # Conformal risk control filter (M14)
├── tests/                     # Canonical unit-test root: python -m pytest tests/
├── results/
│   ├── preds/                 # Validated prediction JSONLs
│   ├── kg_stats.json          (M1a - Done)
│   ├── subgraph_stats.json    (M4a - Done)
│   └── *.csv / *.md / *.json  # Generated tables & logs (NEVER hand-edited)
├── paper/                     # Drafts & generated figures
└── docs/
    ├── pm/                    # Project management, tracking, architecture, agent rules
    ├── decisions.md           # Threshold & design decisions log
    ├── schema_notes.md        (M1a - Done)
    ├── prediction_schema.md   (M3 - Done)
    ├── harm_taxonomy.md       (M1b - Done)
    ├── feasibility.md         (M2a/M2b - Done)
    └── validation_*.csv/md    (M4c - Pending)
```

### Anti-Redundancy Rules for Teammates
1. **Do not create personal top-level folders (`A/`, `C/`, `D/`) for production code.** Existing `notebooks/` notebooks were exploration scripts for M1a/M4a; all reusable code belongs under `src/`.
2. **Share one I/O interface:** Every script reading OptimusKG parquets or `properties` JSON strings must use a shared loader in `src/data/` (not custom Drive paths).
3. **Hand-off message:** When finishing a module, merge the PR, update [task_and_milestone_tracker.md](task_and_milestone_tracker.md), and post the exact artifact path and commit hash to the team.
