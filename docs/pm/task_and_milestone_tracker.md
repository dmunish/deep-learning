# Task, Milestone & Dependency Tracker (Phase 2)

Scope source of truth: [phase_2_execution_plan.md](../../phase_2_execution_plan.md) (module IDs `M0.x`-`M4.x`), reframed in [project_overview_and_remaining_work.md](../project_overview_and_remaining_work.md) as **PolarityBench**.
Phase 1 (`M0`-`M18`, OptimusKG v3.2 audit) is finished and archived: see git history before commit `b7c97a3` and `docs/decisions.md`.

*Last synced: 2026-12-20, branch `phase-2`, commit `5d85d9a` (GPU results merged). Status was checked against the repo and `results/`, not against memory.*

> **Status legend:** `DONE` (code, tests and real-data run exist) · `CPU_DONE` (real-data CPU part done, GPU part open) · `CODE_READY` (code and unit tests exist, never run on real data or GPU) · `NOT_STARTED` · `BLOCKED` · `EXTERNAL` (needs a person or data outside this repo).
> Owners follow the plan: `T1` DL training (Colab Pro), `T2` data, `T3` eval/LLM/systems (free Colab + Modal), `[ANY]` shared.

> **Scope (DEC-029, 2026-12-21):** remaining work uses frozen v2.0 with OptimusKG labels only. SIDEKICK, SIDER, DrugCentral labels, ATC, ChEMBL withdrawn and v2.1 are deferred (not required for the course presentation). M1.1 external tiers: `DEFERRED`.

## 1. Gates

| Gate | Needs | Status |
|---|---|---|
| **Gate 1** (week 1) | Benchmark v2 frozen and uploaded; trainers pass smoke tests on mock | **Partial.** Builder, 7-file schema, mock fixture, leakage suite coded and tested; a real build ran on CPU. `data/benchmark_v2/` is **not on this checkout** (gitignored), so it must be rebuilt or copied before any GPU step. SIDEKICK and WITHDRAWN tiers are missing (not obtained). |
| **Gate 2** (week 2) | Grid, diagnostics, LLM probe, KEGG check | **Mostly met.** Grid, heads, proposed loss, two-tower and decision gate done (gate negative). Open: M2.6 plots, LLM probe, deep-model prospective rows. KEGG baseline done. |
| **Gate 3** (week 3) | All tables on common support, figures, draft | **Not met.** `paper_v2/paper.typ` is a draft with `#todo` markers; CPU tables exist. |

## 2. Module tracker

### Track 0: artifact check and diagnostics
| ID | Task | Owner | Status | Notes |
|---|---|---|---|---|
| M0.0 | Artifact verification | T3 | `DONE` | `results/phase1_diagnostics/artifact_check.json`: **no** trained Phase 1 KGE weights in this checkout (checkpoint dirs empty); all 5 LLM raw score files present. |
| M0.1 | Sign gap on Phase 1 RotatE checkpoints | T3 | `EXTERNAL` | Needs checkpoints from Drive. `python -m src.v2.diagnostics.phase1 sign-gap`. Fallback in plan: defer to M2.2. |
| M0.2 | Degree-stratified polarity AUROC | T3 | `DONE` | `results/phase1_diagnostics/degree_stratified_auroc.csv`; figure in `paper_v2/figures/fig5_degree_diagnostic.png`. |
| M0.3 | Paired bootstrap CIs between probe regimes | ANY | `DONE` | `results/phase1_diagnostics/paired_probe_differences.csv`. |
| M0.4 | Dual-polarity audit | ANY | `DONE` | `dual_polarity_audit.csv`, `dual_polarity_examples.json`. |
| M0.5 | Mock fixture + `schemas.py` + interface tests | ANY | `DONE` | `src/v2/schemas.py`, `src/v2/mock.py`. |

### Track 1: Benchmark v2 (T2)
| ID | Task | Status | Notes |
|---|---|---|---|
| M1.1 | Safety tiers from SIDEKICK, DrugCentral, WITHDRAWN | `DEFERRED` (DEC-029) | DrugCentral, SIDER, KEGG, Open Targets ingested. Fetchers for SIDEKICK (Zenodo TTL) and WITHDRAWN (ChEMBL `drug_warning`) exist (`make v2-external-extra`) but are **v2.1 only** (DEC-028, `make v2-benchmark-v21`, optional); ATC comes from the DrugCentral step. Until they run, state the gap in the datasheet. |
| M1.2 | Decoupled split columns | `CPU_DONE` | Five splits built. UMAP split needs `umap-learn` and ATC split needs `atc.csv` for the true versions (see `docs/phase2.md`). |
| M1.3 | Leakage pytest suite | `DONE` | `src/v2/benchmark/leakage.py`, `tests/v2/test_benchmark.py`. |
| M1.4 | Caliper-matched pairs | `CPU_DONE` | `matching.py`. |
| M1.5 | Node/drug/disease feature tables | `CPU_DONE` | `features.py`. |
| M1.6 | External/temporal check | `CPU_DONE` | Open Targets `drug_warning` 25.03 -> 26.06: 151 newly flagged drugs (92 withdrawn, 59 boxed), 6,908 delta pairs (`results/prospective_cpu/summary.json`). |
| M1.7 | Freeze `v2.0` + manifest + upload to Modal Volume and Drive | **`DONE` locally; upload pending** | DEC-028: `data/benchmark_v2/` is on this checkout and all 7 hashes verify (`build --verify data/benchmark_v2`); leakage checks all pass. Still to upload to Drive and the Modal Volume (the LLM probe needs it). Manifest shows OptimusKG-only labels: no external tiers, no ATC. |
| (added) | Label audit | `CPU_DONE` | `results/label_audit/label_audit.json`. DrugCentral agreement 0.9865 is **circular** (all 19,657 contraindication edges originate in DrugCentral). Clinician sample `expert_review_sample.csv` (240 pairs) has no verdicts: `EXTERNAL`. |

### Track 2: deep learning core (T1)
All runs below used **dim 128, 15 epochs, batch 8192, patience 4** (not the 100-epoch default), about 360 s per run; `epoch_bench.json` reports 81.6 s/epoch (includes setup) and `resume_ok: true`.
| ID | Task | Status | Notes |
|---|---|---|---|
| M2.1 | Trainer, checkpoint/resume, logs, epoch benchmark | `DONE` | `results/neg_sampling_grid/epoch_bench.json`; CUDA/Windows fixes in `sampling.py`, `trainer.py`. |
| M2.2 | Head ablation (RotatE, ComplEx; warm, cold-drug-tanimoto) | `DONE` | `results/kge_heads/heads_results.csv` (1 seed). |
| M2.3 | Negative-sampling grid | `DONE` | Stage 1: 26 rows, 1 seed; stage 2: 5 promoted cells x 3 seeds (`stage2/grid_seed_summary.csv`). Only RotatE has multi-seed rows; ComplEx appears in the heads ablation only. |
| M2.4 | Decoupled curriculum loss | `DONE`, **negative** | 6 proposed cells x 3 seeds. `results/decision_gate.json`: verdict `report_as_negative_or_partial`; all four checks false (`polarity_gain`, `harm_gain`, `seed_consistent`, `hits_preserved`). The paper must lead with mechanism, shortcut audit and prospective test. |
| M2.5 | Two-tower | `DONE` | `results/twotower/` (3 variants x 3 seeds, cold-drug-tanimoto). Not yet in the paper. |
| M2.6 | Diagnostics (loss curves, norm vs degree, contra-count, drift) | `CODE_READY` | Per-cell `history.csv` exist, but no diagnostic plots yet; `src.v2.kge.diagnostics` needs checkpoints (check whether `ckpt/` dirs were kept). |
| M2.7 | BioPathNet smoke test (stretch) | `NOT_STARTED` | Drop. |

### Track 3: eval, symbolic, LLM (T3)
| ID | Task | Status | Notes |
|---|---|---|---|
| M3.1 | Common-support harness | `DONE` | `src/v2/eval/harness.py`, `shortcut.py`, `cli.py`. |
| M3.2 | Statistical protocol | `DONE` | `src/v2/eval/stats.py`. |
| M3.3 | KEGG signed-path baseline | `DONE` | `results/symbolic_cpu/summary.json`. |
| M3.4 | Modal vLLM probe script | `CODE_READY` | Prices and throughput in `modal_probe.py` are **placeholders**; HF gated access (Llama-3.1-8B, TxGemma-27B) unverified. |
| M3.5 | 3-model, 6-regime run | `NOT_STARTED` | Needs M1.7 and a successful `preflight`. |
| (added) | TxGNN reference row | `CODE_READY` | Phase 1 `results/preds/txgnn.jsonl` exists untracked; score it with `src.v2.eval.cli` and label contaminated (PrimeKG overlap). |

### Track 4: synthesis
| ID | Task | Status | Notes |
|---|---|---|---|
| M4.1 | Final figures | `PARTIAL` | `fig0_mechanism.png`, `fig5_degree_diagnostic.png` exist; Pareto, grid heatmap, loss curves and LLM forest plot need GPU results. |
| M4.2 | Intro, related work, benchmark section, limitations | `PARTIAL` | In `paper_v2/paper.typ`. |
| M4.3 | Methods and ablation results | `BLOCKED` | `#todo` markers; need Track 2 and 3 results. |
| M4.4 | Citation and reproducibility audit | `NOT_STARTED` | Several `refs.bib` entries say "Authors omitted"; Lozano arXiv id unconfirmed; POLAR only seen as a model card. Anonymity checklist in `paper_v2/README.md`. |

## 3. Time estimates for what is left

The earlier KGE estimates were wrong: the grid finished at 15 epochs and about 6 min per run, so Track 2 compute is done. What remains (12 h budget, maybe +1 day):

| Work | Hands-on | Compute | Where |
|---|---|---|---|
| Rebuild or copy `data/benchmark_v2` (still absent here; needed by the LLM probe and prospective scoring) | 0.5 h | up to 0.5 h | T2 |
| Optional v2.1: `make v2-external-extra`, `make v2-benchmark-v21`, CPU baselines only (no GPU rerun) as a sensitivity row | 1-2 h | CPU, 3-4 GB RAM for SIDEKICK | T2 |
| LLM probe (preflight, dry run, run, analyze) | 2-3 h | 0.5-1 h, likely under $5 | T3, Modal |
| M2.6 diagnostics plots (from `history.csv`; checkpoints if kept) | 1 h | CPU | any |
| Prospective scoring of deep models (KGE, two-tower) | 0.5-1 h | under 1 h | Colab / laptop |
| TxGNN reference row, Phase 1 sign-gap | 0.7 h | minutes | free Colab / laptop |
| Gate-negative follow-ups: ComplEx multi-seed on promoted cells (optional), other splits (optional) | 0.3 h | about 6 min per run | Colab Pro |
| Fill `#todo` in `paper_v2/paper.typ`, figures, rebuild | 3-4 h | none | all |
| Citation and reproducibility audit | 1.5-2 h | none | any |
| Clinician label review | n/a | `EXTERNAL` | |

Critical path: benchmark rebuild (0.5-2) -> LLM probe (3-4, mostly setup) -> paper (3-4) = about 8-10 h; diagnostics, prospective, TxGNN and citations run alongside.
