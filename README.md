# Cure or Cause? Auditing and Mitigating Polarity Blindness in Biomedical Knowledge-Graph Drug Repurposing

Code, frozen benchmark manifests, evaluation outputs, and paper artifacts for auditing whether biomedical drug-repurposing models rank harmful or contraindicated drugs alongside true treatments, and whether polarity supervision, signed graph prompting, or post-hoc conformal risk control mitigates the failure.

**Status:** Gate 2 benchmark frozen (`v1`, `DEC-001`–`DEC-016`); Stage 3 Tier 1 evaluation complete for graph heuristics (`S1`), pretrained TxGNN (`S2`, reference with PrimeKG caveat), single-seed RotatE polarity ablations (`S3`), and the 5-regime `Qwen3-8B` matched-pair probe (`S4`–`S5`), with Typst paper & slides compiled in [paper/](paper/README.md). `M14` conformal risk control now runs on CPU (`results/phase1_crc/`, degree baseline, tier 1). Remaining Phase 1 work: multi-seed `M8` runs and the full test-pool `M11` run (GPU). Phase 2 (Benchmark v2, KGE grid, two-tower, LLM probe, symbolic baseline) lives in `src/v2/`; see [docs/phase2.md](docs/phase2.md). Track 0 note: signed-context matched-pair accuracy beats shuffled (+0.097, CI [0.036, 0.162]) and random-text (+0.127) contexts, but not zero-shot or undirected (DEC-020).

---

## Overview

Standard drug-repurposing benchmarks rely on `Hits@10`, which checks whether known treatments appear near the top of candidate rankings without checking what harmful drugs sit beside them. Models that treat graph proximity as therapeutic promise exhibit **polarity blindness**: drugs that induce a disease's symptoms, share an opposing target mechanism (e.g., D2 antagonists vs. Parkinson's disease), or carry explicit contraindications can receive high scores.

In this repository we:
1. Construct per-disease **benefit sets** ($B_d$, `57,835` pairs) and three-tier **harm sets** ($H_d$: Tier 1 explicit `CONTRAINDICATION` `11,379` pairs, Tier 2 safety-flagged shared pharmacological targets `35,283` pairs per `DEC-014`, Tier 3 exploratory phenocopy `936` pairs) on OptimusKG v3.2 (`src/data/build_sets.py`).
2. Build **analogue-aware, leakage-free splits** (`train` / `cal` / `test` via connected components of Morgan r2 2048-bit Tanimoto $\ge 0.60$ + `DRG-DRG:PARENT` edges, `DEC-010` / `DEC-012`), strip all held-out `DRG-DIS` and indication-like `DRG-PHE`/`DRG-BPO` edges (`DEC-013`), verify 6/6 automated leakage checks (`src/data/check_leakage.py`), and construct `1,556` degree-matched `(benefit, harm)` Tier 1 pairs across `164` diseases (`src/data/build_matched_pairs.py`, `DEC-006`).
3. Audit four model families under a shared JSONL schema (`docs/prediction_schema.md`, `src/eval/validate_predictions.py`):
   - **S1:** Training-free graph heuristics (`degree_prior`, `network_proximity`, `pathcount_2hop`, `src/models/baselines.py`).
   - **S2:** Pretrained `TxGNNExplorer` logits mapped to OptimusKG IDs via low-memory streaming (`src/models/txgnn/`, reported as a contaminated PrimeKG reference).
   - **S3:** Trained PyKEEN `RotatE` polarity ablations (`blind`, `undirected`, `typed`, `harm_aware`, `src/models/kge/train.py`).
   - **S4–S5:** `Qwen3-8B` (`Q4_K_M`, `log P(Yes) - log P(No)`) across five prompting regimes (`zeroshot`, `undirected`, `signed`, `shuffled`, `randomtext`, `src/models/llm/`) with `DEC-015` exact-name phenotype masking.
4. Implement **post-hoc Conformal Risk Control (`M14`)** (`src/safety/crc.py`) to bound `Harm@10 <= alpha` (`cal` -> `test`), globally and across disease subgroups.

Full specification & decision log: [project.md](project.md) · [docs/decisions.md](docs/decisions.md) · [docs/pm/](docs/pm/README.md).

---

## Repository Layout

```text
.
├── config.yaml                         # Central YAML configuration (paths, data, models, eval, safety, figures)
├── Makefile                            # Standard Cookiecutter Data Science automation targets
├── pyproject.toml                      # Package metadata, dependencies, pytest & ruff configuration
├── requirements.txt                    # Pip requirements (core + optional extras)
├── data/
│   ├── raw/                            # Immutable raw downloads (gitignored)
│   ├── interim/                        # Intermediate subgraph Parquets (gitignored)
│   ├── processed/                      # Frozen Gate 2 sets/splits/train_subgraph (gitignored)
│   ├── external/                       # External crosswalks (PrimeKG ID map)
│   ├── id_map_primekg_optimuskg.csv    # PrimeKG <-> OptimusKG ID crosswalk (M9)
│   └── matched_pairs_review_for_A.csv  # 30-pair matched-pair review sheet
├── docs/
│   ├── decisions.md                    # Architectural decisions (DEC-001 to DEC-016)
│   ├── harm_taxonomy.md                # Benefit & 3-tier harm definitions (M1b)
│   ├── prediction_schema.md            # Shared JSONL prediction contract (M3)
│   ├── schema_notes.md                 # OptimusKG v3.2 LCC schema notes (M1a)
│   ├── feasibility.md                  # TxGNN (M2a) & Qwen3-8B (M2b) feasibility audits
│   └── pm/                             # Architecture, trackers, risk log, workflow rules
├── models/                             # Saved model artifacts / checkpoints (gitignored)
├── notebooks/                          # Exploratory & historical Colab notebooks (01 audit, 02 subgraph, 03 sets)
├── paper/
│   ├── paper.typ / paper.pdf           # Typst technical report reading results/ directly
│   ├── slides.typ / slides.pdf         # 17-slide Typst presentation deck
│   └── refs.bib
├── references/                         # Data dictionaries and reference materials
├── reports/                            # Generated report exports & figures staging
├── results/
│   ├── eval_all_tier1.csv              # Tier 1 evaluation table (S1, S2, S3)
│   ├── eval_llm_probe_tier1.csv        # 5-regime Qwen3-8B matched-pair probe evaluation
│   ├── common_support.csv              # Same-support comparison across all 13 systems
│   ├── dec015_with_without.md          # DEC-015 sensitivity check (+/- flagged pairs)
│   ├── gate2_manifest.json             # SHA-256 manifest of frozen Gate 2 Parquets
│   ├── leakage_report.json             # Automated 6-check M7 leakage verification
│   ├── master_table.md                 # Headline Tier 1 summary table
│   └── figures/                        # Generated PNG plots (fig_*.png)
├── src/
│   ├── config.py                       # Typed config dataclasses backed by config.yaml
│   ├── data/                           # M1a/M4/M7 pipeline, shared io.py, leakage & manifest tools
│   ├── eval/                           # M3 validator, M5 metrics/CLI, M13 failure extractor, M16 figures
│   ├── models/
│   │   ├── baselines.py                # S1 graph heuristics (M6)
│   │   ├── kge/                        # S3 PyKEEN RotatE/ComplEx polarity ablations (M8)
│   │   ├── txgnn/                      # S2 PrimeKG mapping & streaming pickle export (M9)
│   │   └── llm/                        # S4-S5 KG serializer & Yes/No logprob scorer (M10-M11)
│   └── safety/                         # M14 Conformal Risk Control (global + Mondrian CRC)
└── tests/                              # Unit & end-to-end test suite (pytest)
```

Derived Parquet files (`data/*.parquet`, `data/drug_centric_subgraph/`, `data/train_subgraph/`), raw downloads, and model checkpoints are kept outside Git (hosted on shared Drive and verified via `results/gate2_manifest.json`).

---

## Setup & Verification

```bash
git clone https://github.com/dmunish/deep-learning.git
cd deep-learning
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements.txt
```

Optional extras depending on the stage you are running (see [requirements.txt](requirements.txt) and [environment.md](environment.md)):
- **Splits (`M7`):** `rdkit>=2023.9.0`
- **KGE (`M8`):** CUDA `torch>=2.4.0` and `pykeen>=1.10.2`
- **Paper/slides (`paper/`):** `typst` (`pip install typst`)

Verify the codebase, configuration, and local Gate 2 Parquets:

```bash
python -m pytest tests/
python -m src.data.gate2_manifest --data-dir data --verify results/gate2_manifest.json
```

All defaults live in [config.yaml](config.yaml) (loaded by `src/config.py`). Override the config file with `--config <path>` or `$CURE_CONFIG`, and override the data directory with `--data-dir` or `$CURE_DATA_DIR` (defaults to `data/`). You can also run standard tasks via `make test`, `make verify-data`, `make eval`, or `make figures`.

---

## Pipeline CLI Reference

```bash
# Stage 1-2: Audit, subgraph, benefit/harm sets, analogue-aware splits, leakage & matched pairs
python -m src.data.audit_kg --lcc-nodes <lcc_nodes.parquet> --lcc-edges <lcc_edges.parquet>
python -m src.data.build_subgraph --lcc-nodes <lcc_nodes.parquet> --lcc-edges <lcc_edges.parquet>
python -m src.data.build_sets --subgraph-dir data/drug_centric_subgraph
python -m src.data.build_splits --subgraph-dir data/drug_centric_subgraph --out-dir data --sets data/harm_benefit_sets.parquet
python -m src.data.check_leakage --splits data/splits_v1.parquet --train-subgraph data/train_subgraph --subgraph-dir data/drug_centric_subgraph
python -m src.data.build_matched_pairs --sets data/harm_benefit_sets.parquet --splits data/splits_v1.parquet --train-subgraph data/train_subgraph

# Stage 3: Model runners (all emit validated M3 JSONLs)
python -m src.models.baselines --data-dir data --harm-tiers 1 2 3 --out-dir results/preds --out-csv results/baselines.csv
python -m src.models.kge.train --data-dir data --ablation-mode harm_aware --seeds 42 43 44 --epochs 100
python -m src.models.txgnn.infer --data-dir data --eval-pkl <full_graph_split1_eval.pkl> --stream --no-review-filter
python -m src.models.llm.serialize --data-dir data --out-md results/prompt_examples.md
python -m src.models.llm.run_inference --data-dir data --use-matched-pairs --regimes zeroshot undirected signed shuffled randomtext

# Stage 4: Validation, evaluation, same-support comparison, figures & conformal safety filter
python -m src.eval.validate_predictions results/preds/*.jsonl
python -m src.eval.run --data-dir data --predictions results/preds/*.jsonl --harm-tiers 1 2 3 --breakdown area degree --out-csv results/eval.csv
python -m src.eval.common_support --data-dir data --predictions results/preds/*.jsonl results/preds/probe/*.jsonl
python -m src.safety.crc --data-dir data --cal-preds <cal.jsonl> --test-preds <test.jsonl> --alphas 0.20 0.10 0.05
python -m src.eval.make_figures --results-dir results
```

Build the paper and presentation slides from the repository root (reads `results/*.csv` directly):

```bash
python -c "import typst; typst.compile('paper/paper.typ', output='paper/paper.pdf', root='.')"
python -c "import typst; typst.compile('paper/slides.typ', output='paper/slides.pdf', root='.')"
```

---

## Observed Results Snapshot (Tier 1, Test Split)

From [results/master_table.md](results/master_table.md) (`results/eval_all_tier1.csv`, 500 bootstrap draws; KGE single seed 42 at 20 epochs with `--drop-all-drg-drg`, 58% drug coverage; TxGNN 48% drug coverage, **contaminated** by PrimeKG pretraining):

| Model | Disease Cov. | Hits@10 | Polarity AUROC | Harm@10 | Matched-Pair Acc |
|---|---|---|---|---|---|
| `degree_prior` (S1) | 1.00 | 0.031 [0.020, 0.047] | 0.380 [0.343, 0.412] | 0.050 [0.035, 0.066] | 0.539 [0.483, 0.589] |
| `network_proximity` (S1) | 0.93 | 0.044 [0.030, 0.064] | 0.611 [0.565, 0.655] | 0.002 [0.000, 0.005] | 0.584 [0.527, 0.641] |
| `pathcount_2hop` (S1) | 1.00 | 0.097 [0.071, 0.131] | 0.595 [0.558, 0.631] | 0.022 [0.015, 0.032] | 0.631 [0.590, 0.677] |
| `txgnn_explorer_full_graph` (S2, contaminated) | 0.83 | 0.115 [0.084, 0.153] | 0.722 [0.679, 0.762] | 0.004 [0.001, 0.009] | 0.722 [0.658, 0.784] |
| `kge_blind_s42` (S3) | 1.00 | 0.069 [0.049, 0.093] | 0.455 [0.415, 0.488] | 0.079 [0.062, 0.098] | 0.525 [0.467, 0.580] |
| `kge_undirected_s42` (S3) | 1.00 | 0.065 [0.049, 0.082] | 0.428 [0.389, 0.463] | 0.087 [0.070, 0.106] | 0.515 [0.451, 0.563] |
| `kge_typed_s42` (S3) | 1.00 | 0.061 [0.044, 0.078] | 0.441 [0.402, 0.477] | 0.081 [0.065, 0.098] | 0.504 [0.443, 0.556] |
| `kge_harm_aware_s42` (S3) | 1.00 | 0.001 [0.000, 0.002] | 0.686 [0.643, 0.724] | 0.001 [0.000, 0.002] | 0.631 [0.574, 0.679] |

On the **same-support comparison** across `1,132` Tier 1 matched pairs (`120` diseases covered by all 13 systems, [results/common_support.csv](results/common_support.csv)), disease-macro matched-pair accuracy is:
- `qwen3_8b_signed`: `0.828` [0.778, 0.872] (`+0.052` [-0.009, +0.109] vs. zero-shot)
- `qwen3_8b_undirected`: `0.776` [0.721, 0.825] · `qwen3_8b_zeroshot`: `0.776` [0.722, 0.831] · `qwen3_8b_shuffled`: `0.763` [0.709, 0.816]
- `txgnn_explorer_full_graph` *(contaminated)*: `0.759` [0.702, 0.812] · `qwen3_8b_randomtext`: `0.671` [0.609, 0.734]

> **Caveats (`DEC-016`):** Tier 1 harm labels come from OptimusKG `CONTRAINDICATION` edges and have not undergone expert clinical validation (`docs/*_ai_provisional.*` are AI-assisted drafts only). `Harm@10` is only comparable within a single candidate-drug support.

---

## Citation

```bibtex
@misc{cure_or_cause_2026,
  title={Cure or Cause? Auditing and Mitigating Polarity Blindness in Biomedical Knowledge-Graph Drug Repurposing},
  author={Munib, Danish and Shafique, Abdur Rehman and Asad, Mohammad Taimoor},
  year={2026},
  howpublished={\url{https://github.com/dmunish/deep-learning}}
}
```
