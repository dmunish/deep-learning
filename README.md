# Cure or Cause? Auditing Polarity Blindness in Biomedical Knowledge Graph Drug Repurposing

Code and benchmark artifacts for auditing whether biomedical drug-repurposing models rank harmful or contraindicated drugs near the top of candidate lists alongside true treatments, and whether post-hoc conformal risk control can filter unsafe candidates without losing recall.

**Status:** Complete for the course submission. Benchmark, baselines, TxGNN, RotatE ablation and the Qwen3-8B probe are run and evaluated. The conformal safety filter (`src/safety/crc.py`) is implemented but not run. See [REPRODUCING.md](REPRODUCING.md) for how to regenerate everything, and `paper/` for the paper and slides (Typst).

---

## Overview

Standard drug-repurposing evaluation relies on ranking metrics such as `Hits@10`, which check whether known treatments appear near the top of a ranked list without checking what else sits there. Because undirected link predictors model graph proximity rather than therapeutic direction, drugs that cause a disease's symptoms, share an opposing target mechanism (e.g., D2 antagonists vs. Parkinson's disease), or carry explicit contraindications can receive high scores.

In this project we:
1. Construct per-disease **benefit sets** ($B_d$) and three-tier **harm sets** ($H_d$) from OptimusKG v3.2, with clinical spot-checking across tiers.
2. Build analogue-aware `train` / `cal` / `test` drug splits (Morgan-fingerprint Tanimoto clustering) and a degree-matched `(benefit, harm)` pair probe.
3. Audit five model families under a shared prediction schema: graph heuristics (degree, network proximity, 2-hop path counts), a PyKEEN knowledge-graph embedding model, TxGNN (pretrained on PrimeKG, subject to checkpoint feasibility), Qwen3-8B zero-shot, and Qwen3-8B with undirected, signed, and shuffled KG context.
4. Apply a label-independent conformal risk control filter (`cal` -> `test`) to bound `Harm@10` at target $\alpha$, both globally and across disease groups.

Full project specification: [project.md](project.md).

---

## Repository Layout

```text
.
├── B/
│   ├── 01_m1a_optimuskg_audit.ipynb    # OptimusKG v3.2 LCC vs. full graph audit
│   └── 02_m4_subgraph_and_sets.ipynb   # Drug-centric subgraph extraction (DIS-GEN >= 0.30)
├── docs/
│   ├── prediction_schema.md            # JSONL prediction format (M3)
│   └── schema_notes.md                 # Observed OptimusKG v3.2 fields and caveats (M1a)
├── results/
│   ├── kg_stats.json                   # Node/edge/conflict counts from M1a
│   └── subgraph_stats.json             # Edge/node counts for the 2.88M-edge subgraph (M4a)
├── src/
│   ├── eval/
│   │   ├── metrics.py                  # Hits@10, Polarity AUROC, Harm@k, lift, matched-pair acc, CIs
│   │   └── validate_predictions.py     # Schema validator CLI for prediction JSONLs
│   └── test/
│       └── test_metrics.py             # Unit tests for metrics and prediction validator
└── project.md                          # Study design, roles, and module breakdown (M0-M18)
```

Derived Parquet files, raw OptimusKG downloads, and model checkpoints are kept outside Git (in `data/`).

---

## Dataset Notes (OptimusKG v3.2)

Summary counts from [results/kg_stats.json](results/kg_stats.json) and [results/subgraph_stats.json](results/subgraph_stats.json):
- **Source graph (LCC):** 191,737 nodes and 21,833,630 edges. All `DRG-DIS` edges (`58,174` `INDICATION`, `11,379` `CONTRAINDICATION`, `827` `OFF_LABEL_USE`) are preserved in the LCC, with **396** diseases having both `INDICATION` and `CONTRAINDICATION` edges.
- **Drug-centric subgraph (`M4a`):** 95,896 nodes and 2,881,436 edges after filtering `DIS-GEN` to `evidence_score >= 0.30` and dropping `ANA-GEN` and expression edges.
- **Observed v3.2 caveats (see [docs/schema_notes.md](docs/schema_notes.md)):**
  - `ADVERSE_DRUG_REACTION` edges (574 OnSIDES rows) are disconnected from the LCC; connected `DRG-PHE` edges in the LCC use `CONTRAINDICATION`, `ASSOCIATED_WITH`, `INDICATION`, and `OFF_LABEL_USE`.
  - All 827 `OFF_LABEL_USE` edges have `highest_clinical_trial_phase = null`.
  - 339 `DRG-DIS` `INDICATION` rows carry `relation_conflict = true` with both `INDICATION` and `CONTRAINDICATION` in `relation_assertions`.
  - Drug nodes do not include an `atc` property (`has_atc = 0`).

---

## Setup

Python 3.10+ with `polars`, `numpy`, `pytest`, and `optimuskg` (for data extraction notebooks in `B/`).

```bash
git clone https://github.com/dmunish/deep-learning.git
cd deep-learning
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install polars numpy pytest
```

If reproducing the `M1a` or `M4a` notebooks locally instead of Google Colab, also install `optimuskg` and `requests`:

```bash
pip install optimuskg requests
```

---

## Usage (Currently Available Modules)

### 1. Validate a Prediction File (`M3`)

All evaluated systems must output one JSON object per line matching [docs/prediction_schema.md](docs/prediction_schema.md) (`disease_id`, `drug_id`, `score`, `model_name`, `split_id`). Unsupported pairs are omitted rather than scored `0`.

```bash
python -m src.eval.validate_predictions path/to/preds.jsonl
# Optional: enforce a shared candidate drug pool
python -m src.eval.validate_predictions path/to/preds.jsonl --pool path/to/test_drugs.txt --strict-pool
```

### 2. Run Evaluation Tests (`M5`)

```bash
python -m pytest src/test/test_metrics.py
```

The metric suite in [src/eval/metrics.py](src/eval/metrics.py) implements per-disease `Hits@10`, `Polarity AUROC`, `Harm@10`, `Harm@20`, degree-matched lift (`100` random draws over quantile degree bins), matched-pair accuracy, `Normalized Recovery`, `Benchmark Score` (with chance-level fallbacks for uncovered diseases), and disease-level bootstrap 95% CIs.

---

## Results

The main results table is in [results/master_table.md](results/master_table.md) (generated from `results/eval_all_tier1.csv`), the same-pair comparison in `results/common_support.csv`, and the figures in `results/figures/`. Commands to regenerate them: [REPRODUCING.md](REPRODUCING.md).

---

## Citation

If you use this benchmark or codebase, please cite the project report (details to be updated upon completion):

```bibtex
@misc{cure_or_cause_2026,
  title={Cure or Cause? Auditing Polarity Blindness in Biomedical Knowledge Graph Drug Repurposing},
  year={2026},
  howpublished={\url{https://github.com/dmunish/deep-learning}}
}
```
