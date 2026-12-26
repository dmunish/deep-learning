# Architecture

## Data flow

```
OptimusKG (Dataverse) ──► hub subgraph ──► data/processed/subgraph ─┐
external sources (config/sources.yaml) ─► hub fetch ─► data/external ─┼─► hub build ─► data/releases/<v>/ (+ manifest)
config/benchmark.yaml (label_sources, build settings) ────────────────┘                    │
                                                                                            ▼
                         polarity.experiments / models / eval  ──►  results/<v>/…  ──►  plan/ledger.yaml ──► docs/status/
                                                                                            └─────────────► paper/
```

A release is a pure function of its config and its hashed inputs. Results sit under the release they were computed
on, so the data a number came from is part of its path.

## Package

| Package | Responsibility | Depends on |
|---|---|---|
| `polarity.core` | `config` (YAML loader), `paths` (all locations, env overrides), `schemas` (the 7-file contract), `taxonomy` (edge classification rules) | nothing |
| `polarity.data` | `hub` (CLI), `subgraph`, `sources` (fetchers), `inputs` (label join), `build`, `splits`, `matching`, `features`, `leakage`, `datasheet`, `label_audit`, `external_check`, `mock` | core |
| `polarity.eval` | `harness` (per-tier, per-disease metrics), `shortcut` (matched and within-drug polarity), `stats` (bootstrap, permutation, BH), `decision_gate` (pre-registered), `predictions` (JSONL schema), `cli` | core |
| `polarity.models` | `kge` (RotatE/ComplEx, negative sampling, losses, trainer, grid), `twotower`, `symbolic` (KEGG signed paths), `llm` (masking, regimes, scoring, probe script) | core, eval |
| `polarity.experiments` | one module per study: baselines, symbolic, temporal test (CPU and deep), mechanism, Phase 1 audit | core, data, eval, models |
| `polarity.reporting` | figures and tables from result files | core |
| `polarity.tracking` | renders `plan/` into `docs/status/` and validates it | core |

Dependencies point downward only: `core` imports nothing from the other packages, and `models` never imports
`experiments`.

## The benchmark contract

Seven files per release (`polarity/core/schemas.py` is the authority): `triples`, `nodes`, `labels_safety`,
`matched_pairs`, `drug_features`, `disease_features`, `manifest.json` (+ `target_vocab.json`). Key rules:
unknown is never treated as safe; pairs labelled both benefit and harm are excluded from every denominator; degree
is computed per split from training edges only; drug-drug edges are excluded; automated leakage checks must pass for
a build to count.

## Evaluation principle

Headline polarity AUROC is never the only claim. Each result also reports polarity matched on the drug covariates
that can fake it (degree, number of training contraindications, number of training indications) and within-drug
polarity (the same drug, a disease where it helps versus one where it harms). Disease-blind priors pass through the
same code and set the floor a model must beat.
