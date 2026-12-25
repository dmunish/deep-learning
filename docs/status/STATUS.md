# Status - Phase 3 - one authoritative data build, rerun everything, write the paper

*Generated from `plan/plan.yaml`. Do not edit.*

Updated 2026-12-25. done 8, todo 24, blocked 1.

## Gates

| Gate | Done | Tasks |
|---|---|---|
| **G1** Data frozen (release 1.0 built, verified, published) | 2/7 | D1, D2, D3, D4, D5, D6, D7 |
| **G2** Experiments rerun on release 1.0 | 0/10 | X1, X2, X3, X4, X5, X6, X7, L1, L2, L3 |
| **G3** Paper and talk | 0/5 | P1, P2, P3, P4, P5 |
| **GE** Engineering base | 4/6 | E1, E2, E3, E4, E5, E6 |

## Can start now

- **E5** Pin the environment (locked requirements) and document setup (any, ~1 h, cpu)
- **E6** Stamp every result file with the release manifest hash, and fail tests when it is missing (any, ~2 h, cpu)
- **E7** Retire the old branches; open the PR that replaces main with this tree (any, ~1 h, cpu)
- **D3** Decide which label sources enter release 1.0 and enable them in config/benchmark.yaml, with a drug and disease mapping coverage report per source (T2, ~2 h, cpu)
- **D4** Install umap-learn and enable the real UMAP and ATC splits (T2, ~0.5 h, cpu)
- **X8** Re-score the saved Phase 1 predictions with the strict metrics on Phase 1's own test set (T3, ~2 h, cpu)
- **L1** Hugging Face access, Modal preflight, replace placeholder prices and throughput in config/llm.yaml (T3, ~1.5 h, modal)
- **P4** Citation audit and anonymity checklist (any, ~2 h, cpu)

## Engineering

| ID | Task | Owner | Status | Est. h | Where | Depends on |
|---|---|---|---|---|---|---|
| E1 | One package, central config, archive of Phase 1, results keyed by release | any | DONE | 0 | cpu |  |
| E2 | Plan and metrics tracking from one source of truth | any | DONE | 0 | cpu |  |
| E3 | Data hub (status, fetch, build, verify, lock, pull, publish) with tests | any | DONE | 0 | cpu |  |
| E4 | CI runs tests and the tracking check | any | DONE | 0 | cpu |  |
| E5 | Pin the environment (locked requirements) and document setup | any | TODO | 1 | cpu | E3 |
| E6 | Stamp every result file with the release manifest hash, and fail tests when it is missing | any | TODO | 2 | cpu | E3 |
| E7 | Retire the old branches; open the PR that replaces main with this tree | any | TODO | 1 | cpu | E4 |
| E8 | Host the subgraph with the release (hub publish and pull --subgraph, hash-checked) so the pipeline does not depend on Harvard Dataverse | any | DONE | 0 | cpu |  |

## Data

| ID | Task | Owner | Status | Est. h | Where | Depends on |
|---|---|---|---|---|---|---|
| D1 | Check the subgraph input against the build rules and pin its hashes (the OptimusKG download is blocked, see D8) | T2 | DONE | 1 | cpu |  |
| D8 | Rebuild the subgraph from OptimusKG once Harvard Dataverse is back and compare it with the pinned copy | T2 | BLOCKED | 1 | cpu |  |
| D2 | Fetch external sources: DrugCentral dump (contraindications, ATC), SIDER, SIDEKICK, ChEMBL withdrawn | T2 | DONE | 2 | cpu |  |
| D3 | Decide which label sources enter release 1.0 and enable them in config/benchmark.yaml, with a drug and disease mapping coverage report per source | T2 | TODO | 2 | cpu | D2 |
| D4 | Install umap-learn and enable the real UMAP and ATC splits | T2 | TODO | 0.5 | cpu | D2 |
| D5 | Build release 1.0 with the hub; all leakage checks must pass; regenerate the datasheet | T2 | TODO | 1 | cpu | D1, D3, D4 |
| D6 | Independent label check: OptimusKG contraindications against SIDEKICK (built from FDA labels) and the clinician sample | T2 | TODO | 2 | cpu | D5 |
| D7 | Lock external inputs, commit the manifest, upload release 1.0 to GitHub and the Modal volume | T2 | TODO | 1 | cpu | D5 |

## Experiments

| ID | Task | Owner | Status | Est. h | Where | Depends on |
|---|---|---|---|---|---|---|
| X0 | Pilot study on the OptimusKG-only build (grid, heads, proposed loss, two-tower, decision gate, CPU baselines, temporal test) | T1 | DONE | 0 | cpu |  |
| X1 | Epoch benchmark and stage 1 grid on release 1.0 with the full preset (30+ epochs, dim 256) | T1 | TODO | 4 | modal | D7 |
| X2 | Stage 2 (3 seeds) for promoted cells, the proposed loss and the heads ablation | T1 | TODO | 5 | modal | X1 |
| X3 | Decision gate on the new runs (rule unchanged) | T1 | TODO | 0.3 | cpu | X2 |
| X4 | Two-tower variants, 3 seeds | T1 | TODO | 1 | colab | D7 |
| X5 | CPU baselines, KEGG baseline and temporal test on release 1.0 | T3 | TODO | 1.5 | cpu | D7 |
| X6 | Score the deep models on the temporal test (checkpoints kept this time) | T3 | TODO | 1 | colab | X2, X4 |
| X7 | Diagnostics plots (loss per stream, norm vs degree, score vs contraindication count, polarity drift) | T1 | TODO | 1.5 | cpu | X2 |
| X8 | Re-score the saved Phase 1 predictions with the strict metrics on Phase 1's own test set | T3 | TODO | 2 | cpu |  |

## LLM probe

| ID | Task | Owner | Status | Est. h | Where | Depends on |
|---|---|---|---|---|---|---|
| L1 | Hugging Face access, Modal preflight, replace placeholder prices and throughput in config/llm.yaml | T3 | TODO | 1.5 | modal |  |
| L2 | Run the probe: models x 6 regimes with the name-masked control | T3 | TODO | 2 | modal | L1, D7 |
| L3 | Analyze the probe and make the masked-versus-unmasked figure | T3 | TODO | 1 | cpu | L2 |

## Paper

| ID | Task | Owner | Status | Est. h | Where | Depends on |
|---|---|---|---|---|---|---|
| P1 | Make the paper read its numbers from result files (no typed numbers) | any | TODO | 3 | cpu | X3, X5 |
| P2 | Rewrite around the shortcut story: mechanism, strict metrics, gate outcome, temporal test, pilot labelled as pilot | any | TODO | 4 | cpu | P1 |
| P3 | Final figures from locked results | any | TODO | 1.5 | cpu | X7, L3 |
| P4 | Citation audit and anonymity checklist | any | TODO | 2 | cpu |  |
| P5 | Slides for the course presentation | any | TODO | 3 | cpu | P2 |

Total estimated hours still open: 45.8
