# Progress, Risks & Fallbacks (Phase 2)

*Last synced: 2026-12-20, branch `phase-2`, commit `5d85d9a`. Phase 1 blockers (Tier 2 cutoff, `DEC-006/009/010/013/014/015`, Gate 2 freeze of v1 sets) are resolved and archived in `docs/decisions.md` and git history.*

> **Scope (DEC-029):** OptimusKG-only labels on frozen v2.0; external tiers, ATC and v2.1 deferred. The SIDEKICK/WITHDRAWN and ATC rows below are therefore not blockers.

## 1. Active blockers and critical path

| Blocker | Impact | Owner | Resolution |
|---|---|---|---|
| **Frozen v2.0 is now local and verified; upload to Drive and Modal Volume still pending** (GPU results were produced elsewhere and merged) (gitignored; built earlier on CPU) | Every GPU task (M2.x, M3.5), prospective scoring | T2 | Locate the earlier build, or `python -m src.v2.benchmark.build --data-dir data --out-dir data/benchmark_v2` (about 2 min once `data/external/` is populated; `data/external/` is empty here, so the fetch step `python -m src.v2.benchmark.external_fetch all` may be needed, DrugCentral dump is 1.4 GB). Verify with `--verify`, then upload to Drive and the Modal Volume (M1.7). |
| **Modal prices and vLLM throughput are placeholders** (`GPU_USD_PER_HOUR`, `DEFAULT_THROUGHPUT`) | LLM budget estimate unreliable | T3 | Run `modal_probe preflight`; replace values with measured ones. |
| **HF gated access unverified** (Llama-3.1-8B-Instruct, TxGemma-27B) | M3.5 | T3 | Accept terms on the HF account; fallback `Qwen/Qwen3-32B` fp8 on L40S (noted in `modal_probe.py`). |
| **Phase 1 KGE checkpoints absent locally** | M0.1 | T3 | Pull from Drive; else mark deferred to M2.2 (allowed by plan). |
| **SIDEKICK and WITHDRAWN: fetchers written, not yet run on real data** | Tier coverage; plan's M1.1 | T2 | `make v2-external-extra`. SIDEKICK predicate names come from the paper and are unchecked against the TTL: run `external_fetch sidekick --inspect` first. WITHDRAWN comes from ChEMBL `drug_warning` (Charite site unreachable), so say so in the datasheet. ATC comes from the DrugCentral step. |
| **Label validity not established** | Headline claims rest on database labels; DrugCentral agreement is circular | EXTERNAL | Clinician review of `results/label_audit/expert_review_sample.csv` (verdicts blank). Say so in Limitations if it does not happen. |

## 2. Gate checklists

### Gate 1 (benchmark frozen)
- [x] Seven-file schema, mock fixture, builder, five splits, caliper matching, leakage suite (`src/v2/benchmark/`, `tests/v2/`)
- [x] CPU baselines on the real build (`results/v2_cpu_baselines/`)
- [x] External temporal check built (`results/prospective_cpu/`)
- [x] `v2.0` local copy verified (DEC-028); [ ] upload to Drive and Modal Volume (M1.7)
- [x] SIDEKICK and WITHDRAWN: documented gap in v2.0; optional v2.1 sensitivity build
- [ ] Trainers and harness smoke-tested on the real `v2.0` (they pass on mock)

### Gate 2 (experiments)
- [x] `epoch-bench` (`resume_ok: true`)
- [x] Stage 1 -> stage 2 (3 seeds) -> `results/decision_gate.json`: **negative** (`report_as_negative_or_partial`); ran at dim 128, 15 epochs
- [x] Heads ablation (RotatE, ComplEx; warm and cold-drug-tanimoto), 1 seed
- [x] Two-tower variants on cold-drug-tanimoto, 3 seeds
- [ ] Diagnostics (M2.6)
- [ ] LLM probe `results/llm_probe/` (3 models x 6 regimes)
- [x] KEGG signed-path baseline (M3.3)

### Gate 3 (paper)
- [ ] All `#todo` markers in `paper_v2/paper.typ` resolved (Sec. 8, Sec. 9 deep rows, Limitations, abstract headline)
- [ ] Figures from locked CSVs (M4.1)
- [ ] Citation audit and anonymity checklist (M4.4)
- [ ] `make paper-v2` builds; CPU commands in the overview reproduce

## 3. Fallback triggers
* **Epoch time too high** (a 40-epoch cell over about 20 min on L4): drop `--dim` to 128 and `--epochs` to 25-30; run a 10-12 cell stage 1 subset (uniform, anchor global vs indonly, alpha 0.15 and 0.50 for contra global/indonly, degree, pu); keep the 3 seeds only for the promoted cells.
* **Decision gate negative (this is the current state):** stop spending on the curriculum loss; the paper leads with mechanism, shortcut audit and prospective test. Report the grid at its real budget (15 epochs, dim 128, 3 seeds only for 5 promoted + 6 proposed cells) as a limitation.
* **Modal budget tight:** drop the 27B model first, then reduce `--n-pairs`; keep the name-masked regime (the main control) for every model that runs.
* **TxGemma access not granted by the time the run starts:** substitute `Qwen/Qwen3-32B` fp8 and say so.
* **Phase 1 checkpoints unobtainable:** defer M0.1 to M2.2 as the plan allows.
* **Time runs short, cut in this order:** M2.7 BioPathNet, extra splits beyond warm and cold-drug-tanimoto, ComplEx on non-promoted cells, template-sensitivity runs, third LLM model.

## 4. Backlog

| Area | Gap | Owner |
|---|---|---|
| PrimeKG contraindication-negatives baseline | Not reproduced; `contra_global_*` is the closest control. Say so, do not claim a reproduction. | T1 |
| Citations | Entries with "Authors omitted"; Lozano id; POLAR; EviAlign removed (not found). | ANY |
| Cosmetic | `to_markdown` prints `n_diseases` as `150.000±0.000` for GBDT rows. | ANY |
| UMAP and ATC splits | True versions need `umap-learn` and `atc.csv`. | T2 |
| Untracked prediction files | `results/preds/kge_*_seed42.jsonl`, `txgnn.jsonl`, `results/preds_baselines/` are large; decide whether to ignore or keep on Drive. | ANY |
| Reproducibility | Pin vllm, modal, torch versions after the smoke test; run `make reproduce`. | ANY |
