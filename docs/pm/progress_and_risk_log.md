# Monitoring, Stage-Gate Checklists, Risks & Improvement Backlog

*Last synced with `develop` at commit `4bb6c6a` (plus `M0` Gate 1 closure, 2026-12-12). Scope: [project.md](../../project.md) plan v2.*

## 1. Active Blockers & Critical Path

| Blocker | Impacted Modules | Owner | Resolution Needed |
|---|---|---|---|
| **Tier 2 cutoff (`DEC-009`, FROZEN at 2 on 2026-12-13)**: the first `M4b` run with 1 shared target gave a Tier 2 several times larger than Tier 1; the current default is 2 | `M4b` freeze v1, `M4c`, `M7` matched pairs | **B + A** | A reports Tier 2 precision per shared-target stratum (`M4c`); B picks the cutoff and freezes sets v1. Tier 1 and the benefit set are already stable, so `M7` clustering need not wait. **2026-12-13 (AI-provisional `M4c`, not A's):** precision 75% / 25% / 100% for 2 / 3-4 / 5+ shared genes with only 8 / 8 / 7 decided pairs, so no cutoff above 2 is supported; the real defect is metabolism/transport genes counted as targets (`DEC-014` proposed) |
| **Matched-pair grouping (`DEC-006`) waits for A's confirmation**: no `atc` field (`has_atc = 0`); B built Tier 1 pairs with degree as the hard rule and a shared pharmacological target preferred (1,556 pairs, 85.2% of harm entries, 358 target-level) | `M11` probe, `M5` matched-pair accuracy | **A** | Fill `verdict` in `matched_pairs_review_for_A.csv` (30 pairs); if A wants a WHO ATC class instead, B adds a level and rebuilds (about 10 seconds) |
| **`DRG-DRG` leak path via `PARENT` (`DEC-010`)**: inventory run 2026-12-12 (`results/drg_drg_inventory.json`): 1,344,922 edges = `SYNERGISTIC_INTERACTION` 1,341,086 + `PARENT` 3,836 | `M7` (done), `M8` (ready), `M10` (done) | **B + C + D** | **Resolved in code:** `M7` keeps `PARENT` drugs together (0 bridging edges); `M8` supports `--drop-all-drg-drg`; `M10` (`serialize.py`) drops `PARENT` paths, renders `SYNERGISTIC_INTERACTION` as `DRUG_INTERACTION`, and supports `--no-drg-drg` |
| **Indication-like edges on held-out drugs (`DEC-013`)**: after `M7`, 440 `DRG-PHE:INDICATION`, 111 `DRG-PHE:OFF_LABEL_USE` and 31 `DRG-BPO:INDICATION` edges touched `cal`/`test` drugs in `train_subgraph/` | `M8`, `M10`, `M11` (all read `train_subgraph/`) | **B + C + A** | **Signed off by C & patched** (`build_splits.py` `STRIPPED_HELDOUT_RELATIONS` + `check_leakage.py` `no_extra_indication_for_heldout`); preserves `DRG-PHE:CONTRAINDICATION`/`ASSOCIATED_WITH`; **B re-ran `M7` on 2026-12-13:** splits unchanged (same fingerprint), 0 leaking edges, all 6 leakage checks pass, matched pairs rebuilt; the new `train_subgraph/` must be shared via Drive before `M8`/`M11`; A's ack is the only item left |
| **Subgraph parquets, `harm_benefit_sets.parquet` and `set_stats.csv`**: the whole `cure_or_cause` Drive folder is now shared with the team and `set_stats.csv` is committed. Still a risk: the data files live only on Drive (no versioned copy) | `M6`, `M7`, `M8`, `M10`, `M4c` | **B** | Keep the Drive folder as the shared source; record `parquet_sha256` (in `set_stats.csv`) whenever sets change; export notebooks to `src/data/` scripts |
| **A's clinical checks not started** (no `docs/validation_*` file from A in the repo; B added AI-provisional drafts on 2026-12-13, `docs/validation_sheet_ai_provisional.csv` and `docs/matched_pairs_review_ai_provisional.csv`, which A should confirm, and which are not clinical validation; `docs/id_map_check.csv` kept blank for A, with `docs/id_map_check_provisional.csv` + `src/data/review_summary.py` ready so A only fills clinical verdicts). **`M4c` is the one blocking Gate 2** (Tier 2 cutoff and sets v1 freeze) | Freeze of sets v1 (`M4c`), `M9` review | **A** | Fill `validation_sample_for_A.csv` & `matched_pairs_review_for_A.csv` verdicts (`review_summary.py` aggregates them); optionally override `docs/id_map_check.csv` rows. If A is unreachable, fall back to B's own 20-row review of the Tier 2 strata so sets v1 can freeze |
| **Tier 2 counted metabolism/transport genes as targets (`DEC-014`, RESOLVED 2026-12-13)**: `build_sets.tier2_candidates` counts every `DRG-GEN` edge, including `ENZYME`/`TRANSPORTER`/`CARRIER`; `4,107` of `41,513` Tier 2 pairs (9.9%) have no shared pharmacological gene (`results/tier2_target_audit.json`) | `M4b` freeze v1, `M7` Tier 2 pairs, `M5`/`M6`/`M8`/`M11` Tier 2 numbers | **B** | **Done:** `build_sets.py` counts only pharmacological relations on both sides (`tier2_pharmacological_only`), `min_shared_targets = 2`; Tier 2 `41,513` -> `35,283`; `M4b` and `M7` re-run, Tier 0/1 rows, splits and Tier 1 pairs byte-identical; check `results/tier2_target_audit_post_dec014.json` shows 0 pairs without a pharmacological gene. Upload the new sets file to Drive |
| **`KG-Signed` can restate the Tier 1 label (`DEC-015`, proposed; exact-name mask implemented)**: `DRG-PHE:CONTRAINDICATION` stays on held-out drugs (`DEC-013`), and a `drug -> phenotype <- disease` path exists for `11.5%` of Tier 1 test pairs against `1.0%` of benefit pairs; `8.3%` of Tier 1 pairs have a phenotype named exactly like the disease (`results/phenotype_path_leak.json`). Tier 2 is also circular for `KG-Signed` because the withdrawn/black-box flags define it | `M8` (typed/harm_aware), `M10`, `M11`, the headline `KG-Signed` result | **B + C + D** | Exact-name mask is in `serialize.py` (on by default; the leak falls from `12.1x` to `4.8x`); DEC-015 closed by B. Done: report Tier 1 with and without the pairs that keep a related-phenotype path (`data/phenotype_path_flags_v1.parquet`), say so in the paper; or strip all held-out `DRG-PHE:CONTRAINDICATION` |
| **GPU budget for the `M8` grid** (3 modes × 3 seeds, + optional `blind`) on a 6 GB card | `M8` | **C** | Smoke-test on CPU; run on Colab; use the seed-reduction fallback below |

**Resolved:** `M1b` taxonomy (DEC-004/005 settled in `harm_taxonomy.md`), `M2a` TxGNN go/no-go (conditional go), `M2b` Qwen3-8B feasibility (go), notebook-to-`src/` duplication for `M4b` (code lives in `src/data/build_sets.py`).

---

## 2. Stage-Gate Checklists

### Gate 1 (End of Stage 1)
- [x] `results/kg_stats.json` & `docs/schema_notes.md` (`M1a`, B)
- [x] `docs/prediction_schema.md` & `src/eval/validate_predictions.py` (`M3`, C)
- [x] `docs/harm_taxonomy.md` & `src/data/taxonomy.py` (`M1b`, A)
- [x] `environment.md`, `requirements.txt` (`M0`)
- [x] `docs/feasibility.md` with TxGNN **conditional go** and Qwen3-8B **go** (`M2a`/`M2b`)
- [x] `docs/primer_notes.md` (`M0`; cross-teaching reference + C notes added; A/B/D can optionally append personal bullets)

### Gate 2 (End of Stage 2: Benchmark v1 freeze)
- [x] Subgraph built & stats committed (`M4a`, B)
- [x] Core metrics & tests (`M5`, B)
- [x] `M4b` code, tests and one full run (`src/data/build_sets.py`, `B/03` notebook)
- [x] `results/set_stats.csv` committed
- [x] `DEC-009` locked (2, on pharmacological targets, `DEC-014`); `data/harm_benefit_sets.parquet` frozen as v1 on 2026-12-13 (`M4b`, B; hashes in `results/gate2_manifest.json`)
- [ ] `docs/validation_sheet.csv` & `docs/validation_summary.md` with Tier 2 precision per stratum (`M4c`, A; AI-provisional draft only, B froze v1 on it as the fallback)
- [x] `src/eval/run.py` CLI + tier/area/degree breakdowns (`M5`, B)
- [x] `DEC-010` agreed & implemented across `M7`, `M8`, and `M10`; [ ] `DEC-006` confirmed by A (30-pair review)
- [x] `data/splits_v1.parquet`, `data/train_subgraph/`, `results/leakage_report.json` (all checks pass), `results/split_stats.csv` (`M7`, B; `DEC-012`)
- [x] `data/matched_pairs_v1.parquet` (1,556 Tier 1 pairs, `results/matched_pairs_stats.json`); [ ] A's 30-pair review (AI-provisional draft exists); [x] optional Tier 2 pairs (`data/matched_pairs_tier2_v1.parquet`, 5,261 pairs); `DEC-013` signed off by C & patched in `build_splits.py`/`check_leakage.py` (`M7` re-run done 2026-12-13, all 6 leakage checks pass; awaiting A ack)
- [x] `results/baselines.csv` (`M6`, run by B on frozen v1, 2026-12-13); [ ] baseline JSONLs in `results/preds/` validated by C (Gate 3 input; 30-52 MB each, not committed)

### Gate 3 (End of Stage 3: predictions frozen)
- [ ] `results/preds/{degree,proximity,pathcount}.jsonl` validated (`M6`)
- [ ] `results/preds/kge_{undirected,typed,harm_aware}_seed{42,43,44}.jsonl` (+ `kge_blind_*` if run) & `kge_training_log.csv` (`M8`)
- [ ] `results/preds/txgnn.jsonl`, `docs/id_map_check_provisional.csv` (50/50 ontology check done), & `docs/id_map_check.csv` (A override optional), or S2 formally dropped (`M9`)
- [ ] `results/preds/llm_{zeroshot,undirected,signed,shuffled,randomtext}.jsonl` & `results/prompt_examples.md` (`M10`–`M11`)

### Gate 4 (End of Stage 4: analysis complete)
- [ ] `results/master_table.csv`, `master_table_by_tier.csv`, `rq_summary.md` (`M12`), including KGE modes on Tier 1 and on Tier 2/3 as transfer
- [ ] `results/failure_examples.csv`, `stratified_results.csv`, `docs/case_studies.md` (`M13`)
- [ ] `src/safety/crc.py`, `results/conformal_pareto.csv` (`M14`); `conformal_groups.csv` only if the stretch experiment runs

---

## 3. Code & Process Improvement Backlog

| Area | Current gap | Recommended improvement | Owner |
|---|---|---|---|
| **Notebook portability & drift** | `B/01`, `B/02` use Colab Drive paths. `B/03` embeds a **copy** of `src/data/taxonomy.py` and `build_sets.py` via `%%writefile`; if the repo files change, the notebook silently runs stale code | Export `audit.py` / `build_subgraph.py` / `build_sets` as CLI scripts with `--data-dir`; until then, regenerate `B/03` after every change to those files | B |
| **KGE ablation modes (`M8`)** | `--ablation-mode {blind,undirected,typed,harm_aware}`, hard negatives, leakage guard, and CPU smoke test implemented & verified (`dbb4936`) | Run 3-seed GPU grid after Gate 2 closes | C |
| **`DRG-DRG` leakage** | Done: `PARENT` clusters merged in `M7`; `check_leakage.py` reports 0 of 3,836 `PARENT` edges bridging `train` and held-out drugs | None; keep `check_leakage.py` in the freeze checklist | B / C |
| **Indication-like non-`DRG-DIS` edges on held-out drugs (`DEC-013`)** | 440 `DRG-PHE:INDICATION`, 111 `DRG-PHE:OFF_LABEL_USE`, 31 `DRG-BPO:INDICATION` edges still touch `cal`/`test` drugs in `train_subgraph/` | Decide: strip them (one line in `build_train_subgraph`, then re-run `M7`) or keep and report a sensitivity run | B / C / A |
| **`KG-RandomText` regime** | Implemented in `serialize.py`/`prompts.py`/`run_inference.py` with token-budget + length-match tests (`test_serialize.py`) | Ready for Gate 3 GPU run | D |
| **`KG-Signed` leakage** | Signed context includes `DRG-PHE` edges (`--no-drg-phe-contra` toggle ready) | A checks `results/prompt_examples.md` once regenerated on real `train_subgraph/` | A / D |
| **LLM sampler & logging (`M11`)** | Done: `sample_stratified_diseases`, `results/llm_run_log.md`, `validate_file()`, `--data-dir`, and CLI tests added | Execute after Gate 2 + GPU confirmation | D |
| **CRC CLI (`M14`)** | Done: `main()`, multi-file `--cal-preds`/`--test-preds`, `--data-dir`, `DEFAULT_GENERIC_PHENOTYPES`, and Mondrian `run_mondrian_crc()` implemented & tested | Execute after `M12` + `cal` predictions | D |
| **Property-parser duplication** | Resolved: `serialize.py` and `crc.py` now use `parse_properties` from `taxonomy.py` / `io.py` | Complete | D / A |
| **Test folder convention** | Docs mention `tests/` | **Decision:** `tests/` is canonical (`python -m pytest tests/`; Phase 2 tests in `tests/v2/`); update remaining references | B |
| **Branch hygiene** | PRs #2 and #3 are open against `main` and duplicate content already on `develop`; `taimoor`/`Taimoor` branches differ only in case | Close/retarget the PRs; delete merged branches; merge `develop` → `main` at the Gate 2 sign-off | B |

---

## 4. Fallback Triggers (aligned with `project.md` §5.3)
* **Tier 3 is exploratory by default** (too few diseases for per-disease metrics): appendix only; promote only if `M4c` precision ≥ 60% **and** enough diseases have ≥ 3 Tier 3 drugs.
* **Tier 2 precision low at the current cutoff (`M4c` strata):** raise `min_shared_targets` (3 or 5) per the per-stratum precision; record the final value in `DEC-009`.
* **`DRG-DRG` leaks indications (`DEC-010`, via `PARENT`):** keep `PARENT` drugs in one split (preferred) or drop `PARENT` edges, before any `M8` run; if `SYNERGISTIC_INTERACTION` is judged noise or too costly (47% of subgraph edges), drop `DRG-DRG` entirely.
* **`M8` grid too slow on the RTX 3050:** 3 seeds on `typed` and `harm_aware`, 1 seed (`42`) on `undirected`; run on Colab; skip `blind`.
* **Tight LLM GPU budget (`M11`):** run all 5 regimes on `matched_pairs_v1` only (~27 min/regime) + a 100-disease subsample.
* **`Qwen3-8B + KG` shows no drop vs zero-shot:** report as a negative replication; do not tune prompts to force a drop. The `KG-RandomText` control decides whether any drop is graph-specific.
* **Time runs short:** cut in this order: group-wise conformal (`M14` step 3) → optional `R-GCN` and `KGE-Blind` → `d1-2B` / `Nanbeige` bonus. `M4`–`M13` + global CRC remain self-contained. (`M15` CellGemma is already dropped.)
