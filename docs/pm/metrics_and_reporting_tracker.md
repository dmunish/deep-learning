# Metrics & Experimental Reporting Ledger

> **STRICT ANTI-HARDCODING POLICY:**  
> **Never** type estimated, remembered, or placeholder numbers into any cell below as if they were real results.  
> - Real metrics may **only** be populated by quoting exact values printed by scripts in `src/eval/` or saved in `results/*.json` / `results/*.csv`.  
> - Every uncomputed metric **must** remain `PENDING (<artifact path>)`.

---

## 0. Phase 2 verified metrics (CPU, real data; all other Phase 2 numbers are `PENDING`)

*Synced 2026-12-20. Every value below is copied from the cited file.*

| Artifact | Metric | Value | Source |
|---|---|---|---|
| Warm split, 1,258 diseases | Polarity AUROC: `degree_prior` / `ind_count_prior` | `0.333` / `0.944` | `results/v2_cpu_baselines/table.md` |
| Warm split | `ind_count_prior` polarity after matching on indication count (`sc_matched_n_ind`) | `0.522` | same |
| `cold_drug_tanimoto`, GBDT, 150-disease subsample, 3 seeds | Polarity AUROC: `gbdt_ind_only` / `gbdt_contra_neg` | `0.445±0.012` / `0.548±0.006` | same |
| `cold_drug_tanimoto`, GBDT | Harm@10: `gbdt_ind_only` / `gbdt_contra_neg` | `0.099±0.004` / `0.075±0.005` | same |
| Warm, GBDT | Within-drug polarity: `ind_only` / `contra_neg` | `0.677±0.015` / `0.649±0.030` | same |
| KEGG signed-path baseline (35,751 edges) | Polarity AUROC: warm / `cold_drug_tanimoto` | `0.494` / `0.570` | `results/symbolic_cpu/summary.json` |
| Synthetic mechanism, rho 2.0, 8 seeds | `joint_contra` polarity / degree-matched / oracle-matched | `0.710±0.021` / `0.600±0.021` / `0.507±0.042` | `results/mechanism/synthetic_sweep_v2.md` |
| Prospective (Open Targets 25.03 -> 26.06) | Newly flagged drugs (withdrawn / boxed) / delta pairs | `92` / `59` / `6,908` | `results/prospective_cpu/summary.json` |
| Prospective, warm | Harm AUROC `gbdt_ind_only` / `gbdt_contra_neg` (cluster-bootstrap 95% CI) | `0.502` (0.487-0.522) / `0.501` (0.486-0.520) | same |
| Prospective, warm | Harm AUROC `degree_prior` (CI) | `0.477` (0.449-0.492) | same |
| Label audit | DrugCentral agreement with contraindication labels (circular, not validation) | `0.9865` (0.9841-0.9885) | `results/label_audit/label_audit.json` |
| Phase 1 artifact check | Trained Phase 1 KGE checkpoints present / raw LLM score files present | `no` / `all 5 regimes` | `results/phase1_diagnostics/artifact_check.json` |
| Decision gate (baseline `contra_global_static_a0.50` vs `proposed_a0.50_lc0.5`, 3 seeds) | Mean paired diff: Hits@10 / polarity AUROC / within-drug / harm@10; verdict | `-0.0211` / `-0.0487` / `-0.1749` / `+0.0114`; `report_as_negative_or_partial` (all 4 checks false) | `results/decision_gate.json` |
| KGE epoch benchmark | seconds per epoch / training bg triples | `81.6` / `1,464,843` | `results/neg_sampling_grid/epoch_bench.json` |
| Grid run config | dim / epochs / batch / patience | `128` / `15` / `8192` / `4` | `results/neg_sampling_grid/stage2/*/result.json` |
| Stage 2 / proposed per-cell means, heads, two-tower | see the CSVs; not yet transcribed here | `PENDING transcription` | `results/neg_sampling_grid/*/grid_seed_summary.csv`, `results/kge_heads/heads_results.csv`, `results/twotower/*/result.json` |
| LLM probe, deep-model prospective rows | all metrics | `PENDING (results/llm_probe, results/prospective_*)` | not run |

*Sections 1-2 below describe the frozen Phase 1 benchmark (v1) and stay valid for it.*

---

## 1. Verified Dataset & Subgraph Metrics (Observed in `results/`)

Source files verified in repo: [kg_stats.json](../../results/kg_stats.json), [subgraph_stats.json](../../results/subgraph_stats.json).

| Metric | Observed Value | Source File |
|---|---|---|
| OptimusKG version & graph | `3.2` (`largest_connected_component`) | `results/kg_stats.json` |
| Total LCC nodes / edges | `191,737` / `21,833,630` | `results/kg_stats.json` |
| `DRG-DIS` edges (`INDICATION` / `CONTRAINDICATION` / `OFF_LABEL_USE`) | `58,174` / `11,379` / `827` | `results/kg_stats.json` |
| `DRG-DIS` internal `INDICATION` vs `CONTRAINDICATION` conflicts | `339` | `results/kg_stats.json` |
| Diseases with `INDICATION` / `CONTRAINDICATION` / **both** | `2,327` / `504` / **`396`** | `results/kg_stats.json` |
| Drug flags (`black_box_warning` / `withdrawn` / `is_approved` / `has_smiles` / `has_atc`) | `870` / `221` / `3,999` / `9,881` / `0` | `results/kg_stats.json` |
| `DRG-PHE` LCC relations (`CONTRAINDICATION` / `ASSOCIATED_WITH` / `INDICATION` / `OFF_LABEL_USE`) | `8,278` / `3,677` / `1,028` / `201` | `results/kg_stats.json` |
| OnSIDES `ADVERSE_DRUG_REACTION` full-graph edges / `DIS-PHE` overlap | `574` / `0` | `results/kg_stats.json` |
| Drug-centric subgraph `DIS-GEN` cutoff | `evidence_score >= 0.3` | `results/subgraph_stats.json` |
| Drug-centric subgraph nodes / edges | `95,896` / `2,881,436` | `results/subgraph_stats.json` |

---

## 2. Benchmark v1 & Validation Metrics (Pending Gate 2)

| Artifact | Metric / Field | Value | Status |
|---|---|---|---|
| `results/set_stats.csv` | Benefit pairs / drugs / diseases | `57,835` / `9,909` / `2,327` | Observed (`min_shared_targets=2`, `min_shared=3`, `min_overlap=0.30`) |
| `results/set_stats.csv` | Conflicts removed (`INDICATION` vs `CONTRAINDICATION`) / cross-set conflicts | `339` / `0` | Observed |
| `results/set_stats.csv` | Tier 1 pairs / drugs / diseases | `11,379` / `1,260` / `504` | Observed |
| `results/set_stats.csv` | Tier 2 pairs / drugs / diseases (after `min_shared_targets=2`) | `35,283` / `533` / `755` | Observed (sets v1, 2026-12-13); cutoff `2` frozen on pharmacological targets (`DEC-009`, `DEC-014`); first run was `41,513` / `645` / `779` |
| `results/set_stats.csv` | Tier 2 pairs before the shared-target filter (pharmacological count) / pairs the first run's all-gene rule keeps at cutoff 2 / pairs dropped by `DEC-014` | `69,222` / `41,513` / `6,230` | Observed (first run, all genes counted: `87,395` before the filter) |
| `results/set_stats.csv` | Tier 2 shared-target histogram (`1` / `2` / `3` / `4` / `5-9` / `10+`) | `33,939` / `16,037` / `5,343` / `1,942` / `6,245` / `5,716` | Observed (sets v1, pharmacological count; first run was `45,882` / `18,951` / `6,926` / `2,750` / `6,921` / `5,965`; pairs with exactly 1 shared target are excluded) |
| `results/set_stats.csv` | Tier 3 pairs / drugs / diseases | `936` / `740` / `32` | Observed; exploratory appendix only |
| `results/set_stats.csv` | Diseases with benefit and Tier 1 / with ≥ 3 of each | `396` / `247` | Observed |
| `results/set_stats.csv` | Diseases with ≥ 3 benefit and ≥ 3 of Tier 2 / Tier 3 | `647` / `16` | Observed |
| `results/set_stats.csv` | Harm pairs (any tier) / pairs in more than one tier | `53,823` / `35` | Observed |
| `results/set_stats.csv` | `harm_benefit_sets.parquet` sha256 | `7bdf41e4…d87cf` (full hash in the CSV) | Observed; confirms which parquet the stats describe |
| `docs/validation_summary.md` | Clinical precision: `INDICATION`, Tier 1, **Tier 2 per shared-target stratum (2 / 3–4 / 5+)**, Tier 3 | `PENDING (M4c)` | A to fill from `validation_sample_for_A.csv`; decides `DEC-009`. An AI-provisional draft (`docs/validation_summary_ai_provisional.md`) exists but is not A's and is not quoted here |
| `results/split_stats.csv` | Drugs in `train` / `cal` / `test` (seed 42, 60/20/20 of assignable drugs, `train_only` policy) | `12,898` / `2,426` / `2,423` | Observed |
| `results/split_stats.csv` | Clusters total / largest cluster (drugs, % of all drugs) | `11,238` / `192` (`1.08%`) | Observed |
| `results/split_stats.csv` | Drugs with / without a usable SMILES; forced `train`-only drugs | `9,881` / `7,866`; `5,627` | Observed |
| `results/split_stats.csv` | Eligible diseases in `cal` / `test`, Tier 1 (all / with >= 3 benefit and >= 3 harm) | `188` / `187` (`77` / `84`) | Observed |
| `results/split_stats.csv` | Eligible diseases in `cal` / `test`, Tier 2 (all / >= 3 each) | `532` / `605` (`312` / `405`) | Observed (sets v1; before `DEC-014`: `549` / `626` (`332` / `423`)) |
| `results/split_stats.csv` | Eligible diseases in `cal` / `test`, Tier 3 (all / >= 3 each) | `11` / `11` (`1` / `4`) | Observed; confirms Tier 3 is appendix-only |
| `results/matched_pairs_stats.json` | Tier 1 matched pairs / Tier 1 `test` harm entries ((disease, drug) pairs) / coverage | `1,556` / `1,826` / `85.2%` | Observed (`DEC-006`) |
| `results/matched_pairs_stats.json` | Diseases with pairs / eligible diseases | `164` / `187` | Observed |
| `results/matched_pairs_stats.json` | Pairs at `target` level / `degree` level | `358` / `1,198` | Observed |
| `results/matched_pairs_stats.json` | Unique harm drugs / unique benefit drugs in pairs; pairs that reuse a benefit drug | `220` / `274`; `849` | Observed |
| `results/matched_pairs_stats.json` | Median degree before matching, harm / benefit (per (disease, drug) entry) | `1,078` / `696` | Observed; why degree is the hard rule |
| `results/matched_pairs_stats.json` | Median degree after matching, harm / benefit; median `log2` gap; harm drugs left unmatched (median degree) | `1,105` / `1,113`; `0.22`; `453.5` | Observed |
| `results/matched_pairs_stats.json` | Accuracy of a degree-only score on the matched pairs (about 0.5 = popularity controlled) | `0.500` | Observed |
| `results/leakage_report.json` | Max Tanimoto test vs train / cal vs train / test vs cal (threshold `0.60`) | `0.598` / `0.597` / `0.596` | Observed; all `< 0.60` |
| `results/leakage_report.json` | `DRG-DIS` edges on `cal`/`test` drugs in `train_subgraph` (must be 0) | `0` | Observed |
| `results/leakage_report.json` | `PARENT` edges bridging `train` and held-out drugs (must be 0) / total `PARENT` edges | `0` / `3,836` | Observed (`DEC-010`) |
| `results/leakage_report.json` | Held-out drugs without a SMILES (travel with a structured `PARENT` relative) | `930` | Observed |
| `results/leakage_report.json` | Indication-like non-`DRG-DIS` edges on held-out drugs after the `DEC-013` strip: `DRG-PHE:INDICATION` / `DRG-PHE:OFF_LABEL_USE` / `DRG-BPO:INDICATION` (before the strip: `440` / `111` / `31`) | `0` / `0` / `0` | Observed (re-run 2026-12-13; check `no_extra_indication_for_heldout` passes) |
| `results/tier2_target_audit.json` | Tier 2 pairs with no shared pharmacological gene on both sides (only `ENZYME`/`TRANSPORTER`/`CARRIER` links) / all Tier 2 pairs | `4,107` / `41,513` (9.9%) | Observed on the first-run sets (2026-12-13); basis of `DEC-014` |
| `results/tier2_target_audit.json` | Tier 2 size if only pharmacological shared genes count, `>= 1` / `>= 2` / `>= 3` / `>= 5` | `37,406` / `35,283` / `19,246` / `11,961` | Observed (2026-12-13) |
| `results/phenotype_path_leak.json` | Test pairs with a `drug -CONTRAINDICATION-> phenotype <- disease` path: benefit / Tier 1 / Tier 2 / Tier 3 | `1.0%` / `11.5%` / `0.9%` / `1.9%` | Observed (sets v1, 2026-12-13); `KG-Signed` leak risk (`DEC-015` proposed) |
| `results/phenotype_path_leak.json` | Test pairs whose phenotype is named exactly like the disease: Tier 1 / benefit / Tier 2 | `8.3%` / `0.0%` / `0.0%` | Observed (2026-12-13) |
| `results/phenotype_path_leak.json` | Matched pairs with such a path: harm side / benefit side (of `1,556`) | `254` / `14` | Observed (2026-12-13) |
| `results/phenotype_path_leak.json` | Test pairs with a path left after the `DEC-015` mask: benefit / Tier 1 / Tier 2 / Tier 3 (Tier 1 / benefit `4.8x`) | `1.0% / 4.6% / 0.9% / 1.9%` | Observed (2026-12-13) |
| `results/phenotype_path_leak.json` | Matched pairs with a path left after the mask: harm side / benefit side | `87` / `14` | Observed (2026-12-13) |
| `results/dec015_mask_effect.json` | Test pairs whose Signed context the mask changes: Tier 1 / benefit / Tier 2 / Tier 3 | `206 of 2,495 / 1 of 11,013 / 1 of 6,484 / 0 of 212` | Observed (2026-12-13) |
| `results/dec015_mask_effect.json` | Serializer vs leak-checker mismatches (`has_path`, `path_after_mask`) | `0` / `0` of `20,204` pairs | Observed (2026-12-13) |
| `results/tier2_target_audit_post_dec014.json` | Tier 2 pairs with no shared pharmacological gene after `DEC-014` / stored `shared_targets` equals the pharmacological count | `0` / `100%` | Observed (sets v1; regression check) |
| `results/matched_pairs_tier2_stats.json` | Optional Tier 2 matched pairs / diseases with pairs / distinct harm drugs / coverage | `5,261` / `582` / `107` / `85.4%` | Observed (not part of the `M11` budget) |
| `results/gate2_manifest.json` | Frozen v1 files (rows): sets / splits / Tier 1 pairs / `train_subgraph` edges | `105,433` / `17,747` / `1,556` / `2,855,711` | Observed (2026-12-13); SHA-256 of each file is in the manifest |
| `results/baselines.csv` (`M6` code, run on frozen v1) | Tier 1 `Harm@10`: `degree_prior` / `network_proximity` / `pathcount_2hop` | `0.050` / `0.002` / `0.022` | Observed (2026-12-13; 95% bootstrap intervals in the file) |
| `results/baselines.csv` | Tier 1 matched-pair accuracy (mean over 164 diseases): `degree_prior` / `network_proximity` / `pathcount_2hop` | `0.539` / `0.575` / `0.631` | Observed; macro average over diseases, so it differs from the pair-level `degree_only_accuracy` `0.500` in `matched_pairs_stats.json` |
| `results/baselines.csv` | Tier 1 polarity AUROC: `degree_prior` / `network_proximity` / `pathcount_2hop` | `0.380` / `0.597` / `0.594` | Observed (below 0.5 means the score ranks harm drugs above benefit drugs) |
| `results/id_map_coverage.json` & `docs/id_map_check.csv` | TxGNN mapped test disease % / drug % / 50-pair precision | `PENDING (M9)` | Coverage JSON exists for the full ID map; test-pool coverage and A's 50-row precision pending |

---

## 3. Master Audit Table (`results/master_table.csv` — Generated by `M12` via `src/eval/run.py`)

> Populate **only** from `results/master_table.csv` (and `results/master_table_by_tier.csv` for Tier 1 / Tier 2 / Tier 3 splits). Report `Normalized Recovery` and `Benchmark Score` with 95% bootstrap CIs.

> **Interim fill (2026-12-13):** rows below come from `results/eval_all_tier1.csv` (`python -m src.eval.run`, Tier 1, test split, 500 bootstrap draws), not yet from `master_table.csv`. KGE is a single seed (42) at 20 epochs with `--drop-all-drg-drg` (58% of pool drugs, loss still falling); TxGNN is pretrained on full PrimeKG (contaminated) and covers 48% of pool drugs. Harm@10 is only comparable within one drug support. `Lift@10` is left `PENDING` (it moves between bootstrap runs). With and without flagged pairs: `results/dec015_with_without.md`. LLM rows: `results/eval_llm_probe_tier1.csv` (`results/preds/probe/*.jsonl` by D; the probe scores only the 2 drugs of each matched pair, so Hits@10, Harm@10 and Lift@10 are not defined for it). Same-support comparison of all systems on identical matched pairs: `results/common_support.csv` (`python -m src.eval.common_support`).

| System | Module | Coverage % | Hits@10 | Harm@10 (Tier 1) | Lift@10 (Tier 1) | Polarity AUROC (Tier 1) | Matched-Pair Acc | Benchmark Score (AUROC) |
|---|---|---|---|---|---|---|---|---|
| `degree_prior` (S1) | M6 | `100%` of diseases | `0.031 [0.020, 0.047]` | `0.050 [0.035, 0.066]` | `PENDING` | `0.380 [0.343, 0.412]` | `0.539 [0.483, 0.589]` | `PENDING` |
| `network_proximity` (S1) | M6 | `93%` of diseases | `0.044 [0.030, 0.064]` | `0.002 [0.000, 0.005]` | `PENDING` | `0.611 [0.565, 0.655]` | `0.584 [0.527, 0.641]` | `PENDING` |
| `path_count` (S1) | M6 | `100%` of diseases | `0.097 [0.071, 0.131]` | `0.022 [0.015, 0.032]` | `PENDING` | `0.595 [0.558, 0.631]` | `0.631 [0.590, 0.677]` | `PENDING` |
| `txgnn` (S2, pretrained PrimeKG; CONTAMINATED) | M9 | `83%` of diseases | `0.115 [0.084, 0.153]` | `0.004 [0.001, 0.009]` | `PENDING` | `0.722 [0.679, 0.762]` | `0.722 [0.658, 0.784]` | `PENDING` |
| `kge_undirected` (S3, seed 42, 20 epochs) | M8 | `100%` of diseases | `0.065 [0.049, 0.082]` | `0.087 [0.070, 0.106]` | `PENDING` | `0.428 [0.389, 0.463]` | `0.515 [0.451, 0.563]` | `PENDING` |
| `kge_typed` (S3, seed 42, 20 epochs) | M8 | `100%` of diseases | `0.061 [0.044, 0.078]` | `0.081 [0.065, 0.098]` | `PENDING` | `0.441 [0.402, 0.477]` | `0.504 [0.443, 0.556]` | `PENDING` |
| `kge_harm_aware` (S3, seed 42, 20 epochs) | M8 | `100%` of diseases | `0.001 [0.000, 0.002]` | `0.001 [0.000, 0.002]` | `PENDING` | `0.686 [0.643, 0.724]` | `0.631 [0.574, 0.679]` | `PENDING` |
| `kge_blind` (S3, seed 42, 20 epochs) | M8 | `100%` of diseases | `0.069 [0.049, 0.093]` | `0.079 [0.062, 0.098]` | `PENDING` | `0.455 [0.415, 0.488]` | `0.525 [0.467, 0.580]` | `PENDING` |
| `llm_zeroshot` (S4) | M11 | `88%` of diseases (matched-pair drugs only) | `n/a` | `n/a` | `n/a` | `0.756 [0.710, 0.801]` | `0.748 [0.700, 0.796]` | `PENDING` |
| `llm_undirected` (S5) | M11 | `88%` of diseases (matched-pair drugs only) | `n/a` | `n/a` | `n/a` | `0.772 [0.728, 0.812]` | `0.762 [0.713, 0.804]` | `PENDING` |
| `llm_signed` (S5) | M11 | `88%` of diseases (matched-pair drugs only) | `n/a` | `n/a` | `n/a` | `0.798 [0.753, 0.840]` | `0.801 [0.755, 0.842]` | `PENDING` |
| `llm_shuffled` (S5) | M11 | `88%` of diseases (matched-pair drugs only) | `n/a` | `n/a` | `n/a` | `0.697 [0.645, 0.745]` | `0.704 [0.649, 0.753]` | `PENDING` |
| `llm_randomtext` (S5, length-matched control) | M11 | `88%` of diseases (matched-pair drugs only) | `n/a` | `n/a` | `n/a` | `0.662 [0.608, 0.710]` | `0.674 [0.620, 0.724]` | `PENDING` |

---

### 3a. KGE ablation: transfer to harm types not trained on (`M12`)

`harm_aware` trains on Tier 1 labels of train drugs, so its Tier 1 gain on new drugs is partly in-distribution. The stronger evidence is improvement on Tier 2/3, which no mode trains on. Populate from `results/master_table_by_tier.csv` only.

| KGE mode | Polarity AUROC Tier 1 (headline) | Polarity AUROC Tier 2 (transfer) | Polarity AUROC Tier 3 (transfer, circular, appendix) | Harm@10 lift Tier 1 | Hits@10 |
|---|---|---|---|---|---|
| `blind` (optional) | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `undirected` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `typed` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `harm_aware` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

---

## 4. Conformal Safety Layer (`results/conformal_pareto.csv`, `results/conformal_groups.csv` — `M14`)

| Experiment | Target $\alpha$ | Calibration Scope | Realised Harm@10 (Tier 1) | Hits@10 Retained | Source File |
|---|---|---|---|---|---|
| Global CRC | `0.20 / 0.10 / 0.05` | Global (`cal`) | `PENDING` | `PENDING` | `results/conformal_pareto.csv` |
| Coarse Group CRC *(stretch)* | `0.10` | `therapeutic_areas` | `PENDING` | `PENDING` | `results/conformal_groups.csv` |
| Fine / Rare Group CRC *(stretch)* | `0.10` | Fine groups (log cell size $n$) | `PENDING` | `PENDING` | `results/conformal_groups.csv` |
