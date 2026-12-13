# Metrics & Experimental Reporting Ledger

> **STRICT ANTI-HARDCODING POLICY:**  
> **Never** type estimated, remembered, or placeholder numbers into any cell below as if they were real results.  
> - Real metrics may **only** be populated by quoting exact values printed by scripts in `src/eval/` or saved in `results/*.json` / `results/*.csv`.  
> - Every uncomputed metric **must** remain `PENDING (<artifact path>)`.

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

| System | Module | Coverage % | Hits@10 | Harm@10 (Tier 1) | Lift@10 (Tier 1) | Polarity AUROC (Tier 1) | Matched-Pair Acc | Benchmark Score (AUROC) |
|---|---|---|---|---|---|---|---|---|
| `degree_prior` (S1) | M6 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `network_proximity` (S1) | M6 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `path_count` (S1) | M6 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `txgnn` (S2, pretrained PrimeKG) | M9 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `kge_undirected` mean±sd (S3, seeds 42–44) | M8 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `kge_typed` mean±sd (S3) | M8 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `kge_harm_aware` mean±sd (S3) | M8 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `kge_blind` (S3, optional floor) | M8 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `llm_zeroshot` (S4) | M11 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `llm_undirected` (S5) | M11 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `llm_signed` (S5) | M11 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `llm_shuffled` (S5) | M11 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `llm_randomtext` (S5, length-matched control) | M11 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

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
