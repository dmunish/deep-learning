# Datasheet - Benchmark v2.0

Generated from `manifest.json`; regenerate after every rebuild.

## Motivation
Audit whether drug-repurposing models separate treatments from harmful drugs, and under which split regime the answer changes. Base graph: OptimusKG v3.2 (frozen).

## Composition
- Drugs: 17747 (9881 with a parsable structure).
- Target vocabulary (genes): 17231.
- Labelled (drug, disease) pairs by tier: `adr_signal` 35,419, `contraindication_abs` 11,379, `contraindication_rel` 13,896, `dual_polarity_overlap` 12,497, `indication` 45,338, `warning_boxed` 173,250, `withdrawn` 50,860.

## Splits (pairs per partition)
| split | train | val | cal | test | excluded |
|---|---|---|---|---|---|
| `cold_drug_tanimoto` | 204,438 | 34,406 | 34,425 | 69,370 | 0 |
| `cold_drug_target_atc` | 208,030 | 33,341 | 33,325 | 67,943 | 0 |
| `cold_drug_umap` | 204,331 | 34,887 | 34,364 | 69,057 | 0 |
| `double_cold` | 123,571 | 3,552 | 3,984 | 13,382 | 198,150 |
| `warm` | 205,583 | 34,264 | 34,264 | 68,528 | 0 |

Largest connected-component / group fraction of drugs (must be < 0.25):

- `cold_drug_tanimoto`: 0.010
- `cold_drug_target_atc`: 0.022
- `cold_drug_umap`: 0.038
- `double_cold`: 0.167

## Matched pairs
| split | test pairs | degree caliper | target-count caliper | fallbacks |
|---|---|---|---|---|
| `cold_drug_tanimoto` | 5567 | 0.5 | 5 | 0 |
| `cold_drug_target_atc` | 5509 | 0.5 | 5 | 0 |
| `cold_drug_umap` | 5540 | 0.5 | 5 | 0 |
| `double_cold` | 1142 | 0.5 | 5 | 0 |
| `warm` | 2437 | 0.5 | 5 | 0 |

## Leakage checks

- PASS `cold_drug_tanimoto_drug_disjoint` (0)
- PASS `cold_drug_tanimoto_max_component_fraction` (0.0105)
- PASS `cold_drug_target_atc_drug_disjoint` (0)
- PASS `cold_drug_target_atc_max_component_fraction` (0.0221)
- PASS `cold_drug_umap_drug_disjoint` (0)
- PASS `cold_drug_umap_max_component_fraction` (0.0378)
- PASS `double_cold_unseen_drugs_and_diseases` ([0, 0])
- PASS `matched_pairs_consistent_with_labels` (0)
- PASS `no_inverse_leak` (0)
- PASS `tanimoto_cross_partition_below_threshold` (0.5974)
- PASS `triples_have_no_drug_disease_labels` ([])

## Label sources
- OptimusKG: True
- External tables used: ['drugcentral_contraindications.csv', 'sider_adr.csv']

## Known gaps and cautions
- Unlabelled (drug, disease) pairs are `unknown`, never verified-safe; absence of a harm label is not evidence of safety.
- `withdrawn` and `warning_boxed` are drug-level facts. They become (drug, disease) pairs only through target overlap with the disease's benefit drugs (`flag_propagation=target_overlap`, DEC-017), so they mark 'plausible but unsafe' candidates, not documented disease-specific contraindications. Report headline results with and without them.
- The frozen v2.0 release (DEC-028) was built from OptimusKG alone: its manifest lists no external label sources (`external: []`), so there is **no SIDEKICK, DrugCentral `contraindication_rel` or SIDER `adr_signal` tier** and `atc_available` is false (the `cold_drug_target_atc` split therefore lacks true ATC classes). Tier counts: indication 45,406, contraindication_abs 11,379, withdrawn 50,860, warning_boxed 174,422, dual_polarity_overlap 12,429. There is no separate WITHDRAWN list: withdrawn and boxed-warning labels come from OptimusKG's own drug flags. Fetchers for both now exist (`make v2-external-extra`) and feed a separate v2.1 sensitivity build; v2.0 results are not comparable to v2.1 without rerunning. DrugCentral contraindications are flattened (no severity or sub-population context), so a conditional contraindication is stored as a plain one.
- 339 OptimusKG pairs carry both an INDICATION and a CONTRAINDICATION assertion (DEC-005); these and any pair that is an indication plus a headline harm tier are `dual_polarity_overlap` and excluded from every evaluation denominator.
- Clinical validation of the labels by an expert has not been done (DEC-016); labels are database assertions.
- Structure-less drugs (biologics, mixtures) cannot be fingerprinted: they are forced into `train` for the Tanimoto and UMAP splits and never appear as held-out cold-start drugs there.
- `double_cold` keeps only pairs whose drug and disease partitions agree; its held-out sets are small.
- Every OptimusKG `CONTRAINDICATION` edge is itself sourced from DrugCentral (DEC-024), so DrugCentral-derived `contraindication_rel` rows are same-source additions (pairs OptimusKG's mapping missed), not independent evidence.

## Files and hashes
- `disease_features.parquet`: 36,489 rows, sha256 `012f75d1c61153e5...`
- `drug_features.parquet`: 17,747 rows, sha256 `6cbb93a47c9a73f3...`
- `labels_safety.parquet`: 342,639 rows, sha256 `5ab891e50e45e6ec...`
- `matched_pairs.parquet`: 46,388 rows, sha256 `f4539443866bdcbc...`
- `nodes.parquet`: 95,896 rows, sha256 `da921940e26e61dd...`
- `target_vocab.json`: 17,231 rows, sha256 `f3d98e949d163d1a...`
- `triples.parquet`: 2,809,765 rows, sha256 `9e0c03cfea5cc67d...`
