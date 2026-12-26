# Datasheet - Benchmark 1.0

Generated from `manifest.json`; regenerate after every rebuild.

## Motivation
Audit whether drug-repurposing models separate treatments from harmful drugs, and under which split regime the answer changes. Base graph: OptimusKG v3.2 (frozen).

## Composition
- Drugs: 17747 (9881 with a parsable structure).
- Target vocabulary (genes): 17231.
- Labelled (drug, disease) pairs by tier: `contraindication_abs` 11,379, `contraindication_rel` 2,068, `dual_polarity_overlap` 12,652, `indication` 45,183, `warning_boxed` 170,561, `withdrawn` 64,649.

## Splits (pairs per partition)
| split | train | val | cal | test | excluded |
|---|---|---|---|---|---|
| `cold_drug_tanimoto` | 182,765 | 30,777 | 30,803 | 62,147 | 0 |
| `cold_drug_target_atc` | 186,505 | 29,629 | 29,365 | 60,993 | 0 |
| `cold_drug_umap` | 182,694 | 31,005 | 30,854 | 61,939 | 0 |
| `double_cold` | 110,400 | 3,192 | 2,835 | 12,248 | 177,817 |
| `warm` | 183,895 | 30,649 | 30,649 | 61,299 | 0 |

Largest connected-component / group fraction of drugs (must be < 0.25):

- `cold_drug_tanimoto`: 0.010
- `cold_drug_target_atc`: 0.022
- `cold_drug_umap`: 0.029
- `double_cold`: 0.162

## Matched pairs
| split | test pairs | degree caliper | target-count caliper | fallbacks |
|---|---|---|---|---|
| `cold_drug_tanimoto` | 5258 | 0.5 | 5 | 0 |
| `cold_drug_target_atc` | 5252 | 0.5 | 5 | 0 |
| `cold_drug_umap` | 5151 | 0.5 | 5 | 0 |
| `double_cold` | 1332 | 0.5 | 5 | 0 |
| `warm` | 1993 | 0.5 | 5 | 0 |

## Leakage checks

- PASS `cold_drug_tanimoto_drug_disjoint` (0)
- PASS `cold_drug_tanimoto_max_component_fraction` (0.0105)
- PASS `cold_drug_target_atc_drug_disjoint` (0)
- PASS `cold_drug_target_atc_max_component_fraction` (0.0221)
- PASS `cold_drug_umap_drug_disjoint` (0)
- PASS `cold_drug_umap_max_component_fraction` (0.0291)
- PASS `double_cold_unseen_drugs_and_diseases` ([0, 0])
- PASS `matched_pairs_consistent_with_labels` (0)
- PASS `no_inverse_leak` (0)
- PASS `tanimoto_cross_partition_below_threshold` (0.598)
- PASS `triples_have_no_drug_disease_labels` ([])

## Label sources
- OptimusKG: True
- External tables used: ['sidekick.csv', 'withdrawn.csv']

## Known gaps and cautions
- Unlabelled (drug, disease) pairs are `unknown`, never verified-safe; absence of a harm label is not evidence of safety.
- `withdrawn` and `warning_boxed` are drug-level facts. They become (drug, disease) pairs only through target overlap with the disease's benefit drugs (`flag_propagation=target_overlap`, DEC-017), so they mark 'plausible but unsafe' candidates, not documented disease-specific contraindications. Report headline results with and without them.
- DrugCentral contraindications (the source of OptimusKG's own) are flattened (no severity or sub-population context), so a conditional contraindication is stored as a plain one.
- 339 OptimusKG pairs carry both an INDICATION and a CONTRAINDICATION assertion (DEC-005); these and any pair that is an indication plus a headline harm tier are `dual_polarity_overlap` and excluded from every evaluation denominator.
- Clinical validation of the labels by an expert has not been done (DEC-016); labels are database assertions.
- Structure-less drugs (biologics, mixtures) cannot be fingerprinted: they are forced into `train` for the Tanimoto and UMAP splits and never appear as held-out cold-start drugs there.
- `double_cold` keeps only pairs whose drug and disease partitions agree; its held-out sets are small.
- SIDEKICK (FDA-label contraindications, independent of OptimusKG) fills `contraindication_rel`, for evaluation only (DEC-031, DEC-035). 59% of its rows link to graph ids, so it is a partial tier: a pair missing from it says nothing.
- The ChEMBL withdrawn list adds drug-level flags to the `withdrawn` tier. It contains nearly all of OptimusKG's own flags, so it extends the tier rather than confirming it (DEC-035).
- ATC codes exist for only part of the drugs; drugs without a code are grouped by their main target in `split_cold_drug_target_atc`, so that split mixes the two grouping keys (DEC-035).

## Files and hashes
- `disease_features.parquet`: 36,489 rows, sha256 `8d113a2a0b114c85...`
- `drug_features.parquet`: 17,747 rows, sha256 `b4b329f45d55e93d...`
- `labels_safety.parquet`: 306,492 rows, sha256 `9b1519e120317a75...`
- `matched_pairs.parquet`: 45,073 rows, sha256 `0b5396837f7e82ea...`
- `nodes.parquet`: 95,896 rows, sha256 `da921940e26e61dd...`
- `target_vocab.json`: 17,231 rows, sha256 `f3d98e949d163d1a...`
- `triples.parquet`: 2,809,765 rows, sha256 `9e0c03cfea5cc67d...`
