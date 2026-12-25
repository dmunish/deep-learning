# DEC-015 part 2: Tier 1 with vs without flagged pairs

Flagged = `path_after_mask` in `data/phenotype_path_flags_v1.parquet` (a drug-phenotype-disease path survives the exact-name mask). Source: `results/eval_all_tier1.csv` and `results/eval_all_tier1_no_flagged.csv`.

| model | polarity AUROC (all) | polarity AUROC (no flagged) | matched acc (all) | matched acc (no flagged) | Harm@10 (all) | Harm@10 (no flagged) |
|---|---|---|---|---|---|---|
| Degree prior | 0.380 | 0.376 | 0.539 | 0.532 | 0.050 | 0.048 |
| Network proximity | 0.611 | 0.609 | 0.584 | 0.589 | 0.002 | 0.002 |
| Path count | 0.595 | 0.614 | 0.631 | 0.647 | 0.022 | 0.019 |
| KGE blind | 0.455 | 0.460 | 0.525 | 0.529 | 0.079 | 0.078 |
| KGE undirected | 0.428 | 0.426 | 0.515 | 0.515 | 0.087 | 0.085 |
| KGE typed | 0.441 | 0.444 | 0.504 | 0.495 | 0.081 | 0.080 |
| KGE harm-aware | 0.686 | 0.698 | 0.631 | 0.642 | 0.001 | 0.000 |
| TxGNN (contaminated) | 0.722 | 0.723 | 0.722 | 0.732 | 0.004 | 0.003 |
