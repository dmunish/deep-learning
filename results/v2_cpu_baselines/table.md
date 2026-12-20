Test partition, macro over diseases. GBDT rows: mean±sd over 3 seeds on a 150-disease / 1,500-drug subsample. `sc_*` are shortcut-robust (see eval/shortcut.py).

| split | model | hits_at_10 | harm_at_10 | polarity_auroc | matched_pair_acc | sc_matched_degree | sc_matched_n_contra | sc_matched_n_ind | sc_within_drug | n_diseases |
|---|---|---|---|---|---|---|---|---|---|---|
| warm | degree_prior | 0.007 | 0.030 | 0.333 | 0.743 | 0.475 | 0.356 | 0.169 | 0.500 | 1258 |
| warm | low_degree_prior | 0.001 | 0.000 | 0.667 | 0.257 | 0.525 | 0.644 | 0.831 | 0.500 | 1258 |
| warm | contra_count_prior | 0.001 | 0.002 | 0.675 | 0.425 | 0.592 | 0.535 | 0.825 | 0.500 | 1258 |
| warm | ind_count_prior | 0.080 | 0.001 | 0.944 | 0.969 | 0.967 | 0.951 | 0.522 | 0.500 | 1258 |
| cold_drug_tanimoto | degree_prior | 0.118 | 0.100 | 0.434 | 0.568 | 0.567 | n/a | n/a | 0.500 | 1159 |
| cold_drug_tanimoto | low_degree_prior | 0.001 | 0.000 | 0.566 | 0.432 | 0.433 | n/a | n/a | 0.500 | 1159 |
| cold_drug_tanimoto | contra_count_prior | 0.005 | 0.021 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1159 |
| cold_drug_tanimoto | ind_count_prior | 0.005 | 0.021 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1159 |
| cold_drug_umap | degree_prior | 0.051 | 0.029 | 0.447 | 0.513 | 0.475 | n/a | n/a | 0.500 | 1016 |
| cold_drug_umap | low_degree_prior | 0.002 | 0.000 | 0.553 | 0.487 | 0.525 | n/a | n/a | 0.500 | 1016 |
| cold_drug_umap | contra_count_prior | 0.004 | 0.027 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1016 |
| cold_drug_umap | ind_count_prior | 0.004 | 0.027 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1016 |
| cold_drug_target_atc | degree_prior | 0.017 | 0.197 | 0.289 | 0.485 | 0.357 | n/a | n/a | 0.500 | 1096 |
| cold_drug_target_atc | low_degree_prior | 0.001 | 0.000 | 0.711 | 0.515 | 0.643 | n/a | n/a | 0.500 | 1096 |
| cold_drug_target_atc | contra_count_prior | 0.005 | 0.014 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1096 |
| cold_drug_target_atc | ind_count_prior | 0.005 | 0.014 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1096 |
| double_cold | degree_prior | 0.136 | 0.100 | 0.449 | 0.561 | 0.609 | n/a | n/a | 0.500 | 229 |
| double_cold | low_degree_prior | 0.005 | 0.001 | 0.551 | 0.439 | 0.391 | n/a | n/a | 0.500 | 229 |
| double_cold | contra_count_prior | 0.013 | 0.031 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 229 |
| double_cold | ind_count_prior | 0.013 | 0.031 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 229 |
| warm | gbdt_ind_only | 0.087±0.002 | 0.052±0.007 | 0.556±0.014 | 0.654±0.017 | 0.595±0.017 | 0.557±0.019 | 0.532±0.024 | 0.677±0.015 | 150.000±0.000 |
| warm | gbdt_contra_neg | 0.095±0.005 | 0.042±0.005 | 0.625±0.011 | 0.682±0.023 | 0.650±0.009 | 0.628±0.004 | 0.630±0.023 | 0.649±0.030 | 150.000±0.000 |
| warm | gbdt_contra_neg+ncon_feature(leaky) | 0.109±0.007 | 0.033±0.003 | 0.610±0.022 | 0.677±0.002 | 0.658±0.029 | 0.669±0.023 | 0.534±0.028 | 0.700±0.045 | 150.000±0.000 |
| cold_drug_tanimoto | gbdt_ind_only | 0.127±0.018 | 0.099±0.004 | 0.445±0.012 | 0.409±0.010 | 0.464±0.003 | n/a | n/a | 0.603±0.057 | 150.000±0.000 |
| cold_drug_tanimoto | gbdt_contra_neg | 0.110±0.024 | 0.075±0.005 | 0.548±0.006 | 0.505±0.029 | 0.546±0.032 | n/a | n/a | 0.629±0.011 | 150.000±0.000 |
| cold_drug_tanimoto | gbdt_contra_neg+ncon_feature(leaky) | 0.115±0.022 | 0.088±0.005 | 0.596±0.036 | 0.577±0.014 | 0.615±0.029 | n/a | n/a | 0.679±0.033 | 150.000±0.000 |
