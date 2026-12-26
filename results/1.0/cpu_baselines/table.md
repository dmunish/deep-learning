Test partition, macro over diseases. GBDT rows: mean±sd over 3 seeds on a 150-disease / 1,500-drug subsample. `sc_*` are shortcut-robust (see eval/shortcut.py).

| split | model | hits_at_10 | harm_at_10 | polarity_auroc | matched_pair_acc | sc_matched_degree | sc_matched_n_contra | sc_matched_n_ind | sc_within_drug | n_diseases |
|---|---|---|---|---|---|---|---|---|---|---|
| warm | degree_prior | 0.005 | 0.022 | 0.333 | 0.699 | 0.492 | 0.359 | 0.134 | 0.500 | 1245 |
| warm | low_degree_prior | 0.002 | 0.000 | 0.667 | 0.301 | 0.508 | 0.641 | 0.866 | 0.500 | 1245 |
| warm | contra_count_prior | 0.003 | 0.004 | 0.592 | 0.380 | 0.499 | 0.512 | 0.758 | 0.500 | 1245 |
| warm | ind_count_prior | 0.087 | 0.001 | 0.941 | 0.975 | 0.973 | 0.948 | 0.505 | 0.500 | 1245 |
| cold_drug_tanimoto | degree_prior | 0.035 | 0.201 | 0.362 | 0.549 | 0.511 | n/a | n/a | 0.500 | 1118 |
| cold_drug_tanimoto | low_degree_prior | 0.002 | 0.000 | 0.638 | 0.451 | 0.489 | n/a | n/a | 0.500 | 1118 |
| cold_drug_tanimoto | contra_count_prior | 0.005 | 0.021 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1118 |
| cold_drug_tanimoto | ind_count_prior | 0.005 | 0.021 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1118 |
| cold_drug_umap | degree_prior | 0.027 | 0.375 | 0.337 | 0.513 | 0.455 | n/a | n/a | 0.500 | 1054 |
| cold_drug_umap | low_degree_prior | 0.003 | 0.000 | 0.663 | 0.487 | 0.545 | n/a | n/a | 0.500 | 1054 |
| cold_drug_umap | contra_count_prior | 0.004 | 0.023 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1054 |
| cold_drug_umap | ind_count_prior | 0.004 | 0.023 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1054 |
| cold_drug_target_atc | degree_prior | 0.017 | 0.229 | 0.296 | 0.498 | 0.333 | n/a | n/a | 0.500 | 1185 |
| cold_drug_target_atc | low_degree_prior | 0.001 | 0.000 | 0.704 | 0.502 | 0.667 | n/a | n/a | 0.500 | 1185 |
| cold_drug_target_atc | contra_count_prior | 0.005 | 0.013 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1185 |
| cold_drug_target_atc | ind_count_prior | 0.005 | 0.013 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1185 |
| double_cold | degree_prior | 0.020 | 0.146 | 0.304 | 0.575 | 0.483 | n/a | n/a | 0.500 | 261 |
| double_cold | low_degree_prior | 0.002 | 0.000 | 0.696 | 0.425 | 0.517 | n/a | n/a | 0.500 | 261 |
| double_cold | contra_count_prior | 0.007 | 0.030 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 261 |
| double_cold | ind_count_prior | 0.007 | 0.030 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 261 |
| warm | gbdt_ind_only | 0.090±0.018 | 0.048±0.006 | 0.548±0.008 | 0.655±0.016 | 0.598±0.020 | 0.553±0.012 | 0.551±0.008 | 0.674±0.081 | 150.000±0.000 |
| warm | gbdt_contra_neg | 0.092±0.009 | 0.046±0.002 | 0.623±0.017 | 0.681±0.004 | 0.648±0.013 | 0.631±0.021 | 0.627±0.046 | 0.577±0.090 | 150.000±0.000 |
| warm | gbdt_contra_neg+ncon_feature(leaky) | 0.121±0.002 | 0.037±0.006 | 0.639±0.028 | 0.716±0.037 | 0.709±0.010 | 0.692±0.025 | 0.603±0.014 | 0.646±0.058 | 150.000±0.000 |
| cold_drug_tanimoto | gbdt_ind_only | 0.140±0.022 | 0.113±0.011 | 0.453±0.030 | 0.490±0.025 | 0.509±0.028 | n/a | n/a | 0.581±0.032 | 150.000±0.000 |
| cold_drug_tanimoto | gbdt_contra_neg | 0.128±0.018 | 0.098±0.013 | 0.488±0.023 | 0.493±0.027 | 0.525±0.028 | n/a | n/a | 0.604±0.042 | 150.000±0.000 |
| cold_drug_tanimoto | gbdt_contra_neg+ncon_feature(leaky) | 0.135±0.019 | 0.105±0.015 | 0.656±0.015 | 0.622±0.023 | 0.638±0.020 | n/a | n/a | 0.638±0.019 | 150.000±0.000 |
