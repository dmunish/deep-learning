Test partition, macro over diseases. `sc_*` are shortcut-robust (see eval/shortcut.py).

| split | model | hits_at_10 | harm_at_10 | polarity_auroc | matched_pair_acc | sc_matched_degree | sc_matched_n_contra | sc_matched_n_ind | sc_within_drug | n_diseases |
|---|---|---|---|---|---|---|---|---|---|---|
| warm | degree_prior | 0.004 | 0.026 | 0.340 | 0.714 | 0.499 | 0.372 | 0.106 | 0.500 | 1234 |
| warm | low_degree_prior | 0.001 | 0.000 | 0.660 | 0.286 | 0.501 | 0.628 | 0.894 | 0.500 | 1234 |
| warm | contra_count_prior | 0.001 | 0.005 | 0.603 | 0.397 | 0.510 | 0.507 | 0.749 | 0.500 | 1234 |
| warm | ind_count_prior | 0.078 | 0.002 | 0.939 | 0.977 | 0.974 | 0.945 | 0.513 | 0.500 | 1234 |
| cold_drug_tanimoto | degree_prior | 0.023 | 0.127 | 0.349 | 0.492 | 0.477 | n/a | n/a | 0.500 | 1122 |
| cold_drug_tanimoto | low_degree_prior | 0.003 | 0.000 | 0.651 | 0.508 | 0.523 | n/a | n/a | 0.500 | 1122 |
| cold_drug_tanimoto | contra_count_prior | 0.009 | 0.020 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1122 |
| cold_drug_tanimoto | ind_count_prior | 0.009 | 0.020 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1122 |
| cold_drug_umap | degree_prior | 0.012 | 0.216 | 0.394 | 0.524 | 0.376 | n/a | n/a | 0.500 | 1209 |
| cold_drug_umap | low_degree_prior | 0.003 | 0.000 | 0.606 | 0.476 | 0.624 | n/a | n/a | 0.500 | 1209 |
| cold_drug_umap | contra_count_prior | 0.009 | 0.019 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1209 |
| cold_drug_umap | ind_count_prior | 0.009 | 0.019 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1209 |
| cold_drug_target_atc | degree_prior | 0.024 | 0.128 | 0.346 | 0.531 | 0.508 | n/a | n/a | 0.500 | 1223 |
| cold_drug_target_atc | low_degree_prior | 0.001 | 0.000 | 0.654 | 0.469 | 0.492 | n/a | n/a | 0.500 | 1223 |
| cold_drug_target_atc | contra_count_prior | 0.002 | 0.012 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1223 |
| cold_drug_target_atc | ind_count_prior | 0.002 | 0.012 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 1223 |
| double_cold | degree_prior | 0.012 | 0.143 | 0.292 | 0.443 | 0.396 | n/a | n/a | 0.500 | 261 |
| double_cold | low_degree_prior | 0.005 | 0.000 | 0.708 | 0.557 | 0.604 | n/a | n/a | 0.500 | 261 |
| double_cold | contra_count_prior | 0.018 | 0.026 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 261 |
| double_cold | ind_count_prior | 0.018 | 0.026 | 0.500 | 0.500 | 0.500 | n/a | n/a | 0.500 | 261 |
| warm | gbdt_ind_only | 0.129 | 0.049 | 0.554 | 0.659 | 0.669 | 0.618 | 0.440 | 0.742 | 150 |
| warm | gbdt_contra_neg | 0.132 | 0.038 | 0.645 | 0.659 | 0.727 | 0.681 | 0.567 | 0.792 | 150 |
| cold_drug_tanimoto | gbdt_ind_only | 0.110 | 0.117 | 0.639 | 0.613 | 0.630 | n/a | n/a | 0.807 | 150 |
| cold_drug_tanimoto | gbdt_contra_neg | 0.105 | 0.150 | 0.661 | 0.642 | 0.640 | n/a | n/a | 0.822 | 150 |
