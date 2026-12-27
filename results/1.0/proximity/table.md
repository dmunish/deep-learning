Network: 20260 genes, 325043 interactions; 9256 drugs with a target; 16402 diseases with genes (median 2, 90th percentile 45).

### warm (test): 1442 of 1993 matched pairs scorable

| scorer | polarity AUROC | matched-pair acc | matched on degree | matched on n_contra | matched on n_ind |
|---|---|---|---|---|---|
| proximity_closest | 0.639 [0.623, 0.655] | 0.598 | 0.640 | 0.622 | 0.698 |
| proximity_z | 0.600 [0.583, 0.618] | 0.593 | 0.607 | 0.593 | 0.645 |
| degree_prior | 0.410 [0.395, 0.426] | 0.753 | 0.489 | 0.441 | 0.226 |
| ind_count_prior | 0.962 [0.956, 0.968] | 0.976 | 0.975 | 0.967 | 0.502 |
| contra_count_prior | 0.558 [0.544, 0.572] | 0.347 | 0.515 | 0.484 | 0.741 |
| many_targets_prior | 0.329 [0.315, 0.344] | 0.511 | 0.371 | 0.339 | 0.295 |
| few_targets_prior | 0.671 [0.656, 0.685] | 0.489 | 0.629 | 0.661 | 0.705 |
Where the signal comes from (warm): a target of the benefit drug is a gene of the disease in 59.3% of pairs, of the harm drug in 32.9%. Matched-pair accuracy of `closest`: 0.525 on the 451 pairs where neither drug touches a disease gene, 0.694 on the 991 where at least one does.


### cold_drug_tanimoto (test): 4046 of 5258 matched pairs scorable

| scorer | polarity AUROC | matched-pair acc | matched on degree | matched on n_contra | matched on n_ind |
|---|---|---|---|---|---|
| proximity_closest | 0.638 [0.621, 0.654] | 0.614 | 0.635 | - | - |
| proximity_z | 0.606 [0.588, 0.623] | 0.592 | 0.599 | - | - |
| degree_prior | 0.452 [0.435, 0.468] | 0.535 | 0.534 | - | - |
| ind_count_prior | 0.500 [0.500, 0.500] | 0.500 | 0.500 | - | - |
| contra_count_prior | 0.500 [0.500, 0.500] | 0.500 | 0.500 | - | - |
| many_targets_prior | 0.428 [0.410, 0.444] | 0.452 | 0.457 | - | - |
| few_targets_prior | 0.572 [0.556, 0.590] | 0.548 | 0.543 | - | - |
Where the signal comes from (cold_drug_tanimoto): a target of the benefit drug is a gene of the disease in 59.5% of pairs, of the harm drug in 42.1%. Matched-pair accuracy of `closest`: 0.551 on the 1187 pairs where neither drug touches a disease gene, 0.686 on the 2859 where at least one does.


### cold_drug_umap (test): 4112 of 5151 matched pairs scorable

| scorer | polarity AUROC | matched-pair acc | matched on degree | matched on n_contra | matched on n_ind |
|---|---|---|---|---|---|
| proximity_closest | 0.604 [0.587, 0.621] | 0.569 | 0.612 | - | - |
| proximity_z | 0.584 [0.566, 0.602] | 0.579 | 0.598 | - | - |
| degree_prior | 0.426 [0.410, 0.442] | 0.523 | 0.477 | - | - |
| ind_count_prior | 0.500 [0.500, 0.500] | 0.500 | 0.500 | - | - |
| contra_count_prior | 0.500 [0.500, 0.500] | 0.500 | 0.500 | - | - |
| many_targets_prior | 0.370 [0.355, 0.388] | 0.414 | 0.401 | - | - |
| few_targets_prior | 0.630 [0.612, 0.645] | 0.586 | 0.599 | - | - |
Where the signal comes from (cold_drug_umap): a target of the benefit drug is a gene of the disease in 58.2% of pairs, of the harm drug in 40.8%. Matched-pair accuracy of `closest`: 0.458 on the 1255 pairs where neither drug touches a disease gene, 0.664 on the 2857 where at least one does.


### cold_drug_target_atc (test): 4049 of 5252 matched pairs scorable

| scorer | polarity AUROC | matched-pair acc | matched on degree | matched on n_contra | matched on n_ind |
|---|---|---|---|---|---|
| proximity_closest | 0.551 [0.535, 0.569] | 0.516 | 0.554 | - | - |
| proximity_z | 0.527 [0.509, 0.545] | 0.523 | 0.519 | - | - |
| degree_prior | 0.407 [0.392, 0.423] | 0.505 | 0.350 | - | - |
| ind_count_prior | 0.500 [0.500, 0.500] | 0.500 | 0.500 | - | - |
| contra_count_prior | 0.500 [0.500, 0.500] | 0.500 | 0.500 | - | - |
| many_targets_prior | 0.377 [0.360, 0.395] | 0.416 | 0.383 | - | - |
| few_targets_prior | 0.623 [0.605, 0.640] | 0.584 | 0.617 | - | - |
Where the signal comes from (cold_drug_target_atc): a target of the benefit drug is a gene of the disease in 49.8% of pairs, of the harm drug in 40.5%. Matched-pair accuracy of `closest`: 0.510 on the 1415 pairs where neither drug touches a disease gene, 0.596 on the 2634 where at least one does.


### double_cold (test): 947 of 1332 matched pairs scorable

| scorer | polarity AUROC | matched-pair acc | matched on degree | matched on n_contra | matched on n_ind |
|---|---|---|---|---|---|
| proximity_closest | 0.662 [0.626, 0.695] | 0.643 | 0.659 | - | - |
| proximity_z | 0.617 [0.579, 0.651] | 0.648 | 0.634 | - | - |
| degree_prior | 0.436 [0.397, 0.477] | 0.581 | 0.498 | - | - |
| ind_count_prior | 0.500 [0.500, 0.500] | 0.500 | 0.500 | - | - |
| contra_count_prior | 0.500 [0.500, 0.500] | 0.500 | 0.500 | - | - |
| many_targets_prior | 0.394 [0.361, 0.429] | 0.454 | 0.448 | - | - |
| few_targets_prior | 0.606 [0.571, 0.639] | 0.546 | 0.552 | - | - |
Where the signal comes from (double_cold): a target of the benefit drug is a gene of the disease in 64.6% of pairs, of the harm drug in 50.1%. Matched-pair accuracy of `closest`: 0.587 on the 235 pairs where neither drug touches a disease gene, 0.668 on the 712 where at least one does.

