### cold_drug_umap (test): polarity AUROC averaged over 1054 diseases that have both a helpful and a harmful drug; 5151 matched pairs

No known target: 17.9% of the benefit drugs and 0.7% of the harm drugs in the matched pairs; exactly one drug of the pair has none in 17.9%. A disease-blind rule scores 0.586 (no targets means benefit) or 0.638 (fewer targets means benefit) matched-pair accuracy.

Means over seeds, [min, max] in brackets. `drug only` scores every drug by its average over all diseases; `disease part` is what is left; `both have targets` keeps only drugs with at least one target.

| model | seeds | polarity AUROC | Hits@10 | matched-pair acc | degree-matched | within-drug | drug only | disease part | both have targets | corr(drug score, has target) |
|---|---|---|---|---|---|---|---|---|---|---|
| decoupled | 3 | 0.652 [0.632, 0.667] | 0.018 [0.012, 0.022] | 0.635 [0.600, 0.661] | 0.633 [0.620, 0.642] | 0.584 [0.549, 0.627] | 0.645 [0.629, 0.657] | 0.524 [0.513, 0.534] | 0.629 [0.615, 0.649] | -0.121 [-0.172, -0.039] |

| disease-blind rule | polarity AUROC | both have targets |
|---|---|---|
| no_targets_prior | 0.651 | 0.500 (921 diseases) |
| few_targets_prior | 0.738 | 0.633 (921 diseases) |
| degree_prior | 0.337 | 0.427 (921 diseases) |
