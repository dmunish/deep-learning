### cold_drug_target_atc (test): polarity AUROC averaged over 1185 diseases that have both a helpful and a harmful drug; 5252 matched pairs

No known target: 20.0% of the benefit drugs and 1.9% of the harm drugs in the matched pairs; exactly one drug of the pair has none in 20.6%. A disease-blind rule scores 0.591 (no targets means benefit) or 0.639 (fewer targets means benefit) matched-pair accuracy.

Means over seeds, [min, max] in brackets. `drug only` scores every drug by its average over all diseases; `disease part` is what is left; `both have targets` keeps only drugs with at least one target.

| model | seeds | polarity AUROC | Hits@10 | matched-pair acc | degree-matched | within-drug | drug only | disease part | both have targets | corr(drug score, has target) |
|---|---|---|---|---|---|---|---|---|---|---|
| decoupled | 3 | 0.782 [0.753, 0.836] | 0.033 [0.003, 0.091] | 0.764 [0.724, 0.807] | 0.777 [0.750, 0.825] | 0.522 [0.480, 0.560] | 0.781 [0.752, 0.839] | 0.561 [0.549, 0.572] | 0.760 [0.730, 0.809] | -0.315 [-0.437, -0.231] |

| disease-blind rule | polarity AUROC | both have targets |
|---|---|---|
| no_targets_prior | 0.675 | 0.500 (1006 diseases) |
| few_targets_prior | 0.757 | 0.625 (1006 diseases) |
| degree_prior | 0.296 | 0.406 (1006 diseases) |
