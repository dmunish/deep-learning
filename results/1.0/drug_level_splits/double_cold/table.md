### double_cold (test): polarity AUROC averaged over 261 diseases that have both a helpful and a harmful drug; 1332 matched pairs

No known target: 24.8% of the benefit drugs and 1.5% of the harm drugs in the matched pairs; exactly one drug of the pair has none in 25.2%. A disease-blind rule scores 0.616 (no targets means benefit) or 0.611 (fewer targets means benefit) matched-pair accuracy.

Means over seeds, [min, max] in brackets. `drug only` scores every drug by its average over all diseases; `disease part` is what is left; `both have targets` keeps only drugs with at least one target.

| model | seeds | polarity AUROC | Hits@10 | matched-pair acc | degree-matched | within-drug | drug only | disease part | both have targets | corr(drug score, has target) |
|---|---|---|---|---|---|---|---|---|---|---|
| decoupled | 3 | 0.797 [0.765, 0.843] | 0.012 [0.010, 0.015] | 0.748 [0.694, 0.801] | 0.765 [0.716, 0.823] | 0.520 [0.491, 0.578] | 0.802 [0.778, 0.844] | 0.511 [0.498, 0.532] | 0.687 [0.662, 0.736] | -0.770 [-0.801, -0.741] |

| disease-blind rule | polarity AUROC | both have targets |
|---|---|---|
| no_targets_prior | 0.715 | 0.500 (203 diseases) |
| few_targets_prior | 0.771 | 0.607 (203 diseases) |
| degree_prior | 0.304 | 0.439 (203 diseases) |
