### cold_drug_tanimoto (test): polarity AUROC averaged over 1118 diseases that have both a helpful and a harmful drug; 5258 matched pairs

No known target: 20.2% of the benefit drugs and 1.7% of the harm drugs in the matched pairs; exactly one drug of the pair has none in 20.7%. A disease-blind rule scores 0.593 (no targets means benefit) or 0.604 (fewer targets means benefit) matched-pair accuracy.

Means over seeds, [min, max] in brackets. `drug only` scores every drug by its average over all diseases; `disease part` is what is left; `both have targets` keeps only drugs with at least one target.

| model | seeds | polarity AUROC | Hits@10 | matched-pair acc | degree-matched | within-drug | drug only | disease part | both have targets | corr(drug score, has target) |
|---|---|---|---|---|---|---|---|---|---|---|
| decoupled | 3 | 0.733 [0.723, 0.746] | 0.019 [0.004, 0.027] | 0.733 [0.708, 0.768] | 0.723 [0.719, 0.728] | 0.548 [0.520, 0.568] | 0.742 [0.732, 0.756] | 0.519 [0.499, 0.545] | 0.687 [0.674, 0.708] | -0.493 [-0.604, -0.340] |
| ind_only | 3 | 0.584 [0.577, 0.593] | 0.034 [0.027, 0.038] | 0.566 [0.550, 0.593] | 0.613 [0.604, 0.622] | 0.594 [0.551, 0.628] | 0.565 [0.546, 0.576] | 0.561 [0.546, 0.584] | 0.632 [0.616, 0.648] | 0.271 [0.176, 0.396] |
| joint_contra | 3 | 0.530 [0.474, 0.601] | 0.022 [0.012, 0.029] | 0.543 [0.510, 0.579] | 0.577 [0.538, 0.625] | 0.575 [0.526, 0.612] | 0.521 [0.460, 0.591] | 0.522 [0.506, 0.541] | 0.625 [0.599, 0.662] | 0.421 [0.205, 0.639] |

| disease-blind rule | polarity AUROC | both have targets |
|---|---|---|
| no_targets_prior | 0.659 | 0.500 (954 diseases) |
| few_targets_prior | 0.707 | 0.573 (954 diseases) |
| degree_prior | 0.362 | 0.454 (954 diseases) |
