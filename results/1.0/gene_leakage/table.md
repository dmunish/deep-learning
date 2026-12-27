### Disease-gene edges and known-drug evidence (cold_drug_tanimoto test diseases)

Open Targets release 26.09. 942 diseases in the matched test pairs; 129 are not in that release (475 others were found there by exact name, their ids having been retired); 730 have genes in our graph and are checked.

Of our 125550 edges, Open Targets still scores 98146 (78.2%) at 0.3 or more. 13526 of those (13.8%) fall below the cutoff without clinical-precedence evidence (10.8% of all our edges).

| edges removed | what | diseases | pairs | polarity AUROC | matched-pair acc |
|---|---|---|---|---|---|
| without_drug_evidence | all edges kept | 637 | 3264 | 0.638 [0.620, 0.657] | 0.617 [0.591, 0.644] |
| without_drug_evidence | edges removed | 637 | 3264 | 0.583 [0.564, 0.601] | 0.546 [0.519, 0.572] |
| without_drug_evidence | same number of random genes removed (mean of 3) | same | same | 0.624 | 0.601 |
| without_helpful_drug_targets | all edges kept | 632 | 3281 | 0.634 [0.614, 0.653] | 0.613 [0.586, 0.639] |
| without_helpful_drug_targets | edges removed | 632 | 3281 | 0.526 [0.507, 0.545] | 0.490 [0.463, 0.517] |
| without_helpful_drug_targets | same number of random genes removed (mean of 3) | same | same | 0.620 | 0.604 |
