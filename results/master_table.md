# Master results (Tier 1, test split, seed 42, KGE 20 epochs)

Source: `results/eval_all_tier1.csv` (bootstrap 500). Each model scored on its own predictions; cover = share of eligible test diseases scored. KGE covers 58% of pool drugs, TxGNN 48%. TxGNN is CONTAMINATED (pretrained on full PrimeKG). Harm@10 is not comparable across different drug supports.

| model | cover | hits_at_10 | polarity_auroc | harm_at_10 | matched_pair_acc |
|---|---|---|---|---|---|
| degree_prior | 1.00 | 0.031 [0.020, 0.047] | 0.380 [0.343, 0.412] | 0.050 [0.035, 0.066] | 0.539 [0.483, 0.589] |
| kge_blind_s42 | 1.00 | 0.069 [0.049, 0.093] | 0.455 [0.415, 0.488] | 0.079 [0.062, 0.098] | 0.525 [0.467, 0.580] |
| kge_harm_aware_s42 | 1.00 | 0.001 [0.000, 0.002] | 0.686 [0.643, 0.724] | 0.001 [0.000, 0.002] | 0.631 [0.574, 0.679] |
| kge_typed_s42 | 1.00 | 0.061 [0.044, 0.078] | 0.441 [0.402, 0.477] | 0.081 [0.065, 0.098] | 0.504 [0.443, 0.556] |
| kge_undirected_s42 | 1.00 | 0.065 [0.049, 0.082] | 0.428 [0.389, 0.463] | 0.087 [0.070, 0.106] | 0.515 [0.451, 0.563] |
| network_proximity | 0.93 | 0.044 [0.030, 0.064] | 0.611 [0.565, 0.655] | 0.002 [0.000, 0.005] | 0.584 [0.527, 0.641] |
| pathcount_2hop | 1.00 | 0.097 [0.071, 0.131] | 0.595 [0.558, 0.631] | 0.022 [0.015, 0.032] | 0.631 [0.590, 0.677] |
| txgnn_explorer_full_graph | 0.83 | 0.115 [0.084, 0.153] | 0.722 [0.679, 0.762] | 0.004 [0.001, 0.009] | 0.722 [0.658, 0.784] |
