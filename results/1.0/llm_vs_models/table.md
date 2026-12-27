### Matched-pair accuracy on the language-model slice (600 pairs, 381 diseases) and on all 5258 test pairs (942 diseases), cold_drug_tanimoto

The slice is balanced across the four strata of reachable-but-invalid x rare disease: 38.8% of its pairs are reachable-but-invalid and 22.3% are in rare diseases, against 38.3% and 2.5% of all test pairs.

| scorer | on the slice (95% CI over diseases) | on all test pairs |
|---|---|---|
| uniform_joint (3 seeds) | 0.641 [0.607, 0.676] | 0.641 |
| contra_a050 (3 seeds) | 0.649 [0.615, 0.686] | 0.645 |
| proposed (3 seeds) | 0.608 [0.578, 0.639] | 0.600 |
| tt_ind_only (3 seeds) | 0.592 [0.558, 0.624] | 0.566 |
| tt_joint_contra (3 seeds) | 0.571 [0.538, 0.603] | 0.543 |
| tt_decoupled (3 seeds) | 0.742 [0.711, 0.771] | 0.733 |
| prior: degree | 0.546 [0.509, 0.585] | 0.549 |
| prior: ind_count | 0.500 [0.500, 0.500] | 0.500 |
| prior: no_targets | 0.599 [0.581, 0.618] | 0.615 |
| prior: few_targets | 0.614 [0.575, 0.652] | 0.649 |
| LLM gemma4_e4b, zeroshot | 0.662 [0.618, 0.702] | not scored |
| LLM gemma4_e4b, signed | 0.656 [0.612, 0.698] | not scored |
| LLM gemma4_e4b, name_masked | 0.524 [0.486, 0.561] | not scored |
| LLM medgemma2_e4b, zeroshot | 0.711 [0.670, 0.751] | not scored |
| LLM medgemma2_e4b, signed | 0.688 [0.645, 0.728] | not scored |
| LLM medgemma2_e4b, name_masked | 0.530 [0.493, 0.567] | not scored |
| LLM qwen3_8b, zeroshot | 0.787 [0.750, 0.824] | not scored |
| LLM qwen3_8b, signed | 0.739 [0.697, 0.777] | not scored |
| LLM qwen3_8b, name_masked | 0.565 [0.528, 0.602] | not scored |
