# Prediction File Schema (M3)

Every system outputs one JSON Lines (`.jsonl`) file per split/regime.

## Row Format

One JSON object per line with all five required keys:

```json
{"disease_id": "MONDO_0005180", "drug_id": "CHEMBL1201247", "score": 2.41, "model_name": "qwen3_8b_signed", "split_id": "test_v1"}

```

* `disease_id` (`str`): Canonical OptimusKG disease CURIE.
* `drug_id` (`str`): Canonical OptimusKG drug CURIE.
* `score` (`float`): Finite numeric score. Higher means "more likely to treat".
* `model_name` (`str`): System identifier (e.g., `degree_prior`, `pykeen_rotate_s42`, `llm_signed`).
* `split_id` (`str`): Split identifier (e.g., `test_v1`, `cal_v1`).

## Rules

1. **Same candidate pool:** For each covered disease, a system scores the shared candidate test-drug pool.
2. **Omit unsupported pairs (never score 0):** If a system cannot map or embed a drug/disease (e.g., TxGNN ID misses or isolated KGE test drugs), omit those rows so evaluation can separate true coverage from bad rankings.
3. **No duplicates:** `(disease_id, drug_id, model_name, split_id)` must be unique within a file.
