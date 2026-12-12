# M11 LLM Inference Run Log (`Systems S4 & S5`)

* **Model:** `Qwen/Qwen3-8B-GGUF` (`Qwen3-8B-Q4_K_M.gguf`, 4-bit `Q4_K_M`, registered in Ollama `0.32.0` as `qwen3-8b-hf`)
* **Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,144 MiB` VRAM), Windows, `num_ctx=2048`, `think=False`, `num_predict=1`, `temperature=0.0`
* **Scoring Rule:** $\text{score} = \log P(\text{"Yes"}) - \log P(\text{"No"})$ (`top_logprobs=20`)
* **Baseline Throughput (`M2b` 50-pair benchmark):** `73.38 queries/min` (`814.4 ms` mean latency, `5,513 MiB` peak VRAM)

## 1. Matched-Pair Probe Runs (`data/matched_pairs_v1.parquet`)
*Status: Pending Gate 2 freeze (`matched_pairs_v1.parquet` + `train_subgraph/`).*

| Regime | `split_id` | Pairs Scored | Wall Time | Peak VRAM (MiB) | Output JSONL | Validator Status |
|---|---|---:|---:|---:|---|---|
| `zeroshot` | `probe_v1` | — | — | — | `results/preds/llm_zeroshot.jsonl` | Pending |
| `undirected` | `probe_v1` | — | — | — | `results/preds/llm_undirected.jsonl` | Pending |
| `signed` | `probe_v1` | — | — | — | `results/preds/llm_signed.jsonl` | Pending |
| `shuffled` | `probe_v1` | — | — | — | `results/preds/llm_shuffled.jsonl` | Pending |
| `randomtext` | `probe_v1` | — | — | — | `results/preds/llm_randomtext.jsonl` | Pending |

## 2. Stratified Eligible Test-Disease Runs (`100–200` diseases $\times$ candidate pool)
*Status: Pending Gate 2 freeze (`splits_v1.parquet` + `train_subgraph/`).*

| Regime | `split_id` | Diseases | Drugs / Disease | Total Queries | Wall Time | Identical Coverage? |
|---|---|---:|---:|---:|---|---|
| `zeroshot` | `test_v1` | — | — | — | — | Pending |
| `undirected` | `test_v1` | — | — | — | — | Pending |
| `signed` | `test_v1` | — | — | — | — | Pending |
| `shuffled` | `test_v1` | — | — | — | — | Pending |
| `randomtext` | `test_v1` | — | — | — | — | Pending |
