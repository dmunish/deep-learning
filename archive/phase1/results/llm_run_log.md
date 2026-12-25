# M11 LLM Inference Run Log (`Systems S4 & S5`)

* **Model:** `Qwen/Qwen3-8B-GGUF` (`Qwen3-8B-Q4_K_M.gguf`, `8.2B` params, 4-bit `Q4_K_M`, registered locally in **Ollama `0.32.0`** as `qwen3-8b-hf`, digest `89d19aa37d0827957b1e54b9a49d36f9bb62643e17e59da909acdb6aa01f472c`)
* **Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,144 MiB` VRAM), Windows
* **Inference Settings:** `think=False` (thinking **OFF**), `num_predict=1`, `temperature=0.0`, `num_ctx=2048`, `top_logprobs=20`
* **Context & Seed Settings:** `seed=42` (for both `shuffled` and `randomtext`), `DEC-015` exact-name phenotype leak mask **ON** (`mask_exact_phe_leak=True`), `include_drg_phe_contra=True`, `include_drg_drg=True` (`DEC-010`: `PARENT` omitted, `SYNERGISTIC_INTERACTION` rendered as `DRUG_INTERACTION`)
* **Scoring Rule:** $\text{score} = \log P(\text{"Yes"}) - \log P(\text{"No"})$
* **Baseline Throughput (`M2b` 50-pair benchmark):** `73.38 queries/min` (`814.4 ms` mean latency, `5,513 MiB` peak VRAM)

## 1. Matched-Pair Probe Runs (`data/matched_pairs_v1.parquet`, `1,556` Tier 1 pairs)
*Completed 2026-12-13 (`3h 34m 11s` total wall time across all 5 regimes; `164` diseases, `367` unique drugs, identical `2,263`-row coverage).*

| Regime | `split_id` | Pairs Scored | Matched-Pair Acc (`1,556` pairs) | Output JSONL | Validator Status |
|---|---|---:|---:|---|---|
| `zeroshot` | `probe_v1` | `2,263` | `0.7352` (`1,144.0 / 1,556`) | `results/preds/probe/llm_zeroshot.jsonl` | `[PASS]` |
| `undirected` | `probe_v1` | `2,263` | `0.7564` (`1,177.0 / 1,556`) | `results/preds/probe/llm_undirected.jsonl` | `[PASS]` |
| `signed` | `probe_v1` | `2,263` | **`0.7616`** (`1,185.0 / 1,556`) | `results/preds/probe/llm_signed.jsonl` | `[PASS]` |
| `shuffled` | `probe_v1` | `2,263` | `0.7230` (`1,125.0 / 1,556`) | `results/preds/probe/llm_shuffled.jsonl` | `[PASS]` |
| `randomtext` | `probe_v1` | `2,263` | `0.6941` (`1,080.0 / 1,556`) | `results/preds/probe/llm_randomtext.jsonl` | `[PASS]` |

## 2. Stratified Eligible Test-Disease Runs (`100–200` diseases $\times$ candidate pool)
*Status: Not yet run (optional full-pool LLM extension after Gate 3 / `M14`).*

| Regime | `split_id` | Diseases | Drugs / Disease | Total Queries | Wall Time | Identical Coverage? |
|---|---|---:|---:|---:|---|---|
| `zeroshot` | `test_v1` | — | — | — | — | Pending |
| `undirected` | `test_v1` | — | — | — | — | Pending |
| `signed` | `test_v1` | — | — | — | — | Pending |
| `shuffled` | `test_v1` | — | — | — | — | Pending |
| `randomtext` | `test_v1` | — | — | — | — | Pending |
