# Reproducing the results

This file lists, in order, the commands that regenerate every table and figure of the paper
(`paper/paper.typ`). All paths are relative to the repository root. Seed 42 is used everywhere.
The commands below run in the Python environment from `requirements.txt` (Python 3.10+).
The embedding training needs a GPU (we used a free Colab T4), the TxGNN export needs a 12 GB-RAM
machine, and the language-model probe needs a GPU with about 6 GB of memory.

```powershell
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install rdkit optimuskg      # needed for the splits and for downloading the raw graph
python -m pytest src/test -q     # about 210 tests, CPU only
```

## 0. Data

| What | Where it comes from |
|---|---|
| OptimusKG v3.2 (raw graph) | Public. Download with the `optimuskg` package; the notebooks `B/01_m1a_optimuskg_audit.ipynb` and `B/02_m4_subgraph_and_sets.ipynb` build `data/drug_centric_subgraph/{nodes,edges}.parquet` |
| Benchmark files (`harm_benefit_sets.parquet`, `splits_v1.parquet`, `matched_pairs_v1.parquet`, `phenotype_path_flags_v1.parquet`) | Rebuilt by steps 1-4 below. Their SHA-256 hashes are in `results/gate2_manifest.json` |
| TxGNN predictions | The `TxGNNExplorer_v2` release (file `full_graph_split1_eval.pkl`, 3.6 GB) |
| Qwen3-8B | `Qwen3-8B-Q4_K_M.gguf` (see `src/models/llm/download_hf_gguf.py`), served by Ollama |

Check that your copy of the benchmark files matches ours:

```powershell
python -m src.data.gate2_manifest --data-dir data --verify results/gate2_manifest.json
```

## 1. Benchmark construction (CPU, minutes)

```powershell
python -m src.data.build_sets --subgraph-dir data/drug_centric_subgraph
python -m src.data.build_splits --subgraph-dir data/drug_centric_subgraph --out-dir data --sets data/harm_benefit_sets.parquet
python -m src.data.check_leakage --splits data/splits_v1.parquet --train-subgraph data/train_subgraph --subgraph-dir data/drug_centric_subgraph
python -m src.data.build_matched_pairs --sets data/harm_benefit_sets.parquet --splits data/splits_v1.parquet --train-subgraph data/train_subgraph
python -m src.data.check_phenotype_path_leak --out-parquet data/phenotype_path_flags_v1.parquet
```

## 2. Systems

**S1, graph heuristics (CPU):**

```powershell
python -m src.models.baselines --data-dir data --harm-tiers 1 --out-dir results/preds_baselines --out-csv results/baselines.csv
```

**S3, RotatE ablation (GPU; about 22 minutes per mode on a Colab T4):**

```powershell
foreach ($m in "blind","undirected","typed","harm_aware") {
  python -m src.models.kge.train --data-dir data --ablation-mode $m --seeds 42 --epochs 20 --drop-all-drg-drg `
    --out-dir results/preds --out-log results/kge/kge_log_$m.csv --out-curves results/kge/kge_curves_$m.json
}
```

**S2, TxGNN (CPU, 12 GB RAM; about 30 seconds with the streaming reader):**

```powershell
python -m src.models.txgnn.infer --data-dir data --eval-pkl full_graph_split1_eval.pkl --no-review-filter --stream
```

**S4-S5, Qwen3-8B (GPU; about 3.5 hours for the five regimes on an RTX 3050).** Register the model in
Ollama (see `results/llm_run_log.md` for the exact settings: `think=False`, temperature 0, context 2048, seed 42), then:

```powershell
python -m src.models.llm.run_inference --data-dir data --use-matched-pairs --pair-tier 1 --split-id probe_v1 --pred-dir results/preds/probe
```

Validate any prediction file before using it:

```powershell
python -m src.eval.validate_predictions results/preds/*.jsonl results/preds/probe/*.jsonl
```

## 3. Evaluation, tables and figures

```powershell
# Tier 1 metrics for the full-pool systems
python -m src.eval.run --predictions results/preds/*.jsonl results/preds_baselines/*.jsonl `
  --sets data/harm_benefit_sets.parquet --splits data/splits_v1.parquet --train-edges data/train_subgraph/edges.parquet `
  --nodes data/train_subgraph/nodes.parquet --matched-pairs data/matched_pairs_v1.parquet --harm-tiers 1 --n-boot 500 `
  --out-csv results/eval_all_tier1.csv

# The same, without the pairs flagged by the phenotype-path leak check
# (add:  --exclude-flagged data/phenotype_path_flags_v1.parquet --out-csv results/eval_all_tier1_no_flagged.csv)

# Language-model probe (scores only the two drugs of each matched pair)
python -m src.eval.run --predictions results/preds/probe/*.jsonl --sets data/harm_benefit_sets.parquet `
  --splits data/splits_v1.parquet --train-edges data/train_subgraph/edges.parquet --matched-pairs data/matched_pairs_v1.parquet `
  --harm-tiers 1 --n-boot 500 --out-csv results/eval_llm_probe_tier1.csv

# Every system on exactly the same matched pairs
python -m src.eval.common_support --predictions results/preds/*.jsonl results/preds_baselines/*.jsonl results/preds/probe/*.jsonl

# Figures
python -m src.eval.make_figures
```

## 4. Paper and slides

The tables in the paper and slides are read from `results/*.csv` when they are compiled.

```powershell
python -c "import typst; typst.compile('paper/paper.typ', output='paper/paper.pdf', root='.')"
python -c "import typst; typst.compile('paper/slides.typ', output='paper/slides.pdf', root='.')"
```

(`pip install typst` provides the compiler; the Typst command line also works:
`typst compile --root . paper/paper.typ paper/paper.pdf`.)

## Known differences you may see

- Bootstrap intervals depend on the number of draws (`--n-boot`) and the seed; values move in the third decimal.
- `Lift@10` changes slightly between runs (random degree-matched draws), so it is not reported as a headline metric.
- GPU runs (KGE, LLM) are not bit-for-bit reproducible across hardware; expect small differences in the last digits.
