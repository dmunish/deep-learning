# Phase 2 (`src/v2`) — module map, CLI, and tasks left for you

Branch: `feat/phase-2-implementation`. Everything here was built and tested on CPU only (`make v2-test`).
No GPU job has been run. Decisions: DEC-017..DEC-020 in [decisions.md](decisions.md).

## Module map
| Module | Purpose |
|---|---|
| `schemas.py` | Frozen 7-file contract, tiers, split names, validators |
| `benchmark/` | `build.py` (CLI), `splits.py`, `matching.py`, `leakage.py`, `features.py`, `external_check.py`, `datasheet.py` |
| `mock.py` | 200-node synthetic benchmark through the real builder |
| `eval/` | `harness.py` (per-tier/per-disease metrics, thresholds on cal), `stats.py` (bootstrap, permutation, BH) |
| `kge/` | pure-PyTorch RotatE/ComplEx, negative-sampling grid, decoupled curriculum loss, resumable trainer, `cli.py` |
| `twotower.py` | inductive two-tower model + GBDT sanity baseline |
| `symbolic.py` | KEGG signed-path baseline |
| `llm/` | masking, 6 regimes, scoring, `modal_probe.py` |
| `diagnostics/phase1.py` | Track 0 (artifact check, degree AUROC, paired probe, dual polarity, sign gap) |
| `reporting.py` | figures and tables |

See [gpu_runbook.md](gpu_runbook.md) for the ordered GPU/Colab/Modal steps and the decision gate.

Added after the first pass: `mechanism.py` (synthetic polarity-blindness sweep), `eval/shortcut.py` (matched and within-drug polarity),
`eval/cli.py` (score any predictions file), `decision_gate.py`, `prospective.py` (temporal test), `baselines_cpu.py` (priors + GBDT on the real benchmark),
`twotower.py` CLI, and the draft in `paper_v2/`.

## CPU commands (done or runnable now)
```
make v2-test        # tests/v2
make v2-mock        # synthetic benchmark
make v2-benchmark   # real Benchmark v2 from data/ (1-2 min CPU)
make v2-datasheet
make v2-diagnostics
make v2-mechanism      # synthetic sweep, ~2.5 min
make v2-cpu-baselines  # priors + GBDT on data/benchmark_v2, ~10 min
```

## Tasks for you (not run here)
### GPU / Colab
1. `python -m src.v2.kge.cli epoch-bench --cu-per-hour <rate>` (Day-2 gate; sets the grid budget)
2. `python -m src.v2.kge.cli grid --stage 1`, then `grid --stage 2 --seeds 42 43 44`
3. `python -m src.v2.kge.cli proposed` (decoupled curriculum), `heads`, `aggregate`
4. Train `TwoTowerTrainer` (no CLI; see `tests/v2/test_twotower.py` for usage) on the best split
5. Run `sign-gap` on the Phase 1 KGE checkpoints from Drive (M0.1), and rerun `degree-auroc` with KGE prediction files
6. Phase 1 `M8` multi-seed and `M11` full test pool, if still wanted

### Modal (LLM probe)
1. `python -m src.v2.llm.modal_probe preflight` (HF gated access for Llama-3.1-8B and TxGemma-27B; verify prices/throughput, which are placeholders)
2. `run --dry-run`, then `run` (about 600 pairs, $10 cap), then `analyze`

### Data / manual (no GPU)
1. `make v2-external` (DrugCentral -> `drugcentral_contraindications.csv` and `atc.csv`, SIDER, KEGG, Open Targets) then `make v2-external-extra` (ChEMBL withdrawn -> `withdrawn.csv`; SIDEKICK -> `sidekick.csv`, 160 MB download, needs `rdflib` and about 3-4 GB RAM). Run `python -m src.v2.benchmark.external_fetch sidekick --inspect` first to confirm the vocabulary. Then rebuild (fills `contraindication_rel`, `withdrawn`, true ATC split)
2. `pip install umap-learn`, rebuild (true UMAP split)
3. KEGG KGML plus entrez-to-symbol map -> pathway edges CSV for `symbolic.py`
4. Two Open Targets snapshots (or a PharMeBINet slice) for `external_check`
5. Upload the benchmark release and manifest to the Modal Volume and Drive
6. Pin vllm/modal versions after the smoke test
7. Clinical validation (DEC-016) remains undone
