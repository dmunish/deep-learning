# Polarity

**Can a drug-repurposing model tell a drug that helps a disease from one that harms it?**

Repurposing models rank approved drugs for a disease and are scored on whether known treatments rank high. They are
not scored on what else sits near the top. A drug that is contraindicated, withdrawn or carries a boxed warning for
a disease can look as "plausible" as a real treatment, because to the training objective it is just another
connected pair. We call this *polarity blindness*. This repository holds the benchmark, the metrics, the experiments
and the paper that measure it.

The central finding so far: gains in "helpful versus harmful" accuracy from training on known contraindications are
largely a *popularity shortcut* (well-connected drugs are more often harmful), and they shrink or vanish under
stricter controls. Details and the numbers behind each claim: [docs/status/METRICS.md](docs/status/METRICS.md).

## Where things are

| Path | What |
|---|---|
| `config/` | **All configuration**: paths, benchmark build, data sources and licences, training budgets, LLM probe |
| `polarity/` | The package: `core` (config, paths, schemas), `data` (hub, build, splits, matching, leakage), `eval` (metrics, shortcut controls, stats, decision gate), `models` (KGE, two-tower, KEGG baseline, LLM probe), `experiments`, `reporting`, `tracking` |
| `plan/` | **Plan and progress**: `plan.yaml` (tasks, gates, risks) and `ledger.yaml` (every quoted number and where it comes from) |
| `docs/status/` | Generated from `plan/`: `STATUS.md` (decisions, gates, tasks), `HOWTO.md` (steps for whoever runs a task), risks, metrics. Never edited by hand |
| `data/` | Rebuilt or downloaded by the data hub; only release manifests are committed ([data/README.md](data/README.md)) |
| `results/<release>/` | Outputs, one folder per benchmark release |
| `paper/` | The paper (Typst) |
| `archive/` | Frozen Phase 1 data/results/paper and the pilot plan |
| `tests/` | Unit tests (CPU only) |

More: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/runbook.md](docs/runbook.md) (steps for the GPU runs) · [docs/decisions.md](docs/decisions.md) · [docs/datasheet.md](docs/datasheet.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

## Quick start

```bash
pip install -r requirements.txt      # GPU machines: install the CUDA build of torch first
make test                            # CPU unit tests
make data-status                     # what data is on this machine
python -m polarity.data.hub pull     # get the released benchmark (or `make build` to build it yourself)
make status                          # regenerate docs/status/ from plan/
```

Run `make help` for every target. Machine-specific locations (another laptop, a shared disk, a GPU machine) are environment variables, not edits:
`POLARITY_DATA_DIR`, `POLARITY_RESULTS_DIR`, `POLARITY_BENCHMARK_VERSION`.

## How the work is organised

1. **Data first.** One build, from pinned inputs, produces a versioned release with a manifest of file and input
   hashes. Every result is written under the release it was computed on.
2. **Experiments** read the release and write `results/<release>/...` (grid of negative-sampling strategies, a
   two-tower model for unseen drugs, a KEGG pathway baseline, an LLM probe with drug-name masking, a temporal test on
   safety warnings issued after the training snapshot).
3. **Claims** come from the ledger: numbers in the paper are read from result files, never typed.

## History

* **Phase 1** (tag `phase2-pilot`, branch `main` before this tree): audit of one model family, single seed.
* **Pilot** (`results/pilot/`): the first Benchmark on OptimusKG-only labels with the full experiment suite, run at a
  small budget (15 epochs, dimension 128). Kept as a pilot, not as headline results.
* **Phase 3** (this tree): one authoritative data build, then everything rerun on it.
