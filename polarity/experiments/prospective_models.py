"""Collect the temporal-test scores of the deep models and compare them with the disease-blind priors.

Every deep-model run (KGE grid, two-tower) scores the Open Targets temporal queries itself, with the model it just
trained, and writes ``preds_temporal.jsonl`` and ``temporal_info.json`` next to its other outputs. This step only reads
those files: no checkpoint, no GPU.

    python -m polarity.experiments.prospective_models --cells results/1.0/neg_sampling_grid/stage2/proposed_a0.25_lc1_s42 \
        results/1.0/twotower/decoupled_cold_drug_tanimoto_s42 --bench data/releases/1.0 --out results/1.0/prospective_models

Runs are grouped by the split they were trained on (one output file per split). The queries are rebuilt from the
release and the Open Targets snapshots and must match, by hash, the ones each run was scored on: a run scored on
different queries (another release or other snapshots) is refused rather than pooled.

Uses the same queries, controls and metrics as ``prospective_cpu``, so the rows are directly comparable with the
priors and tabular models, and reports the drug-clustered bootstrap CI for every model.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from polarity.core import paths, provenance
from polarity.eval import cli as eval_cli
from polarity.experiments import prospective as P


def collect(cells: Sequence[Path], bench: Path, ot_dir: Path | None = None) -> dict[str, dict]:
    """``{split: result}`` for the given run folders."""
    by_split: dict[str, list[tuple[Path, dict]]] = defaultdict(list)
    for cell in cells:
        info_file, preds = cell / P.TEMPORAL_INFO, cell / P.TEMPORAL_PREDS
        if not info_file.exists() or not preds.exists():
            raise SystemExit(f"{cell} has no temporal scores: it was run with --no-temporal, or before they were produced in-run")
        info = json.loads(info_file.read_text(encoding="utf-8"))
        by_split[info["split"]].append((cell, info))
    out: dict[str, dict] = {}
    for split, group in by_split.items():
        ts = P.load_temporal(bench, split, ot_dir=ot_dir, enabled=True)
        bad = [c.name for c, info in group if info["queries_sha256"] != ts.signature]
        if bad:
            raise SystemExit(f"{bad} were scored on different temporal queries than the current release and snapshots "
                             "produce; rerun them, or pass the matching --bench / --ot-dir")
        scores = {c.name: eval_cli.read_scores([c / P.TEMPORAL_PREDS]) for c, _ in group}
        out[split] = {**ts.info, "results": P.evaluate_with_priors(ts.queries, scores, ts.cov)}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="+", type=Path, required=True, help="run folders that contain preds_temporal.jsonl")
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--ot-dir", type=Path, default=None, help="folder with the Open Targets snapshots (default: data/external/ot)")
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "prospective_models")
    a = ap.parse_args(argv)
    provenance.stamp(a.out, a.bench, command="polarity.experiments.prospective_models", cells=[c.name for c in a.cells])
    a.out.mkdir(parents=True, exist_ok=True)
    for split, res in collect(a.cells, a.bench, a.ot_dir).items():
        (a.out / f"temporal_{split}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print(f"== trained on {split}")
        for name, m in res["results"].items():
            print(f"{name:44s}", {k: (None if m.get(k) is None else round(m[k], 3))
                                  for k in ("harm_auroc", "harm_auroc_matched", "paired_acc")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
