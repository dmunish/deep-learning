"""Score the prospective queries with trained deep models (GPU task: needs the checkpoints from the grid / two-tower runs).

    python -m polarity.experiments.prospective_models --kind kge --cells results/pilot/neg_sampling_grid/stage2/proposed_a0.25_lc1_s42 \
        --bench data/releases/pilot --split warm --device cuda --out results/pilot/prospective_models
    python -m polarity.experiments.prospective_models --kind twotower --cells results/pilot/twotower/decoupled_cold_drug_tanimoto_s42 ...

Uses the same queries, controls and metrics as ``prospective_cpu`` so the rows are directly comparable with the
priors and tabular models, and reports the drug-clustered bootstrap CI for every model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from polarity.core import paths
import polars as pl
import torch

from polarity.experiments import prospective as P
from polarity.eval import harness as H


def cfg_from_dict(d: dict):
    from polarity.models.kge.sampling import NegConfig
    from polarity.models.kge.trainer import TrainConfig

    d = dict(d)
    return TrainConfig(neg=NegConfig(**d.pop("neg")), **d)


def score_queries_kge(cell: Path, bench: Path, split: str, queries: pl.DataFrame, device: str = "cpu") -> H.Scores:
    from polarity.models.kge import models
    from polarity.models.kge.data import load_graph
    from polarity.models.kge.trainer import score_partition

    cfg = cfg_from_dict(json.loads((cell / "result.json").read_text(encoding="utf-8"))["config"])
    graph = load_graph(bench, split)
    model = models.make_model(cfg.model, graph.n_entities, graph.n_relations, cfg.dim, cfg.gamma).to(device)
    ck = cell / "ckpt"
    if (ck / "best.pt").exists():
        model.load_state_dict(torch.load(ck / "best.pt", map_location=device))
    else:
        model.load_state_dict(torch.load(ck / "last.pt", map_location=device, weights_only=False)["model"])
    return score_partition(model, graph, P.query_eval_set(queries), cfg.head, device=device)


def score_queries_twotower(cell: Path, bench: Path, split: str, queries: pl.DataFrame, device: str = "cpu") -> H.Scores:
    from polarity.models.twotower import TwoTowerConfig, TwoTowerTrainer

    cfg = json.loads((cell / "result.json").read_text(encoding="utf-8"))["config"]
    tr = TwoTowerTrainer(bench, split, TwoTowerConfig(**{**cfg, "device": device}), cell / "ckpt")
    if (cell / "ckpt" / "best.pt").exists():
        tr.model.load_state_dict(torch.load(cell / "ckpt" / "best.pt", map_location=device))
    else:
        tr.load()
    return tr.score(P.query_eval_set(queries))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["kge", "twotower"], required=True)
    ap.add_argument("--cells", nargs="+", type=Path, required=True)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--split", default="warm")
    ap.add_argument("--old", type=Path, default=paths.external_dir() / "ot" / "warn_25.03.parquet")
    ap.add_argument("--new", type=Path, default=paths.external_dir() / "ot" / "warn_26.06.parquet")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "prospective_models")
    a = ap.parse_args(argv)
    queries, cov, info = P.prepare_queries(a.bench, pl.read_parquet(a.old), pl.read_parquet(a.new), split=a.split)
    fn = score_queries_kge if a.kind == "kge" else score_queries_twotower
    scores = {c.name: fn(c, a.bench, a.split, queries, a.device) for c in a.cells}
    res = {**info, "kind": a.kind, "results": P.evaluate_with_priors(queries, scores, cov)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.kind}_{a.split}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    for name, m in res["results"].items():
        print(f"{name:40s}", {k: (None if m.get(k) is None else round(m[k], 3)) for k in ("harm_auroc", "harm_auroc_matched", "paired_acc")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
