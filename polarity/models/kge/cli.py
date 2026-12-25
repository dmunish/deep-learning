"""Command line for the Phase 2 KGE track (all heavy commands are GPU/Colab tasks).

    python -m polarity.models.kge.cli epoch-bench --bench data/releases/pilot --device cuda --cu-per-hour 4.5
    python -m polarity.models.kge.cli grid --bench data/releases/pilot --stage 1 --out results/pilot/neg_sampling_grid
    python -m polarity.models.kge.cli grid --bench data/releases/pilot --stage 2 --out results/pilot/neg_sampling_grid --seeds 42 43 44
    python -m polarity.models.kge.cli heads --bench data/releases/pilot --out results/pilot/kge_heads
    python -m polarity.models.kge.cli proposed --bench data/releases/pilot --out results/pilot/neg_sampling_grid --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

from polarity.core import paths
from polarity.core import config, paths
from polarity.models.kge import grid
from polarity.models.kge.data import load_graph
from polarity.models.kge.trainer import TrainConfig, Trainer, with_


_KGE = config.section("training")["kge"]


def _base(args: argparse.Namespace) -> TrainConfig:
    p = dict(_KGE["presets"][args.preset])
    for k, v in (("dim", args.dim), ("epochs", args.epochs), ("batch", args.batch), ("patience", args.patience),
                 ("eval_every", args.eval_every)):
        if v is not None:
            p[k] = v
    return TrainConfig(dim=p["dim"], epochs=p["epochs"], batch_bg=p["batch"], device=args.device,
                       patience=p["patience"], eval_every=p["eval_every"])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["epoch-bench", "grid", "heads", "proposed", "aggregate"])
    ap.add_argument("--bench", default=str(paths.release_dir()))
    ap.add_argument("--split", default="cold_drug_tanimoto")
    ap.add_argument("--out", default=str(paths.results_dir() / "neg_sampling_grid"))
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--k-promote", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--preset", default=_KGE["default_preset"], choices=sorted(_KGE["presets"]),
                    help="named training budget from config/training.yaml; the flags below override it")
    ap.add_argument("--dim", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--cu-per-hour", type=float, default=None, help="Colab compute units per hour of your runtime")
    args = ap.parse_args(argv)
    base = _base(args)
    out = Path(args.out)

    if args.cmd == "epoch-bench":  # Day-2 gate: wall-clock + CU/hr for one epoch, and resume check
        g = load_graph(args.bench, args.split)
        tr = Trainer(g, with_(base, epochs=1), out / "epoch_bench_ckpt")
        t0 = time.time()
        tr.fit()
        sec = time.time() - t0
        rep = {"seconds_per_epoch": sec, "steps_per_epoch": tr.steps_per_epoch(), "n_entities": g.n_entities,
               "bg_triples": int(len(g.bg)), "ind": int(len(g.ind)), "contra": int(len(g.contra)),
               "resume_ok": (out / "epoch_bench_ckpt" / "last.pt").exists()}
        if args.cu_per_hour:
            rep["cu_per_epoch"] = sec / 3600 * args.cu_per_hour
            rep["cu_for_100_epochs"] = rep["cu_per_epoch"] * 100
        out.mkdir(parents=True, exist_ok=True)
        (out / "epoch_bench.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
        return 0

    if args.cmd == "grid":
        if args.stage == 1:
            cells = grid.neg_sampling_grid(base)
            seeds = args.seeds[:1]
        else:
            promoted = set(grid.promote(out / "stage1", args.k_promote))
            cells = [c for c in grid.neg_sampling_grid(base) + grid.proposed_grid(base) if c[0] in promoted]
            seeds = args.seeds
        rows = grid.run_grid(args.bench, args.split, cells, out / f"stage{args.stage}", seeds=seeds)
        print(f"{len(rows)} runs -> {out / f'stage{args.stage}' / 'grid_results.csv'}")
        return 0

    if args.cmd == "proposed":
        rows = grid.run_grid(args.bench, args.split, grid.proposed_grid(base), out / "proposed", seeds=args.seeds)
        print(f"{len(rows)} runs")
        return 0

    if args.cmd == "heads":
        rows = []
        for name, split, cfg in grid.head_ablation_cells(base):
            g = load_graph(args.bench, split)
            res = grid.run_cell(g, name, cfg, out, heads=("ind", "diff", "dual"))
            for head, per_part in (res.get("heads") or {}).items():
                rows.append({"cell": name, "split": split, "model": cfg.model, "head": head,
                             **{k: per_part["test"].get(k) for k in ("hits_at_10", "mrr", "polarity_auroc", "matched_pair_acc")}})
        grid.write_table(rows, out / "heads_results.csv")
        return 0

    if args.cmd == "aggregate":
        import csv

        rows = list(csv.DictReader((out / "grid_results.csv").open(encoding="utf-8")))
        for r in rows:
            for k in ("hits_at_10", "polarity_auroc", "matched_pair_acc", "harm_at_10", *grid.SHORTCUT_KEYS):
                r[k] = float(r[k]) if r.get(k) not in (None, "") else None
        grid.write_table(grid.aggregate_seeds(rows), out / "grid_seed_summary.csv")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
