"""Command line for the KGE track (the heavy commands want a GPU).

    python -m polarity.models.kge.cli epoch-bench --bench data/releases/pilot --device cuda --cu-per-hour 4.5
    python -m polarity.models.kge.cli grid --bench data/releases/pilot --stage 1 --out results/pilot/neg_sampling_grid
    python -m polarity.models.kge.cli grid --bench data/releases/pilot --stage 2 --out results/pilot/neg_sampling_grid   # seeds: arms.seeds
    python -m polarity.models.kge.cli grid --stage 2 --split warm --seeds 42   # other splits get their own folder: stage2_warm
    python -m polarity.models.kge.cli heads --bench data/releases/pilot --out results/pilot/kge_heads
    python -m polarity.models.kge.cli heads --only heads_rotate_warm --out results/1.0/kge_heads   # one cell of the ablation (the cells run apart)
    python -m polarity.models.kge.cli proposed --bench data/releases/pilot --out results/pilot/neg_sampling_grid --seeds 42 43 44
    python -m polarity.models.kge.cli tables --out results/1.0/neg_sampling_grid/stage1   # rebuild grid_results*.csv after merging runs from several machines
    python -m polarity.models.kge.cli tables --heads --out results/1.0/kge_heads          # the same for heads_results.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

from polarity.core import arms, config, paths, provenance
from polarity.experiments import prospective
from polarity.models import checkpoints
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
                       patience=p["patience"], eval_every=p["eval_every"], checkpoint_every=p.get("checkpoint_every", 1))


def _stage_name(name: str, split: str) -> str:
    """Folder for a stage: plain on the selection split (``stage2``), suffixed elsewhere (``stage2_warm``)."""
    return name if split == arms.selection_split() else f"{name}_{split}"


def _select(cells: list, only: Sequence[str] | None, elsewhere: Sequence[str] = ()) -> list:
    """Restrict a grid to the named cells (smoke runs, convergence checks).

    A name that no grid has is an error, not a no-op. A name that belongs to a sibling grid (``elsewhere``: the cells of the
    other grids, or of this one but not promoted) is skipped here, so one ``--only`` list can serve every command of a notebook.
    """
    if not only:
        return cells
    names = {c[0] for c in cells}
    missing = sorted(set(only) - names - set(elsewhere))
    if missing:
        raise SystemExit(f"--only: no such cell {missing}; this grid has: {', '.join(c[0] for c in cells)}")
    chosen = [c for c in cells if c[0] in set(only)]
    if not chosen:  # every name belongs to another grid: running nothing would look like success
        raise SystemExit(f"--only: none of {sorted(only)} is a cell this command runs; it runs: {', '.join(c[0] for c in cells) or '(none)'}")
    return chosen


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["epoch-bench", "grid", "heads", "proposed", "aggregate", "tables"])
    ap.add_argument("--bench", default=str(paths.release_dir()))
    ap.add_argument("--split", default=None, help="default: the selection split (config/training.yaml arms.selection_split)")
    ap.add_argument("--out", default=str(paths.results_dir() / "neg_sampling_grid"))
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: arms.seeds (stage 1 uses the first only)")
    ap.add_argument("--k-promote", type=int, default=None, help="default: arms.k_promote")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--preset", default=_KGE["default_preset"], choices=sorted(_KGE["presets"]),
                    help="named training budget from config/training.yaml; the flags below override it")
    ap.add_argument("--dim", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--promoted", nargs="+", default=None, metavar="CELL",
                    help="stage 2: rerun these cells instead of choosing them from out/stage1 (a machine that holds one run cannot choose)")
    ap.add_argument("--only", nargs="+", default=None, metavar="CELL", help="grid/proposed/heads: run only these named cells")
    ap.add_argument("--heads", action="store_true", help="tables: rebuild heads_results.csv (the heads ablation) instead of the grid tables")
    ap.add_argument("--no-temporal", action="store_true", help="skip the Open Targets temporal-test scoring (default: config/training.yaml)")
    ap.add_argument("--keep-checkpoints", choices=checkpoints.KEEP, default=None,
                    help="what to keep of the weights after a run (default: config/training.yaml)")
    ap.add_argument("--cu-per-hour", type=float, default=None, help="compute units billed per hour of runtime, if your machine is billed that way")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "tables":  # a view of the run folders already there: no run, so nothing to stamp
        rows = grid.rebuild_head_table(args.out) if args.heads else grid.rebuild_tables(args.out)
        print(f"{len(rows)} {'rows' if args.heads else 'runs'} -> {Path(args.out) / ('heads_results.csv' if args.heads else 'grid_results.csv')}")
        return 0
    args.split = args.split or arms.selection_split()
    args.seeds = args.seeds or list(arms.seeds())
    args.k_promote = args.k_promote or arms.k_promote()
    base = _base(args)
    out = Path(args.out)
    temporal_enabled = False if args.no_temporal else prospective.temporal_enabled()
    keep = args.keep_checkpoints or checkpoints.default_keep()
    provenance.stamp(out, args.bench, command=f"polarity.models.kge.cli {args.cmd}", preset=args.preset, split=args.split,
                     seeds=args.seeds, temporal=temporal_enabled, keep_checkpoints=keep)
    run_kw = {"temporal": prospective.load_temporal(args.bench, args.split, enabled=temporal_enabled)
              if args.cmd in ("grid", "proposed") else None, "keep_checkpoints": keep}

    if args.cmd == "epoch-bench":  # Day-2 gate: wall-clock + CU/hr for one epoch, and resume check
        g = load_graph(args.bench, args.split)
        tr = Trainer(g, with_(base, epochs=1), out / "epoch_bench_ckpt")
        t0 = time.time()
        tr.fit()
        sec = time.time() - t0
        # seconds_per_epoch is the whole one-epoch fit: the epoch plus the final scoring of the validation, calibration and test
        # sets. The training epoch alone is train_seconds_per_epoch; a long run pays the scoring once per evaluation, not per epoch.
        train = float(tr.history[0]["seconds"])
        rep = {"seconds_per_epoch": sec, "train_seconds_per_epoch": round(train, 1), "scoring_seconds": round(sec - train, 1),
               "steps_per_epoch": tr.steps_per_epoch(), "n_entities": g.n_entities,
               "bg_triples": int(len(g.bg)), "ind": int(len(g.ind)), "contra": int(len(g.contra)),
               "resume_ok": (out / "epoch_bench_ckpt" / "last.pt").exists()}
        if str(args.device).startswith("cuda"):
            import torch

            rep["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)  # sizes the hardware requirement
        if args.cu_per_hour:
            rep["cu_per_epoch"] = sec / 3600 * args.cu_per_hour
            rep["cu_for_100_epochs"] = rep["cu_per_epoch"] * 100
        out.mkdir(parents=True, exist_ok=True)
        (out / "epoch_bench.json").write_text(json.dumps(rep, indent=1))
        checkpoints.apply_policy(out / "epoch_bench_ckpt", keep)  # resume_ok was read above; the weights are not results
        print(json.dumps(rep, indent=1))
        return 0

    if args.cmd == "grid":
        if args.stage == 1:
            cells = grid.neg_sampling_grid(base)
            seeds = args.seeds[:1]
        else:
            known = [c for c in grid.neg_sampling_grid(base) + grid.proposed_grid(base)]
            if args.promoted and (bad := sorted(set(args.promoted) - {c[0] for c in known})):
                raise SystemExit(f"--promoted: no such cell {bad}")
            promoted = set(args.promoted or grid.promote(out / "stage1", args.k_promote))  # else from the selection split's stage 1
            cells = [c for c in known if c[0] in promoted]
            seeds = args.seeds
        cells = _select(cells, args.only, [c[0] for c in grid.neg_sampling_grid(base) + grid.proposed_grid(base)])
        stage_dir = out / _stage_name(f"stage{args.stage}", args.split)
        rows = grid.run_grid(args.bench, args.split, cells, stage_dir, seeds=seeds, **run_kw)
        print(f"{len(rows)} runs -> {stage_dir / 'grid_results.csv'}")
        return 0

    if args.cmd == "proposed":
        rows = grid.run_grid(args.bench, args.split, _select(grid.proposed_grid(base), args.only, [c[0] for c in grid.neg_sampling_grid(base)]),
                             out / _stage_name("proposed", args.split), seeds=args.seeds, **run_kw)
        print(f"{len(rows)} runs")
        return 0

    if args.cmd == "heads":
        rows, temporal_by_split = [], {}
        for name, split, cfg in _select(grid.head_ablation_cells(base), args.only):
            g = load_graph(args.bench, split)
            if split not in temporal_by_split:
                temporal_by_split[split] = prospective.load_temporal(args.bench, split, enabled=temporal_enabled)
            res = grid.run_cell(g, name, cfg, out, heads=("ind", "diff", "dual"), temporal=temporal_by_split[split],
                                keep_checkpoints=keep)
            rows += grid.head_rows(res, name, split, cfg.model)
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
