"""The runs of X1 and X2 as independent units, one per machine (``tools/modal_run.py`` sends each to its own GPU).

    python -m polarity.models.kge.units x1                              # the stage-1 runs
    python -m polarity.models.kge.units x2 --kinds proposed             # the proposed-loss runs: they need no stage-1 result
    python -m polarity.models.kge.units x2 --kinds stage2,proposed --stage1 results/1.0/neg_sampling_grid/stage1
    python -m polarity.models.kge.units x2 --kinds baseline             # the plain-negatives cells with more seeds, in their own folder
    python -m polarity.models.kge.units x4                              # two-tower: one unit per split and variant (all seeds inside it)
    python -m polarity.models.kge.units xh                              # the heads ablation: one unit per cell

A unit is one cell on one split with one seed. It is the same run the notebook makes inside its loops (``notebooks/kge.ipynb``),
written to the same folder, so units run apart and merged give the folders a single machine would have written; the stage tables
are rebuilt from them (``kge.cli tables``). The promoted cells of stage 2 are chosen here, from the finished stage 1, and
handed to each run (``--promoted``): a machine that has only its own run could not choose them.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from polarity.core import arms
from polarity.models.kge import grid
from polarity.models.kge.cli import _stage_name
from polarity.models.kge.trainer import TrainConfig

KINDS = ("stage1", "stage2", "proposed", "baseline")
BASELINE_CELLS = ("uniform_joint", "uniform_decoupled")  # no contraindication negatives: the "before" of the paper's comparison, with the seeds stage 1 did not give them
BASELINE_ROOT = "neg_sampling_grid_baselines"  # kept apart from the grid: the decision gate reads stage2 and proposed, and must not see these


@dataclass(frozen=True)
class Unit:
    kind: str
    split: str
    cell: str
    seed: int

    @property
    def id(self) -> str:
        """A file-name-safe name: ``stage2.cold_drug_tanimoto.uniform_joint.s43``."""
        return f"{self.kind}.{self.split}.{self.cell}.s{self.seed}"

    @property
    def key(self) -> str:
        return "|".join((self.kind, self.split, self.cell, str(self.seed)))

    @staticmethod
    def parse(key: str) -> "Unit":
        kind, split, cell, seed = key.split("|")
        if kind not in KINDS:
            raise ValueError(f"unit kind {kind!r} is none of {KINDS}")
        return Unit(kind, split, cell, int(seed))

    @property
    def root(self) -> str:
        """The folder under results/<release>/ that this unit's stage folder is in."""
        return BASELINE_ROOT if self.kind == "baseline" else "neg_sampling_grid"

    @property
    def stage_dir(self) -> str:
        """Folder under ``root``: ``stage1``, ``stage2``, ``stage2_warm``, ``proposed``... (a baseline is a stage-2 run in its own root)."""
        return _stage_name("stage2" if self.kind == "baseline" else self.kind, self.split)

    @property
    def run_dir(self) -> str:
        return f"{self.stage_dir}/{self.cell}_s{self.seed}"

    def cli_args(self, bench: str | Path, device: str, preset: str, out: str | Path) -> list[str]:
        common = ["--bench", str(bench), "--device", device, "--preset", preset, "--split", self.split, "--out", str(out)]
        if self.kind == "stage1":
            return ["grid", "--stage", "1", *common, "--only", self.cell]  # stage 1 uses the first seed
        if self.kind in ("stage2", "baseline"):
            return ["grid", "--stage", "2", *common, "--seeds", str(self.seed), "--promoted", self.cell]
        return ["proposed", *common, "--seeds", str(self.seed), "--only", self.cell]


def x1_units() -> list[Unit]:
    return [Unit("stage1", arms.selection_split(), c[0], arms.seeds()[0]) for c in grid.neg_sampling_grid(TrainConfig())]


def missing_stage1(stage1_dir: Path | str) -> list[str]:
    return [u.cell for u in x1_units() if not (Path(stage1_dir) / f"{u.cell}_s{u.seed}" / "result.json").exists()]


def x2_units(kinds: Sequence[str], stage1_dir: Path | str | None = None) -> list[Unit]:
    """The stage-2 and proposed-loss runs of the notebook's sections 4 and 5, one unit per cell, split and seed.

    ``stage2`` needs a finished stage 1 in ``stage1_dir``: the cells to promote are chosen from it.
    """
    unknown = sorted(set(kinds) - {"stage2", "proposed", "baseline"})
    if unknown:
        raise ValueError(f"x2 kinds are stage2, proposed and baseline, not {unknown}")
    promoted: list[str] = []
    if "stage2" in kinds:
        if stage1_dir is None or (gap := missing_stage1(stage1_dir)):
            raise SystemExit(f"stage 1 is not complete here (missing {gap if stage1_dir else 'its folder'}): the cells to promote cannot be chosen yet")
        promoted = grid.promote(stage1_dir, arms.k_promote())
    proposed = [c[0] for c in grid.proposed_grid(TrainConfig())]
    plan, extra = arms.stage2_plan(), arms.promoted_extra_plan()
    units: list[Unit] = []
    for split in plan:
        for seed in arms.seeds_for(split, plan):
            units += [Unit("stage2", split, c, seed) for c in promoted] if "stage2" in kinds else []
            units += [Unit("proposed", split, c, seed) for c in proposed] if "proposed" in kinds else []
    for split in plan if "baseline" in kinds else ():
        for seed in arms.seeds_for(split, plan):
            if split == arms.selection_split() and seed == arms.seeds()[0]:
                continue  # that run is the stage-1 one (X1): the baselines have it already
            units += [Unit("baseline", split, c, seed) for c in BASELINE_CELLS]
    for split in extra if "stage2" in kinds else ():
        units += [Unit("stage2", split, c, seed) for seed in arms.seeds_for(split, extra) for c in promoted]
    return units


# ----------------------------------------------------------------------------- X4 (two-tower) and the heads ablation


def x4_units(only: Sequence[str] | None = None) -> list[str]:
    """``split|variant`` for each loop of ``notebooks/twotower.ipynb``; a unit trains every seed of the plan.

    ``only`` picks units by name instead, including splits that are not in the plan (a later check, such as X13's drug-level
    comparison on the other new-drug splits); a name that is not a benchmark split and a variant is refused."""
    from polarity.core.schemas import SPLIT_NAMES
    from polarity.models.twotower import VARIANTS

    if only:
        bad = [k for k in only if k.count("|") != 1 or k.split("|")[0] not in SPLIT_NAMES or k.split("|")[1] not in VARIANTS]
        if bad:
            raise SystemExit(f"not a split|variant unit: {bad}; splits are {', '.join(SPLIT_NAMES)}, variants {', '.join(VARIANTS)}")
        return list(only)
    return [f"{split}|{variant}" for split in arms.splits() for variant in VARIANTS]


def x4_cli_args(key: str, bench: str | Path, device: str, out: str | Path) -> list[str]:
    split, variant = key.split("|")
    return ["train", "--bench", str(bench), "--split", split, "--variant", variant, "--seeds", *map(str, arms.seeds()), "--device", device, "--out", str(out)]


def x4_run_dirs(key: str) -> list[str]:
    split, variant = key.split("|")
    return [f"{variant}_{split}_s{seed}" for seed in arms.seeds()]


def xh_units() -> list[str]:
    """The cells of the heads ablation (``heads_<model>_<split>``): one unit each."""
    return [c[0] for c in grid.head_ablation_cells(TrainConfig())]


def xh_cli_args(cell: str, bench: str | Path, device: str, preset: str, out: str | Path) -> list[str]:
    return ["heads", "--bench", str(bench), "--device", device, "--preset", preset, "--only", cell, "--out", str(out)]


def xh_run_dir(cell: str) -> str:
    return f"{cell}_s{TrainConfig().seed}"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["x1", "x2", "x4", "xh"])
    ap.add_argument("--kinds", default="stage2,proposed")
    ap.add_argument("--stage1", default=None, help="x2 stage2: the finished stage-1 folder to choose the promoted cells from")
    ap.add_argument("--cells", default="", help="x4: comma-separated split|variant units to run instead of the plan's")
    args = ap.parse_args(argv)
    if args.task in ("x4", "xh"):
        keys = x4_units([c for c in args.cells.split(",") if c]) if args.task == "x4" else xh_units()
        dirs = {k: x4_run_dirs(k) if args.task == "x4" else [xh_run_dir(k)] for k in keys}  # what each unit leaves behind: how a launcher knows it is done
        print(json.dumps({"units": keys, "dirs": dirs}))
        return 0
    units = x1_units() if args.task == "x1" else x2_units(args.kinds.split(","), args.stage1)
    print(json.dumps({"units": [u.key for u in units]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
