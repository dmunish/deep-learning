"""Where does the time of a KGE run go? Runs a few epochs of one grid cell with a timer around every step and prints the table.

    python tools/profile_run.py                          # 6 epochs of uniform_joint at the full preset, on cuda
    python tools/profile_run.py --epochs 3 --device cpu --preset smoke

Nothing in the package depends on this file. It found (task E16) that the validation check costs 1.5 s, saving the 590 MB resume file 2.6 s
and the final scoring 41 s, so a 40-epoch size-256 run is about 22 minutes on a T4. A run that takes much longer than that was on a slow machine.
"""
import argparse
import collections
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", default="6")
ap.add_argument("--preset", default="full")
ap.add_argument("--device", default="cuda")
ap.add_argument("--only", default="uniform_joint")
ap.add_argument("--release", default="1.0")
ap.add_argument("--out", default=None)
args = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from polarity import nb  # noqa: E402

BENCH = nb.use_release(args.release)
import torch
from polarity.eval import harness as H
from polarity.models.kge import cli, grid, trainer as TR

T = collections.defaultdict(list)
def timed(owner, name, label=None):
    f = getattr(owner, name); label = label or name
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); T[label].append(time.perf_counter() - t); return r
    setattr(owner, name, g)
for n in ("train_epoch", "evaluate_val", "save_checkpoint", "_update_pareto", "finalize"): timed(TR.Trainer, n)
timed(TR, "score_partition"); timed(H, "per_disease_metrics"); timed(H, "evaluate"); timed(torch, "save", "torch.save")
timed(grid, "write_predictions_jsonl"); timed(grid.D, "collect", "diagnostics.collect")
sizes = []
_orig_save = TR.Trainer.save_checkpoint
def save_and_size(self):
    _orig_save(self); sizes.append(os.path.getsize(self.ckpt_dir / "last.pt") / 1e6)
TR.Trainer.save_checkpoint = save_and_size

t0 = time.perf_counter()
rc = cli.main(["grid", "--stage", "1", "--bench", str(BENCH), "--preset", args.preset, "--device", args.device, "--no-temporal", "--only", args.only,
               "--epochs", args.epochs, "--out", args.out or str(ROOT / "results" / args.release / "e16_profile")])
total = time.perf_counter() - t0
print(f"\n=== PROFILE ({args.epochs} epochs, preset {args.preset}, exit {rc}) whole cell: {total:.1f} s ===")
print(f"{'step':<26}{'calls':>6}{'total s':>10}{'mean s':>9}{'max s':>9}")
for k, v in sorted(T.items(), key=lambda kv: -sum(kv[1])):
    print(f"{k:<26}{len(v):>6}{sum(v):>10.1f}{sum(v)/len(v):>9.2f}{max(v):>9.2f}")
print("resume file size (MB) after each save:", [round(s) for s in sizes])
print("per-call seconds: train_epoch", [round(x, 1) for x in T["train_epoch"]], "| evaluate_val", [round(x, 1) for x in T["evaluate_val"]], "| save_checkpoint", [round(x, 1) for x in T["save_checkpoint"]])
