"""Pre-registered decision gate for the decoupled curriculum loss (plan Step 2).

Question: does the proposed loss beat *joint contraindication negatives* on a shortcut-robust polarity metric,
without collapsing ranking utility? The rule is fixed here, before any real result exists:

1. Within each family the representative cell is chosen on the **cal** partition (never test) by
   ``cal[sc_within_drug] + cal[hits_at_10]``.
2. On **test**, paired by seed, the candidate wins iff ALL of:
   * mean paired gain in ``sc_within_drug`` >= ``margin`` (0.01), and ``sc_matched_degree`` gain >= 0, or
     ``harm_at_10`` falls by >= ``margin``;
   * ``hits_at_10`` falls by at most ``hits_tol`` (0.02, absolute);
   * the primary gain is positive in at least 2/3 of seeds (needs >= 3 seeds; fewer is reported as inconclusive).
3. Otherwise the loss is reported as a negative / partial result and the paper leads with the mechanism and
   the shortcut audit. Nothing here is tuned after seeing results.

    python -m polarity.eval.decision_gate --test results/pilot/neg_sampling_grid/proposed/grid_results.csv ...
"""

from __future__ import annotations

from polarity.core import paths, provenance

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

BASELINE_PREFIXES = ("contra_global",)
CANDIDATE_PREFIXES = ("proposed",)
METRICS = ("hits_at_10", "harm_at_10", "sc_within_drug", "sc_matched_degree", "sc_matched_n_ind", "polarity_auroc")


def _num(v: Any) -> float | None:
    try:
        return None if v in (None, "", "n/a") else float(v)
    except (TypeError, ValueError):
        return None


def load_rows(paths: Sequence[Path | str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        with Path(p).open(encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    return rows


def _by_cell(rows: Sequence[Mapping[str, Any]], prefixes: Sequence[str]) -> dict[str, dict[int, Mapping[str, Any]]]:
    out: dict[str, dict[int, Mapping[str, Any]]] = defaultdict(dict)
    for r in rows:
        if any(str(r["cell"]).startswith(p) for p in prefixes):
            out[r["cell"]][int(r["seed"])] = r
    return out


def select_cell(cal_rows: Sequence[Mapping[str, Any]], prefixes: Sequence[str]) -> str | None:
    best, best_s = None, -np.inf
    for cell, seeds in _by_cell(cal_rows, prefixes).items():
        vals = [(_num(r.get("sc_within_drug")), _num(r.get("hits_at_10"))) for r in seeds.values()]
        vals = [(a, b) for a, b in vals if a is not None and b is not None]
        if not vals:
            continue
        s = float(np.mean([a + b for a, b in vals]))
        if s > best_s:
            best, best_s = cell, s
    return best


def decide(test_rows, cal_rows, *, margin: float = 0.01, hits_tol: float = 0.02, min_seeds: int = 3,
           baseline_prefixes=BASELINE_PREFIXES, candidate_prefixes=CANDIDATE_PREFIXES) -> dict[str, Any]:
    base, cand = select_cell(cal_rows, baseline_prefixes), select_cell(cal_rows, candidate_prefixes)
    out: dict[str, Any] = {"baseline_cell": base, "candidate_cell": cand,
                           "rule": {"margin": margin, "hits_tol": hits_tol, "min_seeds": min_seeds}}
    if base is None or cand is None:
        return {**out, "verdict": "inconclusive", "reason": "missing baseline or candidate cell in cal rows"}
    b = _by_cell(test_rows, baseline_prefixes).get(base, {})
    c = _by_cell(test_rows, candidate_prefixes).get(cand, {})
    seeds = sorted(set(b) & set(c))
    out["seeds"] = seeds
    diffs: dict[str, list[float]] = {}
    for m in METRICS:
        d = [(_num(c[s].get(m)), _num(b[s].get(m))) for s in seeds]
        diffs[m] = [x - y for x, y in d if x is not None and y is not None]
    out["mean_paired_diff"] = {m: (float(np.mean(v)) if v else None) for m, v in diffs.items()}
    out["n_seeds_with_metric"] = {m: len(v) for m, v in diffs.items()}
    if len(seeds) < min_seeds:
        return {**out, "verdict": "inconclusive", "reason": f"{len(seeds)} paired seeds < {min_seeds}"}
    wd, md, hh, hits = diffs["sc_within_drug"], diffs["sc_matched_degree"], diffs["harm_at_10"], diffs["hits_at_10"]
    pol_gain = bool(wd) and np.mean(wd) >= margin and (not md or np.mean(md) >= 0)
    harm_gain = bool(hh) and -np.mean(hh) >= margin
    primary = wd if pol_gain else [-x for x in hh]
    consistent = bool(primary) and np.mean(np.array(primary) > 0) >= 2 / 3
    hits_ok = (not hits) or np.mean(hits) >= -hits_tol
    out["checks"] = {"polarity_gain": bool(pol_gain), "harm_gain": bool(harm_gain), "seed_consistent": bool(consistent), "hits_preserved": bool(hits_ok)}
    win = (pol_gain or harm_gain) and consistent and hits_ok
    out["verdict"] = "keep_proposed_as_primary" if win else "report_as_negative_or_partial"
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", nargs="+", required=True, help="grid_results.csv files (test partition)")
    ap.add_argument("--cal", nargs="+", required=True, help="grid_results_cal.csv files")
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "decision_gate.json")
    ap.add_argument("--bench", type=Path, default=paths.release_dir(), help="release the grid runs were computed on")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    provenance.stamp(a.out.parent, a.bench, command="polarity.eval.decision_gate")
    res = decide(load_rows(a.test), load_rows(a.cal))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
