"""Prospective test on Open Targets drug-warning snapshots (CPU): priors and the tabular models.

    python -m polarity.data.sources ot --ot-old 25.03 --ot-new 26.06
    python -m polarity.experiments.prospective_cpu --bench data/releases/pilot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from polarity.core import paths, provenance
import polars as pl

from polarity.experiments import prospective


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--old", type=Path, default=paths.external_dir() / "ot" / "warn_25.03.parquet")
    ap.add_argument("--new", type=Path, default=paths.external_dir() / "ot" / "warn_26.06.parquet")
    ap.add_argument("--split", default="warm")
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "prospective_cpu")
    a = ap.parse_args(argv)
    provenance.stamp(a.out, a.bench, command="polarity.experiments.prospective_cpu", split=a.split, old=a.old.name,
                     new=a.new.name)
    res = prospective.run_cpu(a.bench, pl.read_parquet(a.old), pl.read_parquet(a.new), split=a.split)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "results"}, indent=1))
    for name, m in res["results"].items():
        ci = (m.get("cluster_bootstrap") or {}).get("ci95")
        print(f"{name:20s}", {k: (None if m.get(k) is None else round(m[k], 3)) for k in ("harm_auroc", "harm_auroc_matched", "paired_acc", "future_percentile")}, "CI", None if ci is None else [round(x, 3) for x in ci])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
