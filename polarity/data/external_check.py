"""External / temporal check (M1.6): two Open Targets snapshots, else a PharMeBINet transfer slice.

Decision rule from the plan: build the temporal check from **two quarterly Open Targets releases**
*only after verifying* that the newer release adds enough new safety labels between them
(``MIN_DELTA``); otherwise fall back to a PharMeBINet transfer slice immediately. Hetionet is avoided
(heavy overlap with PrimeKG / OptimusKG / LLM pretraining).

Inputs are *normalised label tables* ``(drug_id, disease_id, tier, source)`` already mapped to
OptimusKG ids by ``inputs.map_external_labels`` (so the same identifier policy applies). The helpers
here read Open Targets parquet/CSV columns tolerantly because release schemas drift; check the first
real file with ``describe_open_targets`` before trusting a conversion.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import polars as pl

from polarity.core.schemas import HARM_TIERS

MIN_DELTA = 200  # new (drug, disease) harm labels required for the temporal check to be informative
KEY = ["drug_id", "disease_id"]


def describe_open_targets(df: pl.DataFrame) -> dict[str, Any]:
    """Column report used on the first downloaded release to confirm the assumed field names."""
    cols = df.columns
    return {
        "columns": cols,
        "drug_column": next((c for c in ("drug_id", "drug_chembl", "chemblId", "chemblIds", "drugId") if c in cols), None),
        "disease_column": next((c for c in ("disease_id", "efoId", "diseaseId", "efo_id", "disease_xref") if c in cols), None),
        "n_rows": df.height,
    }


def normalise_open_targets(df: pl.DataFrame, *, tier: str, source: str) -> pl.DataFrame:
    """Open Targets warning/indication rows -> ``(drug_id, disease_id[xref], tier, source)``.

    ``chemblIds`` may be a list column (one warning, several drugs); it is exploded. The disease
    column is returned as ``disease_xref`` for ``map_external_labels``.
    """
    info = describe_open_targets(df)
    if info["drug_column"] is None or info["disease_column"] is None:
        raise ValueError(f"cannot find drug/disease columns in {info['columns']}")
    d, s = info["drug_column"], info["disease_column"]
    out = df.select(pl.col(d).alias("drug_chembl"), pl.col(s).alias("disease_xref"))
    if out.schema["drug_chembl"] == pl.List(pl.Utf8):
        out = out.explode("drug_chembl")
    return out.drop_nulls().unique().with_columns(pl.lit(tier).alias("tier"), pl.lit(source).alias("source"))


def snapshot_delta(old: pl.DataFrame, new: pl.DataFrame, *, harm_only: bool = True) -> pl.DataFrame:
    """Labels present in ``new`` but not in ``old`` for drugs/diseases already known in ``old``.

    Restricting to entities in ``old`` makes the delta a *label* change (new knowledge about known
    entities), not a vocabulary change, which is what a temporal generalisation test needs.
    """
    known_drugs, known_dis = set(old["drug_id"]), set(old["disease_id"])  # entities known in the old release
    if harm_only:
        old, new = old.filter(pl.col("tier").is_in(HARM_TIERS)), new.filter(pl.col("tier").is_in(HARM_TIERS))
    seen = set(old.select(KEY).iter_rows())
    rows = [r for r in new.iter_rows(named=True)
            if r["drug_id"] in known_drugs and r["disease_id"] in known_dis and (r["drug_id"], r["disease_id"]) not in seen]
    return pl.DataFrame(rows, schema=new.schema) if rows else new.clear()


def decide_check(delta: pl.DataFrame, *, min_delta: int = MIN_DELTA) -> dict[str, Any]:
    n = int(delta.select(KEY).unique().height)
    return {"delta_pairs": n, "min_delta": min_delta,
            "choice": "open_targets_temporal" if n >= min_delta else "pharmebinet_fallback",
            "reason": (f"{n} new harm pairs between snapshots (>= {min_delta})" if n >= min_delta
                       else f"only {n} new harm pairs between snapshots (< {min_delta}); falling back to PharMeBINet")}


def build_external_check(
    old: pl.DataFrame, new: pl.DataFrame, out_dir: Path | str, *, pharmebinet: pl.DataFrame | None = None,
    min_delta: int = MIN_DELTA,
) -> dict[str, Any]:
    """Write ``data/external_check/``: the chosen evaluation labels and ``decision.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    delta = snapshot_delta(old, new)
    decision = decide_check(delta, min_delta=min_delta)
    if decision["choice"] == "open_targets_temporal":
        chosen = delta
        decision["train_snapshot_pairs"] = int(old.height)
    elif pharmebinet is not None:
        known_drugs, known_dis = set(old["drug_id"]) | set(new["drug_id"]), set(old["disease_id"]) | set(new["disease_id"])
        chosen = pharmebinet.filter(pl.col("drug_id").is_in(known_drugs) & pl.col("disease_id").is_in(known_dis))
        decision["pharmebinet_pairs"] = int(chosen.height)
    else:
        raise ValueError("snapshot delta too small and no PharMeBINet slice supplied; provide pharmebinet=")
    chosen.write_parquet(out / "external_labels.parquet")
    decision["rows_written"] = int(chosen.height)
    (out / "decision.json").write_text(json.dumps(decision, indent=1), encoding="utf-8")
    return decision


def concat_labels(frames: Iterable[pl.DataFrame]) -> pl.DataFrame:
    return pl.concat([f.select("drug_id", "disease_id", "tier", "source") for f in frames]).unique()
