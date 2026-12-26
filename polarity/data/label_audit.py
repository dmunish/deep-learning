"""Label-quality audit: cross-source agreement and an expert-review sample (answers DEC-016 as far as code can).

0. **Provenance first.** Agreement with a reference is only evidence if the reference is independent of the labels. Every
   OptimusKG ``CONTRAINDICATION`` edge is sourced from DrugCentral, so agreement with DrugCentral measures _identifier-mapping
   consistency_, not correctness; the audit therefore reports provenance counts and marks DrugCentral agreement
   ``independent: false``. The independent check is the drug-level flags vs Open Targets warnings (``flag_agreement``).
1. **Agreement with DrugCentral.** For benchmark labels from OptimusKG, how often does an independent curated
   resource (DrugCentral ``omop_relationship``) carry the same (drug, disease) relation? Agreement is conditioned on
   *coverage*: only pairs whose drug has at least one DrugCentral row of that relation type count, otherwise absence
   from DrugCentral says nothing. Reported with Wilson 95% intervals. This is a corroboration rate, not precision:
   a pair absent from DrugCentral is not necessarily wrong.
2. **Expert-review sample.** A stratified, seeded sample per tier with blank ``verdict`` columns for a clinician.
   Until it is filled the labels are *not* clinically validated, and the paper must say so.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from polarity.core import paths, provenance
import polars as pl

from polarity.core.taxonomy import parse_properties
from polarity.data.inputs import map_external_labels


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def agreement(labels: pl.DataFrame, reference: pl.DataFrame, tier_filter: list[str]) -> dict[str, Any]:
    """``reference``: mapped rows (drug_id, disease_id). Coverage = drug has any reference row."""
    ref_pairs = set(reference.select("drug_id", "disease_id").iter_rows())
    ref_drugs = {d for d, _ in ref_pairs}
    sub = labels.filter(pl.col("tier").is_in(tier_filter))
    pairs = list(sub.select("drug_id", "disease_id").iter_rows())
    covered = [p for p in pairs if p[0] in ref_drugs]
    agree = sum(p in ref_pairs for p in covered)
    ci = wilson(agree, len(covered))
    return {"n_pairs": len(pairs), "n_drug_covered": len(covered), "n_agree": agree,
            "agreement": (agree / len(covered)) if covered else None, "ci95": ci}


def edge_sources(edges: pl.DataFrame) -> dict[str, dict[str, int]]:
    """Source counts of OptimusKG INDICATION / CONTRAINDICATION edges (``properties.sources.direct``)."""
    out: dict[str, dict[str, int]] = {}
    for rel in ("INDICATION", "CONTRAINDICATION"):
        counts: dict[str, int] = {}
        for p in edges.filter(pl.col("relation") == rel)["properties"].to_list():
            for src in ((parse_properties(p).get("sources") or {}).get("direct") or ["UNKNOWN"]):
                counts[str(src)] = counts.get(str(src), 0) + 1
        out[rel] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
    return out


def flag_agreement(nodes: pl.DataFrame, ot_warnings: pl.DataFrame) -> dict[str, Any]:
    """OptimusKG drug-level flags vs Open Targets ``drug_warning`` (both ChEMBL-keyed; an independent-ish check)."""
    from polarity.data.sources import ot_flagged

    ot = ot_flagged(ot_warnings)
    flags: dict[str, set[str]] = {"withdrawn": set(), "warning_boxed": set()}
    drugs = set()
    for nid, props in nodes.filter(pl.col("label") == "DRG").select("id", "properties").iter_rows():
        drugs.add(str(nid))
        p = parse_properties(props)
        if p.get("has_been_withdrawn") is True:
            flags["withdrawn"].add(str(nid))
        if p.get("black_box_warning") is True:
            flags["warning_boxed"].add(str(nid))
    out = {}
    for tier in flags:
        a, b = flags[tier], ot[tier] & drugs  # restrict OT to drugs present in OptimusKG
        both = a & b
        out[tier] = {"optimuskg": len(a), "open_targets_in_optimuskg": len(b), "both": len(both),
                     "precision_vs_ot": (len(both) / len(a)) if a else None, "recall_vs_ot": (len(both) / len(b)) if b else None}
    return out


def review_sample(labels: pl.DataFrame, nodes: pl.DataFrame, per_tier: int = 40, seed: int = 42) -> pl.DataFrame:
    names = {str(i): (parse_properties(p).get("name") or str(i)) for i, p in nodes.select("id", "properties").iter_rows()}
    rng = np.random.default_rng(seed)
    out = []
    for tier in ("indication", "contraindication_abs", "contraindication_rel", "warning_boxed", "withdrawn", "dual_polarity_overlap"):
        sub = labels.filter(pl.col("tier") == tier)
        if sub.height == 0:
            continue
        idx = rng.choice(sub.height, size=min(per_tier, sub.height), replace=False)
        for r in sub[idx.tolist()].iter_rows(named=True):
            out.append({"tier": tier, "drug_id": r["drug_id"], "drug_name": names.get(r["drug_id"]),
                        "disease_id": r["disease_id"], "disease_name": names.get(r["disease_id"]),
                        "source": r.get("source", ""), "verdict": "", "rationale": ""})
    return pl.DataFrame(out)


def run(bench: Path, subgraph_dir: Path, ext_dir: Path, out_dir: Path, per_tier: int = 40) -> dict[str, Any]:
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    nodes = pl.read_parquet(subgraph_dir / "nodes.parquet")
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {}
    edges = pl.read_parquet(subgraph_dir / "edges.parquet")
    res["provenance"] = edge_sources(edges)
    ot = ext_dir / "ot" / "warn_26.06.parquet"
    if ot.exists():
        res["drug_flags_vs_open_targets_26.06"] = flag_agreement(nodes, pl.read_parquet(ot))
    for name, fname, tiers in (("contraindication_vs_drugcentral", "drugcentral_contraindications.csv", ["contraindication_abs"]),
                               ("indication_vs_drugcentral", "drugcentral_indications.csv", ["indication"])):
        f = ext_dir / fname
        if not f.exists():
            res[name] = {"status": f"missing {fname}"}
            continue
        mapped, stats = map_external_labels(pl.read_csv(f), nodes, source="DC", tier="contraindication_rel")
        only_dc = res["provenance"]["CONTRAINDICATION" if "contra" in name else "INDICATION"].keys() == {"DRUG_CENTRAL"}
        res[name] = {**agreement(labels, mapped, tiers), "mapping": stats, "independent": not only_dc,
                     "note": "same upstream source as the labels: this is mapping consistency, not validation" if only_dc else ""}
    sample = review_sample(labels, nodes, per_tier)
    sample.write_csv(out_dir / "expert_review_sample.csv")
    res["expert_review_sample_rows"] = sample.height
    res["clinically_validated"] = False
    (out_dir / "label_audit.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--subgraph-dir", type=Path, default=paths.subgraph_dir())
    ap.add_argument("--ext-dir", type=Path, default=paths.external_dir())
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "label_audit")
    a = ap.parse_args(argv)
    provenance.stamp(a.out, a.bench, command="polarity.data.label_audit")
    print(json.dumps(run(a.bench, a.subgraph_dir, a.ext_dir, a.out), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
