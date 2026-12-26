"""D3: for each external source, how much of it links to the graph and what it would add to a release.

Inputs are the subgraph, the pilot release's labels (the OptimusKG-only baseline) and the files in ``data/external``.
Nothing is built or changed; the output is a report that Q2 (which sources enter release 1.0) is decided from.

For each source it reports
  * **linking**: rows read, rows that map to a drug and a disease in the graph, and why the rest do not;
  * **overlap with the baseline**: pairs the release already has (same tier or another tier), pairs that are new, and pairs
    that contradict the baseline (a harm pair that the baseline has as an indication);
  * **independence**: whether OptimusKG itself cites the same upstream source (then agreement is not evidence);
  * **agreement preview** (D6): for harm sources, how often OptimusKG's own contraindications appear in the source, among
    drugs the source covers at all.
Drug-level sources (withdrawn flags) and ATC classes get the matching drug-level numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from polarity.core import paths, provenance
from polarity.core.schemas import HARM_TIERS
from polarity.core.taxonomy import parse_properties
from polarity.data import label_audit
from polarity.data.inputs import EXTERNAL_SOURCES, _read_table, load_external_drug_flags, map_external_labels

LINK_THRESHOLD = 0.5  # Q2 rule: "most of the source's rows link" means at least this share
SAME_UPSTREAM_OVERLAP = 0.9  # a drug-level list that contains this share of OptimusKG's own flags is treated as the same upstream
MIN_ATC_DRUGS = 1000  # a drug-class list is worth enabling if it gives real classes to at least this many benchmark drugs
# Which upstream name OptimusKG cites for the same data (see label_audit.edge_sources): agreement with it is not independent.
SHARES_UPSTREAM = {"drugcentral_contraindications.csv": "DRUG_CENTRAL"}


def _pair_overlap(mapped: pl.DataFrame, labels: pl.DataFrame) -> dict[str, Any]:
    """Compare mapped (drug, disease) pairs with the baseline labels."""
    pairs = mapped.select("drug_id", "disease_id").unique()
    base = labels.select("drug_id", "disease_id", "tier").unique()
    joined = pairs.join(base, on=["drug_id", "disease_id"], how="left")
    present = joined.filter(pl.col("tier").is_not_null())
    in_baseline = present.select("drug_id", "disease_id").unique().height
    by_tier = {r["tier"]: r["len"] for r in present.group_by("tier").len().iter_rows(named=True)}
    base_drugs = set(labels["drug_id"].unique().to_list())
    base_dis = set(labels["disease_id"].unique().to_list())
    new = pairs.height - in_baseline
    new_pairs = pairs.join(present.select("drug_id", "disease_id").unique(), on=["drug_id", "disease_id"], how="anti")
    return {
        "unique_pairs": pairs.height,
        "drugs": pairs["drug_id"].n_unique(),
        "diseases": pairs["disease_id"].n_unique(),
        "pairs_already_in_baseline": in_baseline,
        "baseline_tier_of_those_pairs": dict(sorted(by_tier.items(), key=lambda kv: -kv[1])),
        "new_pairs": new,
        "new_pairs_on_baseline_drugs": new_pairs.filter(pl.col("drug_id").is_in(base_drugs)).height,
        "new_pairs_on_baseline_drugs_and_diseases": new_pairs.filter(
            pl.col("drug_id").is_in(base_drugs) & pl.col("disease_id").is_in(base_dis)).height,
    }


def pair_source(fname: str, tier: str, ext_dir: Path, nodes: pl.DataFrame, labels: pl.DataFrame,
                optimuskg_sources: dict[str, dict[str, int]]) -> dict[str, Any]:
    raw = _read_table(ext_dir / fname)
    mapped, stats = map_external_labels(raw, nodes, source=Path(fname).stem.upper(), tier=tier)
    out: dict[str, Any] = {"file": fname, "kind": "drug-disease pairs", "tier_it_would_add": tier, **stats,
                           "share_of_rows_that_link": (stats["mapped"] / stats["input_rows"]) if stats["input_rows"] else 0.0}
    out.update(_pair_overlap(mapped, labels))
    upstream = SHARES_UPSTREAM.get(fname)
    cited = sorted({s for per_rel in optimuskg_sources.values() for s in per_rel})
    out["shares_upstream_with_optimuskg"] = bool(upstream and upstream in cited)
    if tier in HARM_TIERS:  # a harm pair the baseline lists as an indication contradicts it (or is a dual-polarity pair)
        ind = labels.filter(pl.col("tier") == "indication").select("drug_id", "disease_id").unique()
        out["pairs_baseline_lists_as_indication"] = mapped.select("drug_id", "disease_id").unique().join(
            ind, on=["drug_id", "disease_id"], how="inner").height
        out["agreement_preview_for_D6"] = label_audit.agreement(labels, mapped, ["contraindication_abs"])
    return out


def drug_source(fname: str, ext_dir: Path, nodes: pl.DataFrame, labels: pl.DataFrame) -> dict[str, Any]:
    """Drug-level withdrawn list: ids in the graph, and how many the baseline does not already flag."""
    flags, rep = load_external_drug_flags(ext_dir, nodes)
    ids = flags.get("withdrawn", set())
    mine = set()
    for nid, props in nodes.filter(pl.col("label") == "DRG").select("id", "properties").iter_rows():
        if parse_properties(props).get("has_been_withdrawn") is True:
            mine.add(str(nid))
    base_drugs = set(labels["drug_id"].unique().to_list())
    return {"file": fname, "kind": "drug-level flag", **rep,
            "share_of_ids_in_graph": (rep["in_graph"] / rep["input_ids"]) if rep.get("input_ids") else 0.0,
            "optimuskg_withdrawn_drugs": len(mine), "in_graph_and_already_flagged_by_optimuskg": len(ids & mine),
            "new_withdrawn_drugs": len(ids - mine), "new_withdrawn_drugs_with_baseline_labels": len((ids - mine) & base_drugs),
            "share_of_optimuskg_flags_found_in_source": (len(ids & mine) / len(mine)) if mine else 0.0,
            "shares_upstream_with_optimuskg": bool(mine) and len(ids & mine) / len(mine) >= SAME_UPSTREAM_OVERLAP}


def atc_source(fname: str, ext_dir: Path, nodes: pl.DataFrame, labels: pl.DataFrame) -> dict[str, Any]:
    t = _read_table(ext_dir / fname)
    col = "drug_id" if "drug_id" in t.columns else "drug_chembl"
    graph_drugs = set(nodes.filter(pl.col("label") == "DRG")["id"].to_list())
    base_drugs = set(labels["drug_id"].unique().to_list())
    rows = [(str(a), str(b)) for a, b in t.select(col, "atc_code").iter_rows() if a and b]
    covered = {d for d, _ in rows} & graph_drugs
    classes = {c[:4] for d, c in rows if d in graph_drugs}  # ATC level 3, e.g. N05A
    return {"file": fname, "kind": "drug classes", "input_rows": t.height, "drugs_in_graph_with_a_code": len(covered),
            "baseline_drugs": len(base_drugs), "baseline_drugs_with_a_code": len(covered & base_drugs),
            "share_of_baseline_drugs_with_a_code": len(covered & base_drugs) / len(base_drugs) if base_drugs else 0.0,
            "level3_classes": len(classes), "shares_upstream_with_optimuskg": False,
            "note": "drugs without a code are grouped by their main target (splits.target_atc_groups), so a partial list is usable"}


def suggest(name: str, r: dict[str, Any]) -> str:
    """Plain-language suggestion from the Q2 rule: most rows link, and it brings something the baseline lacks."""
    if r["kind"] == "drug classes":
        n = r["baseline_drugs_with_a_code"]
        return (f"include: gives real ATC classes to {n} benchmark drugs; the rest are grouped by main target"
                if n >= MIN_ATC_DRUGS else f"leave out: only {n} benchmark drugs would get a class")
    if r["kind"] == "drug-level flag":
        if r["share_of_ids_in_graph"] < LINK_THRESHOLD or r["new_withdrawn_drugs_with_baseline_labels"] == 0:
            return "leave out: it links poorly or adds no benchmark drug"
        return (f"include as an evaluation-only enrichment: {r['new_withdrawn_drugs_with_baseline_labels']} more benchmark drugs "
                "flagged withdrawn; not independent confirmation, because it contains almost all of OptimusKG's own flags"
                if r["shares_upstream_with_optimuskg"] else "include as a drug flag (independent of OptimusKG)")
    if r["shares_upstream_with_optimuskg"]:
        return "audit only: same upstream source as OptimusKG, so it cannot check or add independent labels"
    if r["share_of_rows_that_link"] < LINK_THRESHOLD:
        return "leave out: fewer than half of its rows link to the graph"
    if r["new_pairs_on_baseline_drugs_and_diseases"] == 0:
        return "leave out: adds no pair on drugs and diseases the benchmark already has"
    return "include as an evaluation tier (independent of OptimusKG)"


def run(bench: Path, subgraph_dir: Path, ext_dir: Path, out_dir: Path) -> dict[str, Any]:
    labels = pl.read_parquet(bench / "labels_safety.parquet")
    nodes = pl.read_parquet(subgraph_dir / "nodes.parquet")
    edges = pl.read_parquet(subgraph_dir / "edges.parquet")
    sources = label_audit.edge_sources(edges)
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"baseline": {"release": bench.name, "pairs": labels.select("drug_id", "disease_id").unique().height,
                                        "tiers": {r["tier"]: r["len"] for r in labels.group_by("tier").len().iter_rows(named=True)}},
                           "optimuskg_cites": sources, "sources": {}}
    for fname, tier in EXTERNAL_SOURCES.items():
        if (ext_dir / fname).exists():
            res["sources"][Path(fname).stem] = pair_source(fname, tier, ext_dir, nodes, labels, sources)
    if (ext_dir / "withdrawn.csv").exists():
        res["sources"]["withdrawn"] = drug_source("withdrawn.csv", ext_dir, nodes, labels)
    if (ext_dir / "atc.csv").exists():
        res["sources"]["atc"] = atc_source("atc.csv", ext_dir, nodes, labels)
    for name, r in res["sources"].items():
        r["suggestion"] = suggest(name, r)
    (out_dir / "source_coverage.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=paths.release_dir())
    ap.add_argument("--subgraph-dir", type=Path, default=paths.subgraph_dir())
    ap.add_argument("--ext-dir", type=Path, default=paths.external_dir())
    ap.add_argument("--out", type=Path, default=paths.results_dir() / "source_coverage")
    a = ap.parse_args(argv)
    provenance.stamp(a.out, a.bench, command="polarity.data.source_coverage")
    print(json.dumps(run(a.bench, a.subgraph_dir, a.ext_dir, a.out), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
