"""Label-quality audit: what can be checked about the harm labels without a human reviewer (DEC-016, DEC-036).

The matching rule is fixed in ``docs/label_validity.md`` before any run; its hash is written into the output.

0. **Provenance first.** Agreement with a reference is only evidence if the reference is independent of the labels. Every
   OptimusKG ``CONTRAINDICATION`` edge is sourced from DrugCentral, so agreement with DrugCentral measures _identifier-mapping
   consistency_, not correctness; the audit therefore reports provenance counts and marks DrugCentral agreement
   ``independent: false``. The independent check is the drug-level flags vs Open Targets warnings (``flag_agreement``).
1. **Agreement with DrugCentral.** For benchmark labels from OptimusKG, how often does DrugCentral carry the same (drug,
   disease) relation, conditioned on the drug having any row of that type. Wilson 95% intervals. A corroboration rate, not
   precision: a pair absent from the reference is not necessarily wrong.
2. **SIDEKICK check (D6).** Both directions, strict and lenient disease matching, three coverage levels, and the pairs where
   SIDEKICK says harmful and OptimusKG says the drug treats the disease (``sidekick_check``). Two extraction pipelines over the
   same FDA label text: corroboration, not a second opinion, and every rate is a lower bound.
Nothing here changes a label. The labels remain database assertions, not clinically validated.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import polars as pl

from polarity.core import config, paths, provenance

from polarity.core.taxonomy import has_indication_contraindication_conflict, parse_properties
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


RULE_DOC = config.ROOT / "docs" / "label_validity.md"
NEW_GROUPS = ("contraindicated_in_optimuskg", "conflict_strict", "contraindicated_lenient_only", "conflict_lenient_only", "new")


def rule_sha256(path: Path = RULE_DOC) -> str:
    """Hash of the written matching rule (line endings normalised, so Windows and Linux checkouts agree)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "rate": (k / n) if n else None, "ci95": wilson(k, n)}


def disease_neighbours(edges: pl.DataFrame) -> dict[str, set[str]]:
    """One step in the disease hierarchy, parent or child (``PARENT`` edges between diseases)."""
    nb: dict[str, set[str]] = defaultdict(set)
    for a, b in edges.filter((pl.col("label") == "DIS-DIS") & (pl.col("relation") == "PARENT")).select("from", "to").iter_rows():
        nb[a].add(b)
        nb[b].add(a)
    return nb


def _by_drug(edges: pl.DataFrame, relation: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for d, x in edges.filter((pl.col("label") == "DRG-DIS") & (pl.col("relation") == relation)).select("from", "to").iter_rows():
        out[d].add(x)
    return out


def sidekick_check(labels: pl.DataFrame, nodes: pl.DataFrame, edges: pl.DataFrame, sidekick_raw: pl.DataFrame) -> tuple[dict[str, Any], pl.DataFrame]:
    """The D6 check as written in ``docs/label_validity.md``; returns ``(numbers, strict conflicts)``."""
    mapped, link = map_external_labels(sidekick_raw, nodes, source="SIDEKICK", tier="contraindication_rel")
    pairs = set(mapped.select("drug_id", "disease_id").iter_rows())
    sk_by_drug: dict[str, set[str]] = defaultdict(set)
    for d, x in pairs:
        sk_by_drug[d].add(x)
    sk_diseases = {x for _, x in pairs}
    nb = disease_neighbours(edges)

    def near(x: str) -> set[str]:
        return {x} | nb.get(x, set())

    # direction 1: our contraindication_abs pairs in SIDEKICK
    abs_rows = labels.filter(pl.col("tier") == "contraindication_abs")
    abs_pairs = list(abs_rows.select("drug_id", "disease_id").iter_rows())
    levels = {"all": abs_pairs,
              "drug_covered": [p for p in abs_pairs if p[0] in sk_by_drug],
              "drug_and_disease_covered": [p for p in abs_pairs if p[0] in sk_by_drug and p[1] in sk_diseases]}
    d1 = {name: {"strict": _rate(sum(p in pairs for p in ps), len(ps)),
                 "lenient": _rate(sum(bool(sk_by_drug.get(d, set()) & near(x)) for d, x in ps), len(ps))}
          for name, ps in levels.items()}
    in_source = abs_rows.filter(pl.col("source").str.contains("SIDEKICK")).height
    strict_all = d1["all"]["strict"]["k"]
    consistency: dict[str, Any] = {"checked": in_source > 0}
    if in_source:
        consistency |= {"abs_pairs_whose_source_lists_sidekick": in_source, "strict_matches": strict_all, "equal": in_source == strict_all}
        if in_source != strict_all:
            raise AssertionError(f"the release lists SIDEKICK as source of {in_source} contraindication_abs pairs but the check finds {strict_all}")
    else:
        consistency["reason"] = "no contraindication_abs pair lists SIDEKICK as a source (this release was built without it)"

    # direction 2: SIDEKICK's pairs in OptimusKG's own edges
    contra, ind = _by_drug(edges, "CONTRAINDICATION"), _by_drug(edges, "INDICATION")

    def group(d: str, x: str) -> str:
        c, i = contra.get(d, set()), ind.get(d, set())
        if x in c:
            return NEW_GROUPS[0]
        if x in i:
            return NEW_GROUPS[1]
        if c & near(x):
            return NEW_GROUPS[2]
        return NEW_GROUPS[3] if i & near(x) else NEW_GROUPS[4]

    grouped = {p: group(*p) for p in sorted(pairs)}
    counts = {g: sum(v == g for v in grouped.values()) for g in NEW_GROUPS}
    covered = [p for p in grouped if p[0] in contra]
    cov_counts = {g: sum(grouped[p] == g for p in covered) for g in NEW_GROUPS}
    d2 = {"pairs": len(pairs), "groups": counts,
          "drug_has_optimuskg_contraindications": {"pairs": len(covered), "groups": cov_counts,
              "found_strict": _rate(cov_counts[NEW_GROUPS[0]], len(covered)),
              "found_lenient": _rate(cov_counts[NEW_GROUPS[0]] + cov_counts[NEW_GROUPS[2]], len(covered))}}
    tier_of = {(d, x): t for d, x, t in labels.select("drug_id", "disease_id", "tier").iter_rows()}
    name = {str(i): (parse_properties(pr).get("name") or str(i)) for i, pr in nodes.select("id", "properties").iter_rows()}
    # OptimusKG marks some indication edges as also asserting a contraindication (relation_conflict); the build drops those pairs
    own_conflict = {(d, x) for d, x, pr in edges.filter((pl.col("label") == "DRG-DIS") & (pl.col("relation") == "INDICATION"))
                    .select("from", "to", "properties").iter_rows() if has_indication_contraindication_conflict(parse_properties(pr))}
    rows = [{"drug_id": d, "drug_name": name.get(d), "disease_id": x, "disease_name": name.get(x), "release_tier": tier_of.get((d, x), ""),
             "optimuskg_marks_both": str((d, x) in own_conflict).lower()}
            for (d, x), g in grouped.items() if g == NEW_GROUPS[1]]
    conflicts = pl.DataFrame(rows, schema={c: pl.Utf8 for c in ("drug_id", "drug_name", "disease_id", "disease_name", "release_tier", "optimuskg_marks_both")}, orient="row")
    d2["strict_conflicts"] = {"pairs": conflicts.height,
                              "optimuskg_itself_marks_both": int((conflicts["optimuskg_marks_both"] == "true").sum()),
                              "by_release_tier": {r["release_tier"] or "(not in release)": r["len"] for r in conflicts.group_by("release_tier").len().iter_rows(named=True)},
                              "by_release_tier_when_optimuskg_marks_both": {r["release_tier"] or "(not in release)": r["len"] for r in
                                  conflicts.filter(pl.col("optimuskg_marks_both") == "true").group_by("release_tier").len().iter_rows(named=True)}}
    out = {"rule_doc": str(RULE_DOC.relative_to(config.ROOT).as_posix()), "linking": link,
           "sidekick_pairs": len(pairs), "sidekick_drugs": len(sk_by_drug), "sidekick_diseases": len(sk_diseases),
           "labels_in_sidekick": d1, "consistency_with_release_sources": consistency, "sidekick_pairs_in_optimuskg": d2,
           "reading": "every rate is a lower bound: a pair missing from SIDEKICK is not shown to be wrong"}
    return out, conflicts


def run(bench: Path, subgraph_dir: Path, ext_dir: Path, out_dir: Path) -> dict[str, Any]:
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
    sk = ext_dir / "sidekick.csv"
    if sk.exists():
        res["sidekick"], conflicts = sidekick_check(labels, nodes, edges, pl.read_csv(sk))
        conflicts.write_csv(out_dir / "sidekick_conflicts.csv")
    else:
        res["sidekick"] = {"status": "missing sidekick.csv"}
    res["matching_rule_sha256"] = rule_sha256()
    res["clinically_validated"] = False
    res["labels_are"] = "database assertions; no person has reviewed them (DEC-036)"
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
