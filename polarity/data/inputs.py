"""Raw inputs for the benchmark and the safety-label join (M1.1).

Labels come from three kinds of source:

* **OptimusKG v3.2 itself** (always available): ``DRG-DIS:INDICATION`` -> ``indication``,
  ``DRG-DIS:CONTRAINDICATION`` -> ``contraindication_abs`` (configurable), plus the two drug-level
  flags ``black_box_warning`` -> ``warning_boxed`` and ``has_been_withdrawn`` -> ``withdrawn``.
  Drug-level flags become (drug, disease) pairs only for diseases whose benefit drugs share a
  pharmacological target with the flagged drug (``flag_propagation="target_overlap"``, DEC-017);
  where the pair is also an indication the precedence rule marks it ``dual_polarity_overlap`` and
  it leaves every denominator.
* **External tables** (SIDEKICK, DrugCentral, WITHDRAWN, SIDER 4) supplied as CSV/TSV files under
  ``data/external/``; ``map_external_labels`` maps their identifiers to OptimusKG IDs.
* Nothing else. Unlabelled pairs are ``unknown`` and never treated as negatives.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import polars as pl

from polarity.data.graph import classify_drg_dis
from polarity.core.taxonomy import normalize_name, parse_properties
from polarity.core.schemas import HARM_TIERS, TIERS, resolve_tier

LABEL_ROW_COLUMNS = ("drug_id", "disease_id", "tier", "source")

# Expected (drug, disease) file names under ``data/external/`` and the normalized tier each one contributes.
# ``withdrawn.csv`` is a drug-level list (no disease column) and is loaded by ``load_external_drug_flags``.
EXTERNAL_SOURCES: Mapping[str, str] = {
    "sidekick.csv": "contraindication_rel",
    "drugcentral_contraindications.csv": "contraindication_rel",
    "sider_adr.csv": "adr_signal",
}


@dataclass
class RawInputs:
    """Everything the builder needs, independent of where it came from (real data or mock)."""

    nodes: pl.DataFrame  # id, label, properties (OptimusKG layout)
    edges: pl.DataFrame  # from, to, label, relation, properties
    external_labels: pl.DataFrame | None = None  # LABEL_ROW_COLUMNS
    drug_flags: dict[str, set[str]] = field(default_factory=dict)  # tier -> external drug ids (withdrawn.csv)
    atc: dict[str, str] = field(default_factory=dict)  # drug_id -> ATC code
    fingerprints: dict[str, "object"] | None = None  # drug_id -> uint8[1024] (mock/tests only)
    notes: dict[str, object] = field(default_factory=dict)


def _read_table(path: Path) -> pl.DataFrame:
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    return pl.read_csv(path, separator=sep, infer_schema_length=2000, null_values=["", "NA", "NaN"])


# --------------------------------------------------------------------------- id mapping


def _name_index(nodes: pl.DataFrame, label: str) -> dict[str, str]:
    """``normalized name/synonym -> node id`` (first writer wins, ambiguous names dropped)."""
    index: dict[str, str] = {}
    ambiguous: set[str] = set()
    for nid, props in nodes.filter(pl.col("label") == label).select("id", "properties").iter_rows():
        p = parse_properties(props)
        names = [p.get("name")]
        for key in ("synonyms", "trade_names", "exact_synonyms"):
            v = p.get(key)
            if isinstance(v, list):
                names.extend(v)
        for nm in names:
            if not isinstance(nm, str):
                continue
            k = normalize_name(nm)
            if not k:
                continue
            if k in index and index[k] != str(nid):
                ambiguous.add(k)
            index.setdefault(k, str(nid))
    for k in ambiguous:
        index.pop(k, None)
    return index


def _xref_index(nodes: pl.DataFrame) -> dict[str, str]:
    """``xref/CUI/code -> disease id`` from OptimusKG disease ``xrefs`` and ``umls_cui``."""
    index: dict[str, str] = {}
    for nid, props in nodes.filter(pl.col("label") == "DIS").select("id", "properties").iter_rows():
        p = parse_properties(props)
        keys: list[str] = [str(nid)]
        for key in ("xrefs", "umls_cui", "concept_ids", "snomed_concept_ids"):
            v = p.get(key)
            if isinstance(v, list):
                keys.extend(str(x) for x in v)
            elif isinstance(v, str):
                keys.append(v)
        for k in keys:
            k = k.strip().upper()
            index.setdefault(k.replace(":", "_"), str(nid))
            if ":" in k:  # also index the bare accession (e.g. a UMLS CUI without its prefix)
                index.setdefault(k.split(":", 1)[1], str(nid))
    return index


def _inchikey_index(nodes: pl.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    for nid, props in nodes.filter(pl.col("label") == "DRG").select("id", "properties").iter_rows():
        ik = parse_properties(props).get("inchi_key")
        if isinstance(ik, str) and ik:
            out.setdefault(ik.upper(), str(nid))
    return out


def map_external_labels(
    raw: pl.DataFrame,
    nodes: pl.DataFrame,
    *,
    source: str,
    tier: str,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Map one external table onto OptimusKG IDs.

    Accepted columns (any subset): drug -> ``drug_id`` | ``drug_chembl`` | ``drug_inchikey`` |
    ``drug_name``; disease -> ``disease_id`` | ``disease_xref`` | ``disease_cui`` | ``disease_name``;
    optional ``tier`` column overrides ``tier``. Returns ``(rows, stats)``; unmapped rows are
    counted, never guessed.
    """
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}")
    drug_ids = set(nodes.filter(pl.col("label") == "DRG")["id"].to_list())
    dis_ids = set(nodes.filter(pl.col("label") == "DIS")["id"].to_list())
    drug_names = _name_index(nodes, "DRG")
    dis_names = _name_index(nodes, "DIS")
    ik = _inchikey_index(nodes)
    xref = _xref_index(nodes)
    cols = set(raw.columns)

    rows: list[tuple[str, str, str, str]] = []
    stats = {"input_rows": raw.height, "mapped": 0, "unmapped_drug": 0, "unmapped_disease": 0}
    for rec in raw.iter_rows(named=True):
        drug = None
        if "drug_id" in cols and rec.get("drug_id") in drug_ids:
            drug = rec["drug_id"]
        if drug is None and "drug_chembl" in cols and rec.get("drug_chembl") in drug_ids:
            drug = rec["drug_chembl"]
        if drug is None and "drug_inchikey" in cols and rec.get("drug_inchikey"):
            drug = ik.get(str(rec["drug_inchikey"]).upper())
        if drug is None and "drug_name" in cols and rec.get("drug_name"):
            drug = drug_names.get(normalize_name(str(rec["drug_name"])))
        if drug is None:
            stats["unmapped_drug"] += 1
            continue

        dis = None
        if "disease_id" in cols and rec.get("disease_id") in dis_ids:
            dis = rec["disease_id"]
        for c in ("disease_xref", "disease_cui"):
            if dis is None and c in cols and rec.get(c):
                dis = xref.get(str(rec[c]).strip().upper().replace(":", "_"))
        if dis is None and "disease_name" in cols and rec.get("disease_name"):
            dis = dis_names.get(normalize_name(str(rec["disease_name"])))
        if dis is None:
            stats["unmapped_disease"] += 1
            continue

        t = rec.get("tier") if "tier" in cols and rec.get("tier") in TIERS else tier
        rows.append((str(drug), str(dis), str(t), source))
        stats["mapped"] += 1
    out = pl.DataFrame(rows, schema={c: pl.Utf8 for c in LABEL_ROW_COLUMNS}, orient="row")
    return out.unique(), stats


def load_external_labels(
    external_dir: Path | str, nodes: pl.DataFrame, enabled: Iterable[str] | None = None
) -> tuple[pl.DataFrame | None, dict[str, dict[str, int]]]:
    """Load the known external (drug, disease) tables present in ``external_dir`` (missing files are skipped).

    ``enabled`` is an allow-list of file names (``None`` = every known file, used by tests). The builder always
    passes the list derived from ``config/benchmark.yaml`` so that stray files cannot change a build."""
    external_dir = Path(external_dir)
    frames: list[pl.DataFrame] = []
    report: dict[str, dict[str, int]] = {}
    allowed = set(enabled) if enabled is not None else None
    for fname, tier in EXTERNAL_SOURCES.items():
        if allowed is not None and fname not in allowed:
            continue
        f = external_dir / fname
        if not f.exists():
            continue
        rows, stats = map_external_labels(_read_table(f), nodes, source=f.stem.upper(), tier=tier)
        frames.append(rows)
        report[fname] = stats
    return (pl.concat(frames) if frames else None), report


# --------------------------------------------------------------------------- label extraction


def kg_label_rows(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    *,
    contra_tier: str = "contraindication_abs",
    flag_propagation: str = "target_overlap",
    drug_targets: Mapping[str, Mapping[str, int]] | None = None,
    extra_drug_flags: Mapping[str, Sequence[str]] | None = None,
) -> pl.DataFrame:
    """Rows ``(drug_id, disease_id, tier, source)`` derived from OptimusKG itself.

    ``extra_drug_flags`` (``tier -> drug ids``, e.g. ChEMBL withdrawn) are treated exactly like the OptimusKG
    drug-level flags and propagated with the same ``flag_propagation`` rule, under their own source name.

    ``flag_propagation`` controls how the two *drug-level* flags (withdrawn, boxed warning) become
    (drug, disease) labels: ``none`` (never), ``target_overlap`` (default: only for diseases whose
    benefit drugs share a pharmacological target with the flagged drug, i.e. exactly the
    "graph-proximate but unsafe" candidates the benchmark audits) or ``all`` (every evaluation
    disease; huge and dominated by non-specific flags, kept only for ablations).
    """
    if contra_tier not in HARM_TIERS:
        raise ValueError(f"contra_tier must be a harm tier, got {contra_tier!r}")
    if flag_propagation not in {"none", "target_overlap", "all"}:
        raise ValueError(f"unknown flag_propagation {flag_propagation!r}")
    benefit, tier1, conflicts = classify_drg_dis(edges)
    rows: list[tuple[str, str, str, str]] = []
    for (disease, drug), _ in benefit.items():
        if (disease, drug) not in conflicts:
            rows.append((drug, disease, "indication", "OPTIMUSKG"))
    for (disease, drug), _ in tier1.items():
        if (disease, drug) not in conflicts:
            rows.append((drug, disease, contra_tier, "OPTIMUSKG"))

    if flag_propagation != "none":
        eval_diseases = sorted({d for (d, _drug) in benefit})
        flagged: list[tuple[str, str, str]] = []
        for nid, props in nodes.filter(pl.col("label") == "DRG").select("id", "properties").iter_rows():
            p = parse_properties(props)
            if p.get("has_been_withdrawn") is True:
                flagged.append((str(nid), "withdrawn", "OPTIMUSKG_DRUG_FLAG"))
            if p.get("black_box_warning") is True:
                flagged.append((str(nid), "warning_boxed", "OPTIMUSKG_DRUG_FLAG"))
        known = {(d, tr) for d, tr, _s in flagged}
        for tier, ids in (extra_drug_flags or {}).items():
            if tier not in HARM_TIERS:
                raise ValueError(f"extra_drug_flags tier {tier!r} is not a harm tier")
            flagged.extend((str(d), tier, "EXTERNAL_DRUG_FLAG") for d in sorted(set(ids)) if (str(d), tier) not in known)
        if flag_propagation == "all":
            for drug, tier, src in flagged:
                rows.extend((drug, disease, tier, src) for disease in eval_diseases)
        else:
            targets = drug_targets or {}
            by_gene: dict[str, set[str]] = {}
            for (disease, drug) in benefit:
                for g in targets.get(drug, ()):
                    by_gene.setdefault(g, set()).add(disease)
            for drug, tier, src in flagged:
                diseases: set[str] = set()
                for g in targets.get(drug, ()):
                    diseases |= by_gene.get(g, set())
                rows.extend((drug, disease, tier, src) for disease in sorted(diseases))
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in LABEL_ROW_COLUMNS}, orient="row")


def load_external_drug_flags(external_dir: Path | str, nodes: pl.DataFrame) -> tuple[dict[str, set[str]], dict[str, int]]:
    """Drug-level ``withdrawn.csv`` (column ``drug_chembl``) -> ``{"withdrawn": ids present in the graph}``."""
    f = Path(external_dir) / "withdrawn.csv"
    if not f.exists():
        return {}, {}
    ids = {str(x) for x in _read_table(f)["drug_chembl"].drop_nulls().to_list()}
    in_graph = ids & set(nodes.filter(pl.col("label") == "DRG")["id"].to_list())
    return {"withdrawn": in_graph}, {"input_ids": len(ids), "in_graph": len(in_graph)}


def resolve_label_rows(rows: pl.DataFrame) -> pl.DataFrame:
    """Collapse per-source rows to one ``(drug_id, disease_id)`` row via the precedence rule."""
    grouped: dict[tuple[str, str], tuple[set[str], set[str]]] = {}
    for drug, disease, tier, source in rows.iter_rows():
        t, s = grouped.setdefault((drug, disease), (set(), set()))
        t.add(tier)
        s.add(source)
    out = [
        (drug, disease, resolve_tier(t), "|".join(sorted(s)))
        for (drug, disease), (t, s) in sorted(grouped.items())
    ]
    return pl.DataFrame(out, schema={c: pl.Utf8 for c in LABEL_ROW_COLUMNS}, orient="row")


# --------------------------------------------------------------------------- loading


# label-source switch (config/benchmark.yaml: label_sources) -> file in data/external
SOURCE_FILES = {
    "drugcentral_contraindications": "drugcentral_contraindications.csv",
    "sidekick": "sidekick.csv",
    "sider_adr": "sider_adr.csv",
    "chembl_withdrawn": "withdrawn.csv",
    "atc": "atc.csv",
}


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_inputs(
    subgraph_dir: Path | str, external_dir: Path | str, label_sources: Mapping[str, bool] | None = None
) -> RawInputs:
    """Load the drug-centric subgraph and exactly the external tables enabled in ``label_sources``.

    ``label_sources=None`` enables everything present (tests only). The enabled set is recorded in ``notes``
    so that the manifest states which inputs a build used."""
    sub = Path(subgraph_dir)
    nodes = pl.read_parquet(sub / "nodes.parquet")
    edges = pl.read_parquet(sub / "edges.parquet")
    ext_dir = Path(external_dir)
    on = set(SOURCE_FILES) if label_sources is None else {k for k, v in label_sources.items() if v and k in SOURCE_FILES}
    files = {SOURCE_FILES[k] for k in on}
    if label_sources is not None:  # a switch that is on must have its file: never build a release that claims a source it lacks
        missing = sorted(f for f in files if not (ext_dir / f).exists())
        if missing:
            raise FileNotFoundError(
                f"config/benchmark.yaml enables label sources whose files are missing from {ext_dir}: {', '.join(missing)}. "
                "Fetch them (python -m polarity.data.hub fetch <source>, see data/README.md) or switch the source off.")
    external, report = load_external_labels(ext_dir, nodes, files) if ext_dir.exists() else (None, {})
    flags, flag_report = ({}, {})
    if "withdrawn.csv" in files and ext_dir.exists():
        flags, flag_report = load_external_drug_flags(ext_dir, nodes)
        if flag_report:
            report["withdrawn.csv"] = flag_report
    atc: dict[str, str] = {}
    atc_file = ext_dir / "atc.csv"
    if "atc.csv" in files and atc_file.exists():
        t = _read_table(atc_file)
        col = "drug_id" if "drug_id" in t.columns else "drug_chembl"
        atc = {str(a): str(b) for a, b in t.select(col, "atc_code").iter_rows() if a and b}
    hashed = [sub / "nodes.parquet", sub / "edges.parquet", *(ext_dir / f for f in sorted(files) if (ext_dir / f).exists())]
    return RawInputs(nodes=nodes, edges=edges, external_labels=external, drug_flags=flags, atc=atc,
                     notes={"external": report, "label_sources_enabled": sorted(on),
                            "input_hashes": {p.name: file_sha256(p) for p in hashed}})


def dump_notes(notes: Mapping[str, object]) -> str:
    return json.dumps(notes, indent=2, sort_keys=True, default=str)


__all__: Sequence[str] = (
    "RawInputs",
    "map_external_labels",
    "load_external_labels",
    "kg_label_rows",
    "resolve_label_rows",
    "load_inputs",
)
