"""Fetch and normalise the public tables Benchmark v2 can use (everything lands under ``data/external/``, gitignored).

Sources and what they become:

* SIDER 4.1 ``meddra_all_se`` + ``drug_names``  -> ``sider_adr.csv``           (tier ``adr_signal``)
* DrugCentral SQL dump, table ``omop_relationship`` (``contraindication``) -> ``drugcentral_contraindications.csv``
  (tier ``contraindication_rel``) and ``atc.csv`` from ``struct2atc``/``atc``
* KEGG human pathways (KGML)                    -> ``kegg_signed_edges.csv`` for the symbolic baseline
* Open Targets ``drug_warning`` snapshots        -> drug-level withdrawn / boxed-warning sets and their delta

Network access is injected (``fetch``) so every parser is tested offline on tiny fixtures. Licences differ by
source (KEGG is free for academic use only; DrugCentral CC-BY-SA; SIDER CC-BY-NC-SA; Open Targets CC0): the files are
never committed and the paper should cite each source.
"""

from __future__ import annotations

import csv
import gzip
import io
import time
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, Sequence

import polars as pl

Fetch = Callable[[str], bytes]
UA = "research-benchmark-builder/1.0"


def http_get(url: str, *, retries: int = 3, timeout: int = 120) -> bytes:
    last: Exception | None = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - retry any transient network failure
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"GET {url} failed: {last}")


# ----------------------------------------------------------------------------- SIDER


def sider_to_adr(se_gz: bytes, names_tsv: bytes) -> pl.DataFrame:
    """``meddra_all_se.tsv.gz`` rows (preferred terms only) joined to drug names -> ``drug_name, disease_cui``.

    Columns of ``meddra_all_se``: flat id, stereo id, label CUI, concept type (LLT/PT), MedDRA CUI, side-effect name.
    The MedDRA CUI is what OptimusKG diseases are matched on; preferred terms only, to avoid duplicate synonyms.
    """
    names = {}
    for line in names_tsv.decode("utf-8", "replace").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            names[parts[0]] = parts[1]
    rows = set()
    with gzip.open(io.BytesIO(se_gz), "rt", encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6 or p[3] != "PT":
                continue
            name = names.get(p[0])
            if name:
                rows.add((name, p[4], p[5]))
    return pl.DataFrame(sorted(rows), schema={"drug_name": pl.Utf8, "disease_cui": pl.Utf8, "disease_name": pl.Utf8}, orient="row")


def fetch_sider(out_dir: Path, fetch: Fetch = http_get) -> dict[str, int]:
    base = "https://sideeffects.embl.de/media/download/"
    df = sider_to_adr(fetch(base + "meddra_all_se.tsv.gz"), fetch(base + "drug_names.tsv"))
    out_dir.mkdir(parents=True, exist_ok=True)
    df.write_csv(out_dir / "sider_adr.csv")
    return {"rows": df.height, "drugs": df["drug_name"].n_unique(), "effects": df["disease_cui"].n_unique()}


# ----------------------------------------------------------------------------- KEGG


def kegg_symbol_map(list_hsa_text: str) -> dict[str, list[str]]:
    """``hsa:7157 -> ["TP53"]`` from ``/list/hsa`` (the description's first comma-separated token is the symbol)."""
    out: dict[str, list[str]] = {}
    for line in list_hsa_text.splitlines():
        p = line.split("\t")
        if len(p) >= 4 and p[1] == "CDS":
            sym = p[3].split(";")[0].split(",")[0].strip()
            if sym:
                out[p[0]] = [sym]
    return out


def kegg_pathway_ids(list_pathway_text: str) -> list[str]:
    return [line.split("\t")[0].replace("path:", "") for line in list_pathway_text.splitlines() if line.startswith(("hsa", "path:hsa"))]


def fetch_kegg_edges(out_csv: Path, fetch: Fetch = http_get, *, sleep: float = 0.35, limit: int | None = None,
                     log: Callable[[str], None] = print) -> dict[str, int]:
    """Download human KGML files and write ``source_symbol,target_symbol,sign`` (deduplicated)."""
    from src.v2.symbolic import parse_kgml

    base = "https://rest.kegg.jp/"
    sym = kegg_symbol_map(fetch(base + "list/hsa").decode("utf-8", "replace"))
    pids = kegg_pathway_ids(fetch(base + "list/pathway/hsa").decode("utf-8", "replace"))[:limit]
    edges: set[tuple[str, str, int]] = set()
    failed = 0
    for i, pid in enumerate(pids):
        try:
            edges.update(parse_kgml(fetch(f"{base}get/{pid}/kgml").decode("utf-8", "replace"), sym))
        except Exception as e:  # noqa: BLE001 - one bad pathway must not abort the crawl
            failed += 1
            log(f"  skip {pid}: {str(e)[:80]}")
        if sleep and i < len(pids) - 1:
            time.sleep(sleep)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source_symbol", "target_symbol", "sign"])
        w.writerows(sorted(edges))
    return {"pathways": len(pids), "failed": failed, "edges": len(edges), "genes": len({e[0] for e in edges} | {e[1] for e in edges})}


# ----------------------------------------------------------------------------- DrugCentral


def iter_pg_copy(path: Path | str, tables: Iterable[str]) -> Iterator[tuple[str, list[str], list[list[str | None]]]]:
    """Stream a ``pg_dump`` (plain SQL, optionally ``.gz``) and yield ``(table, columns, rows)`` per wanted COPY block.

    Rows are lists of text fields (``\\N`` -> ``None``); only the requested tables are materialised.
    """
    want = set(tables)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:  # type: ignore[operator]
        cols: list[str] | None = None
        name = ""
        rows: list[list[str | None]] = []
        for line in fh:
            if cols is None:
                if line.startswith("COPY "):
                    head = line.split(" FROM ")[0]
                    tbl = head[5:].split(" (")[0].replace("public.", "").strip()
                    if tbl in want:
                        name = tbl
                        cols = [c.strip() for c in head.split("(", 1)[1].rstrip(") \n").split(",")]
                        rows = []
                continue
            if line.startswith("\\."):
                yield name, cols, rows
                cols = None
                continue
            rows.append([None if v == "\\N" else v for v in line.rstrip("\n").split("\t")])
        # a truncated stream (cols not None) is dropped on purpose: never emit a half table


def drugcentral_tables(path: Path | str) -> dict[str, pl.DataFrame]:
    wanted = ("omop_relationship", "identifier", "struct2atc", "atc", "structures", "id_type")
    out: dict[str, pl.DataFrame] = {}
    for name, cols, rows in iter_pg_copy(path, wanted):
        out[name] = pl.DataFrame(rows, schema={c: pl.Utf8 for c in cols}, orient="row")
    return out


def drugcentral_outputs(t: Mapping[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Contraindications (``drug_chembl, disease_cui, disease_name``), indications (for the label audit) and ATC."""
    ident = t["identifier"]
    # ``identifier.id_type`` holds the type *name* (e.g. "ChEMBL_ID"), so select on that and on the CHEMBL prefix
    chembl = ident.filter(pl.col("id_type").str.to_lowercase().str.contains("chembl") | pl.col("identifier").str.starts_with("CHEMBL"))
    s2c = chembl.select(pl.col("struct_id"), pl.col("identifier").alias("drug_chembl")).unique()
    rel = t["omop_relationship"].with_columns(pl.col("relationship_name").str.to_lowercase())
    cuis = pl.col("umls_cui").alias("disease_cui")
    contra = (rel.filter(pl.col("relationship_name") == "contraindication").join(s2c, on="struct_id")
              .select("drug_chembl", cuis, pl.col("concept_name").alias("disease_name")).drop_nulls("drug_chembl").unique())
    ind = (rel.filter(pl.col("relationship_name") == "indication").join(s2c, on="struct_id")
           .select("drug_chembl", cuis, pl.col("concept_name").alias("disease_name")).drop_nulls("drug_chembl").unique())
    out = {"contra": contra, "indication": ind}
    if "struct2atc" in t:
        atc = (t["struct2atc"].join(s2c, on="struct_id").select("drug_chembl", pl.col("atc_code")).drop_nulls().unique(subset=["drug_chembl"]))
        out["atc"] = atc
    return out


def write_drugcentral(dump: Path | str, out_dir: Path) -> dict[str, int]:
    res = drugcentral_outputs(drugcentral_tables(dump))
    out_dir.mkdir(parents=True, exist_ok=True)
    res["contra"].write_csv(out_dir / "drugcentral_contraindications.csv")
    res["indication"].write_csv(out_dir / "drugcentral_indications.csv")  # label audit only; not a benchmark source
    if "atc" in res:
        res["atc"].write_csv(out_dir / "atc.csv")
    return {k: v.height for k, v in res.items()}


# ----------------------------------------------------------------------------- Open Targets drug warnings

OT_TYPES = {"Withdrawn": "withdrawn", "Black Box Warning": "warning_boxed"}


def ot_flagged(df: pl.DataFrame) -> dict[str, set[str]]:
    """``{tier: {chembl ids}}`` from an Open Targets ``drug_warning`` frame."""
    out: dict[str, set[str]] = {"withdrawn": set(), "warning_boxed": set()}
    for ids, wt in df.select("chemblIds", "warningType").iter_rows():
        tier = OT_TYPES.get(wt)
        if tier and ids:
            out[tier].update(str(i) for i in ids)
    return out


def ot_delta(old: pl.DataFrame, new: pl.DataFrame, exclude_drugs: Iterable[str] = ()) -> dict[str, set[str]]:
    """Drugs flagged in ``new`` but not ``old`` and not already known to the benchmark (``exclude_drugs``).

    Excluding benchmark-known drugs is what makes the test prospective for a model trained on the benchmark: the
    benchmark's own flags may be newer than the OT ``old`` snapshot.
    """
    a, b, ex = ot_flagged(old), ot_flagged(new), set(exclude_drugs)
    return {t: (b[t] - a[t]) - ex for t in b}


OT_BASE = "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform"
DC_DUMP = "https://unmtid-dbs.net/download/DrugCentral/2027/db_dump/drugcentral.dump.09022026.sql.gz"


def fetch_ot_warning(version: str, out: Path, fetch: Fetch = http_get) -> Path:
    """Download one Open Targets release's ``drug_warning`` parquet (small) to ``out``."""
    listing = fetch(f"{OT_BASE}/{version}/output/drug_warning/").decode("utf-8", "replace")
    import re

    parts = re.findall(r'href="(part-[^"]+\.parquet)"', listing)
    if not parts:
        raise RuntimeError(f"no drug_warning parquet in Open Targets release {version}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(fetch(f"{OT_BASE}/{version}/output/drug_warning/{parts[0]}"))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json
    import subprocess

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["sider", "kegg", "drugcentral", "ot", "all"])
    ap.add_argument("--ext-dir", type=Path, default=Path("data/external"))
    ap.add_argument("--ot-old", default="25.03")
    ap.add_argument("--ot-new", default="26.06")
    a = ap.parse_args(argv)
    ext, rep = a.ext_dir, {}
    if a.what in ("sider", "all"):
        rep["sider"] = fetch_sider(ext)
    if a.what in ("kegg", "all"):
        rep["kegg"] = fetch_kegg_edges(ext / "kegg_signed_edges.csv")
    if a.what in ("ot", "all"):
        for v in (a.ot_old, a.ot_new):
            fetch_ot_warning(v, ext / "ot" / f"warn_{v}.parquet")
        rep["ot"] = {"old": a.ot_old, "new": a.ot_new}
    if a.what in ("drugcentral", "all"):
        dump = ext / "raw" / "drugcentral.sql.gz"
        if not dump.exists():
            subprocess.run(["curl", "-sL", "-C", "-", "-o", str(dump), DC_DUMP], check=True)
        rep["drugcentral"] = write_drugcentral(dump, ext)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
