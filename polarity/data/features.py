"""Node, triple and feature tables for the benchmark (M1.5 + the ``triples.parquet`` edge policy)."""

from __future__ import annotations

import base64
import json
from collections import defaultdict
from typing import Mapping

import numpy as np
import polars as pl

from polarity.core.taxonomy import PK_RELATIONS, parse_properties
from polarity.data.inputs import RawInputs
from polarity.core.schemas import FP_BITS, RARE_DISEASE_MAX_INDICATIONS

# DRG-GEN relations that inhibit / activate the target (sign used for symbolic paths and features).
INHIBITING = frozenset(
    {"INHIBITOR", "ANTAGONIST", "NEGATIVE_MODULATOR", "BLOCKER", "DEGRADER", "INVERSE_AGONIST",
     "ANTISENSE_INHIBITOR", "CHANNEL_BLOCKER", "ALLOSTERIC_ANTAGONIST", "SUPPRESSOR"}
)
ACTIVATING = frozenset(
    {"AGONIST", "ACTIVATOR", "POSITIVE_MODULATOR", "PARTIAL_AGONIST", "INDUCER", "STIMULATOR",
     "OPENER", "POTENTIATOR", "RELEASING_AGENT"}
)
# Indication-like non-DRG-DIS relations that would leak held-out labels (DEC-013).
LEAKY_RELATIONS: frozenset[tuple[str, str]] = frozenset(
    {("DRG-PHE", "INDICATION"), ("DRG-PHE", "OFF_LABEL_USE"), ("DRG-BPO", "INDICATION")}
)


def relation_sign(relation: str) -> int:
    """+1 activating, -1 inhibiting, 0 unsigned/other."""
    r = relation.upper()
    return -1 if r in INHIBITING else (1 if r in ACTIVATING else 0)


# ----------------------------------------------------------------------------- fingerprints


def pack_fp_b64(bits: np.ndarray) -> str:
    return base64.b64encode(np.packbits(bits.astype(np.uint8)).tobytes()).decode("ascii")


def unpack_fp_b64(text: str, n_bits: int = FP_BITS) -> np.ndarray:
    return np.unpackbits(np.frombuffer(base64.b64decode(text), dtype=np.uint8))[:n_bits]


def drug_fingerprints(raw: RawInputs, n_bits: int = FP_BITS) -> tuple[list[str], np.ndarray, set[str]]:
    """``(sorted drug ids, bit matrix (n, n_bits) uint8, ids with a parsable structure)``."""
    drugs = raw.nodes.filter(pl.col("label") == "DRG")
    ids = sorted(str(i) for i in drugs["id"].to_list())
    bits = np.zeros((len(ids), n_bits), dtype=np.uint8)
    has: set[str] = set()
    if raw.fingerprints is not None:
        for k, d in enumerate(ids):
            fp = raw.fingerprints.get(d)
            if fp is not None:
                bits[k] = np.asarray(fp, dtype=np.uint8)[:n_bits]
                has.add(d)
        return ids, bits, has

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    index = {d: k for k, d in enumerate(ids)}
    arr = np.zeros((n_bits,), dtype=np.uint8)
    for nid, props in drugs.select("id", "properties").iter_rows():
        smiles = parse_properties(props).get("canonical_smiles")
        if not isinstance(smiles, str) or not smiles.strip():
            continue
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            continue
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), arr)
        bits[index[str(nid)]] = arr
        has.add(str(nid))
    return ids, bits, has


# ----------------------------------------------------------------------------- targets


def pharmacological_target_actions(edges: pl.DataFrame) -> dict[str, dict[str, int]]:
    """``{drug: {gene: sign}}`` over pharmacological ``DRG-GEN`` edges (PK relations excluded)."""
    g = edges.filter(
        (pl.col("label") == "DRG-GEN") & ~pl.col("relation").is_in(list(PK_RELATIONS))
    ).select("from", "to", "relation")
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for drug, gene, rel in g.iter_rows():
        s = relation_sign(rel)
        prev = out[drug].get(gene)
        # a signed relation beats an unsigned one; conflicting signs collapse to 0
        if prev is None or prev == 0:
            out[drug][gene] = s
        elif s not in (0, prev):
            out[drug][gene] = 0
    return dict(out)


def gene_vocab(edges: pl.DataFrame, drug_targets: Mapping[str, Mapping[str, int]]) -> list[str]:
    genes = {g for t in drug_targets.values() for g in t}
    genes |= set(edges.filter(pl.col("label") == "DIS-GEN")["to"].to_list())
    return sorted(genes)


# ----------------------------------------------------------------------------- tables


def build_nodes_table(raw: RawInputs) -> pl.DataFrame:
    rows = []
    for nid, label, props in raw.nodes.select("id", "label", "properties").iter_rows():
        p = parse_properties(props)
        aliases: list[str] = []
        for key in ("synonyms", "trade_names", "exact_synonyms"):
            v = p.get(key)
            if isinstance(v, list):
                aliases.extend(str(x) for x in v if x)
        rows.append((str(nid), str(label), str(p.get("name") or p.get("symbol") or nid), json.dumps(sorted(set(aliases)))))
    return pl.DataFrame(
        rows,
        schema={"node_id": pl.Utf8, "node_type": pl.Utf8, "name": pl.Utf8, "aliases_json": pl.Utf8},
        orient="row",
    )


def build_triples_table(raw: RawInputs) -> pl.DataFrame:
    """Background graph only: no drug-disease labels, no indication-like DRG-PHE/BPO edges."""
    e = raw.edges.filter(pl.col("label") != "DRG-DIS")
    leaky = pl.lit(False)
    for lab, rel in LEAKY_RELATIONS:
        leaky = leaky | ((pl.col("label") == lab) & (pl.col("relation") == rel))
    e = e.filter(~leaky)
    undirected = e["undirected"] if "undirected" in e.columns else pl.Series([False] * e.height)
    e = e.with_columns(undirected.alias("_und"))
    # mark the second orientation of each symmetric pair as inverse
    rev = e.select(
        pl.col("to").alias("from"), pl.col("from").alias("to"), "label", "relation",
        pl.lit(True).alias("_has_rev"),
    ).unique(["from", "to", "label", "relation"])
    e = e.join(rev, on=["from", "to", "label", "relation"], how="left")
    e = e.with_columns(
        (pl.col("_und") & pl.col("_has_rev").fill_null(False) & (pl.col("from") > pl.col("to"))).alias(
            "is_inverse"
        )
    )
    sign = pl.when(pl.col("label") == "DRG-GEN").then(
        pl.col("relation").map_elements(relation_sign, return_dtype=pl.Int64)
    ).otherwise(0)
    # a phenotype-level CONTRAINDICATION is background evidence, not a drug-disease label: keep it
    # under a namespaced relation so ``triples.parquet`` never carries a bare label relation
    namespaced = pl.when(pl.col("label").is_in(["DRG-PHE", "DRG-BPO"]) & pl.col("relation").is_in(["INDICATION", "CONTRAINDICATION"])).then(
        pl.col("label") + ":" + pl.col("relation")
    ).otherwise(pl.col("relation"))
    polarity = pl.when(namespaced == "DRG-PHE:CONTRAINDICATION").then(-1).otherwise(sign)
    return e.select(
        pl.col("from").alias("head_id"),
        namespaced.alias("relation"),
        pl.col("to").alias("tail_id"),
        pl.lit("OPTIMUSKG").alias("source"),
        polarity.cast(pl.Int8).alias("edge_polarity"),
        pl.col("is_inverse"),
        (pl.col("label") == "DRG-DRG").alias("is_drug_drug"),
    )


def build_drug_features(
    raw: RawInputs,
    ids: list[str],
    bits: np.ndarray,
    has_structure: set[str],
    drug_targets: Mapping[str, Mapping[str, int]],
    vocab: Mapping[str, int],
) -> pl.DataFrame:
    names: dict[str, tuple[str, str]] = {}
    for nid, props in raw.nodes.filter(pl.col("label") == "DRG").select("id", "properties").iter_rows():
        p = parse_properties(props)
        aliases = [str(x) for k in ("synonyms", "trade_names") for x in (p.get(k) or []) if x]
        names[str(nid)] = (str(p.get("name") or nid), json.dumps(sorted(set(aliases))))
    rows = []
    for k, d in enumerate(ids):
        tg = drug_targets.get(d, {})
        idx = sorted(vocab[g] for g in tg if g in vocab)
        vals = [float(tg[g]) for g in sorted((g for g in tg if g in vocab), key=lambda x: vocab[x])]
        atc = raw.atc.get(d)
        rows.append(
            (
                d,
                pack_fp_b64(bits[k]) if d in has_structure else "",
                d in has_structure,
                idx,
                vals,
                atc[:3] if atc else None,
                names.get(d, (d, "[]"))[0],
                names.get(d, (d, "[]"))[1],
            )
        )
    return pl.DataFrame(
        rows,
        schema={
            "drug_id": pl.Utf8, "morgan_fp_1024_b64": pl.Utf8, "has_structure": pl.Boolean,
            "target_action_indices": pl.List(pl.Int64), "target_action_vals": pl.List(pl.Float64),
            "atc_l2": pl.Utf8, "drug_name": pl.Utf8, "aliases_json": pl.Utf8,
        },
        orient="row",
    )


def build_disease_features(
    raw: RawInputs, labels: pl.DataFrame, vocab: Mapping[str, int]
) -> pl.DataFrame:
    n_ind = labels.filter(pl.col("tier") == "indication").group_by("disease_id").len()
    rare = {d: n < RARE_DISEASE_MAX_INDICATIONS for d, n in n_ind.iter_rows()}
    dg = raw.edges.filter(pl.col("label") == "DIS-GEN").select("from", "to", "properties")
    genes: dict[str, dict[int, float]] = defaultdict(dict)
    for dis, gene, props in dg.iter_rows():
        if gene in vocab:
            score = parse_properties(props).get("evidence_score")
            genes[dis][vocab[gene]] = float(score) if isinstance(score, (int, float)) else 1.0
    rows = []
    for nid, props in raw.nodes.filter(pl.col("label") == "DIS").select("id", "properties").iter_rows():
        p = parse_properties(props)
        aliases = [str(x) for k in ("exact_synonyms", "related_synonyms") for x in (p.get(k) or []) if x]
        g = genes.get(str(nid), {})
        keys = sorted(g)
        rows.append(
            (str(nid), str(p.get("name") or nid), json.dumps(sorted(set(aliases))), keys,
             [g[k] for k in keys], rare.get(str(nid), True))
        )
    return pl.DataFrame(
        rows,
        schema={
            "disease_id": pl.Utf8, "disease_name": pl.Utf8, "aliases_json": pl.Utf8,
            "gene_indices": pl.List(pl.Int64), "gene_vals": pl.List(pl.Float64),
            "is_rare_disease": pl.Boolean,
        },
        orient="row",
    )
