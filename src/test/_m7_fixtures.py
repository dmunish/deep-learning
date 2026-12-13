"""Shared synthetic graph for the M7 tests (build_splits / check_leakage).

Real molecules with measured Morgan(2, 2048) Tanimoto similarities:

* chain 1: benzoic ~ salicylic (0.45), salicylic ~ methyl salicylate (0.54), but
  benzoic vs methyl salicylate is only 0.29, so at threshold 0.40 they form ONE component
  although the two ends are not similar (the case plain Butina would split).
* chain 2: theophylline ~ caffeine (0.46), caffeine ~ theobromine (0.53), theophylline vs
  theobromine 0.29.
* nicotine, triethylamine, cyclohexane, glycine are dissimilar to everything above (< 0.40).
"""

from __future__ import annotations

import json

import polars as pl

THRESHOLD = 0.40

SMILES: dict[str, str] = {
    "DRG:benzoic": "c1ccccc1C(=O)O",
    "DRG:salicylic": "OC(=O)c1ccccc1O",
    "DRG:methylsal": "COC(=O)c1ccccc1O",
    "DRG:theophylline": "Cn1c(=O)c2[nH]cnc2n(C)c1=O",
    "DRG:caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "DRG:theobromine": "Cn1cnc2c1c(=O)[nH]c(=O)n2C",
    "DRG:nicotine": "CN1CCCC1c1cccnc1",
    "DRG:triethylamine": "CCN(CC)CC",
    "DRG:cyclohexane": "C1CCCCC1",
}
CHAIN_1 = ["DRG:benzoic", "DRG:salicylic", "DRG:methylsal"]
CHAIN_2 = ["DRG:theophylline", "DRG:caffeine", "DRG:theobromine"]
NO_SMILES_DRUGS = ["DRG:biologic1", "DRG:biologic2"]  # no structure at all
BAD_SMILES_DRUG = "DRG:garbage"  # a SMILES string RDKit cannot parse
ALL_DRUGS = sorted([*SMILES, *NO_SMILES_DRUGS, BAD_SMILES_DRUG])
DISEASES = ["DIS:d1", "DIS:d2"]
GENES = ["GEN:g1", "GEN:g2"]


def nodes_df() -> pl.DataFrame:
    rows = []
    for d in ALL_DRUGS:
        if d in SMILES:
            props = {"canonical_smiles": SMILES[d], "name": d}
        elif d == BAD_SMILES_DRUG:
            props = {"canonical_smiles": "this is not a smiles ((("}
        else:
            props = {"name": d}
        rows.append((d, "DRG", json.dumps(props)))
    rows += [(x, "DIS", json.dumps({"name": x})) for x in DISEASES]
    rows += [(x, "GEN", json.dumps({"name": x})) for x in GENES]
    return pl.DataFrame(rows, schema=["id", "label", "properties"], orient="row")


def edges_df(extra: list[tuple[str, str, str, str]] | None = None) -> pl.DataFrame:
    """Every drug has DRG-DIS edges to both diseases, one DRG-GEN edge and one DRG-PHE-like edge."""
    rows: list[tuple[str, str, str, str]] = []
    for d in ALL_DRUGS:
        rows.append((d, DISEASES[0], "DRG-DIS", "INDICATION"))
        rows.append((d, DISEASES[1], "DRG-DIS", "CONTRAINDICATION"))
        rows.append((d, GENES[0], "DRG-GEN", "TARGETS"))
    # drug-drug edges: a PARENT link between two chemically unrelated drugs and an interaction
    rows.append(("DRG:nicotine", "DRG:triethylamine", "DRG-DRG", "PARENT"))
    rows.append(("DRG:cyclohexane", "DRG:caffeine", "DRG-DRG", "SYNERGISTIC_INTERACTION"))
    rows += extra or []
    return pl.DataFrame(rows, schema=["from", "to", "label", "relation"], orient="row")
