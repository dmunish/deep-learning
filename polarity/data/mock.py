"""Synthetic 200-node OptimusKG-shaped fixture (M0.5): ``data/mock_v2/`` and unit-test inputs.

The generator produces *raw* OptimusKG-layout tables and then runs the **real** benchmark builder,
so the mock exercises exactly the code path used on the full graph. Structure planted on purpose:

* 10 drug families x 8 drugs; family members share a fingerprint prototype (Tanimoto >> 0.6) and
  target genes, so Tanimoto/UMAP splits have meaningful groups.
* 8 therapeutic areas; each disease is tied to a gene module. Family drugs that *inhibit* the
  module's genes are indicated; drugs from other families that *activate* the same genes are
  contraindicated (a sign-resolvable signal, so polarity is learnable but needs sign awareness).
* A few withdrawn / boxed-warning drugs and symmetric ``GEN-GEN`` edges stored in both directions.

Nodes: 80 drugs + 40 diseases + 60 genes + 20 phenotypes = 200.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from polarity.data.build import BuildConfig, build_benchmark
from polarity.data.inputs import RawInputs
from polarity.core.schemas import FP_BITS

N_FAMILIES = 10
FAMILY_SIZE = 8
N_DISEASES = 40
N_GENES = 60
N_PHENOTYPES = 20
N_AREAS = 8


def make_mock_raw(seed: int = 0) -> RawInputs:
    rng = np.random.default_rng(seed)
    nodes: list[tuple[str, str, str]] = []
    edges: list[tuple[str, str, str, str, bool, str]] = []

    drugs = [f"CHEMBL{1000 + i}" for i in range(N_FAMILIES * FAMILY_SIZE)]
    diseases = [f"MONDO_{9000 + i}" for i in range(N_DISEASES)]
    genes = [f"ENSG{i:05d}" for i in range(N_GENES)]
    phenos = [f"HP_{i:04d}" for i in range(N_PHENOTYPES)]
    family = {d: i // FAMILY_SIZE for i, d in enumerate(drugs)}

    # gene module per family: 6 genes (modules of neighbouring families overlap a little)
    module = {f: [genes[(f * 5 + k) % N_GENES] for k in range(6)] for f in range(N_FAMILIES)}
    proto = {f: (rng.random(FP_BITS) < 0.10).astype(np.uint8) for f in range(N_FAMILIES)}
    fingerprints: dict[str, np.ndarray] = {}
    withdrawn = set(rng.choice(drugs, size=4, replace=False).tolist())
    boxed = set(rng.choice(drugs, size=8, replace=False).tolist())

    for d in drugs:
        fp = proto[family[d]].copy()
        flip = rng.choice(FP_BITS, size=12, replace=False)
        fp[flip] ^= 1
        fingerprints[d] = fp
        props = {
            "name": f"drug_{d[-4:]}", "type": "Small molecule", "synonyms": [f"brand_{d[-4:]}"],
            "canonical_smiles": "C", "has_been_withdrawn": d in withdrawn, "black_box_warning": d in boxed,
        }
        nodes.append((d, "DRG", json.dumps(props)))
    for i, dis in enumerate(diseases):
        fam = i % N_FAMILIES
        props = {"name": f"disease_{i}", "therapeutic_areas": [f"area{fam % N_AREAS}"], "exact_synonyms": [f"dz{i}"]}
        nodes.append((dis, "DIS", json.dumps(props)))
    for g in genes:
        nodes.append((g, "GEN", json.dumps({"symbol": g})))
    for p in phenos:
        nodes.append((p, "PHE", json.dumps({"name": f"phenotype {p}"})))

    def edge(a: str, b: str, label: str, rel: str, und: bool = False, props: dict | None = None) -> None:
        edges.append((a, b, label, rel, und, json.dumps(props or {})))

    # drug -> gene (family module genes; first half inhibit, family-specific activators exist too)
    inhibits: dict[str, set[str]] = {}
    activates: dict[str, set[str]] = {}
    for d in drugs:
        mod = module[family[d]]
        n_pick = int(rng.integers(2, 5))
        picked = rng.choice(mod, size=n_pick, replace=False).tolist()
        mode = "inhibit" if (int(d[-4:]) % 4) != 3 else "activate"  # 1 in 4 drugs activates instead
        for g in picked:
            edge(d, g, "DRG-GEN", "INHIBITOR" if mode == "inhibit" else "AGONIST")
        (inhibits if mode == "inhibit" else activates)[d] = set(picked)
        edge(d, genes[int(rng.integers(0, N_GENES))], "DRG-GEN", "ENZYME")  # PK edge, ignored as target
    # disease -> gene: its family's module
    dis_genes: dict[str, list[str]] = {}
    for i, dis in enumerate(diseases):
        fam = i % N_FAMILIES
        gs = rng.choice(module[fam], size=4, replace=False).tolist()
        dis_genes[dis] = gs
        for g in gs:
            edge(dis, g, "DIS-GEN", "ASSOCIATED_WITH", True, {"evidence_score": float(rng.uniform(0.3, 1.0))})
        for p in rng.choice(phenos, size=3, replace=False):
            edge(dis, str(p), "DIS-PHE", "PHENOTYPE_PRESENT")
    for d in drugs[:20]:
        edge(d, str(rng.choice(phenos)), "DRG-PHE", "ASSOCIATED_WITH")

    # labels: inhibitors that hit a disease gene are indicated; activators of disease genes are contraindicated
    for dis in diseases:
        dg = set(dis_genes[dis])
        for d in drugs:
            if inhibits.get(d, set()) & dg:
                edge(d, dis, "DRG-DIS", "INDICATION", False, {"highest_clinical_trial_phase": 4.0})
            elif activates.get(d, set()) & dg:
                edge(d, dis, "DRG-DIS", "CONTRAINDICATION", False, {"highest_clinical_trial_phase": None})
    # symmetric gene-gene edges stored in both orientations, and drug-drug edges
    for _ in range(40):
        a, b = rng.choice(genes, size=2, replace=False)
        edge(str(a), str(b), "GEN-GEN", "INTERACTS_WITH", True)
        edge(str(b), str(a), "GEN-GEN", "INTERACTS_WITH", True)
    for f in range(N_FAMILIES):
        a, b = drugs[f * FAMILY_SIZE], drugs[f * FAMILY_SIZE + 1]
        edge(a, b, "DRG-DRG", "PARENT")
        edge(a, drugs[((f + 1) % N_FAMILIES) * FAMILY_SIZE], "DRG-DRG", "SYNERGISTIC_INTERACTION", True)

    nodes_df = pl.DataFrame(nodes, schema={"id": pl.Utf8, "label": pl.Utf8, "properties": pl.Utf8}, orient="row")
    edges_df = pl.DataFrame(
        edges,
        schema={"from": pl.Utf8, "to": pl.Utf8, "label": pl.Utf8, "relation": pl.Utf8,
                "undirected": pl.Boolean, "properties": pl.Utf8},
        orient="row",
    )
    atc = {d: f"L0{family[d] % 5}A{family[d]}" for d in drugs}
    return RawInputs(nodes=nodes_df, edges=edges_df, atc=atc, fingerprints=fingerprints,
                     notes={"mock": True})


MOCK_CONFIG = BuildConfig(seed=0, min_test_pairs=5, target_caliper=None, degree_caliper=1.0)


def build_mock_benchmark(out_dir: Path | str, seed: int = 0, **cfg: Any) -> dict[str, Any]:
    """Write a complete, schema-valid ``mock_v2`` benchmark directory and return its manifest."""
    base = {**MOCK_CONFIG.__dict__, "seed": seed, **cfg}
    return build_benchmark(make_mock_raw(seed), out_dir, BuildConfig(**base))


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Generate the 200-node mock_v2 benchmark")
    ap.add_argument("--out-dir", default=str(paths.mock_dir()))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    m = build_mock_benchmark(args.out_dir, args.seed)
    print(json.dumps({"tier_counts": m["tier_counts"], "leakage_all_pass": m["leakage_all_pass"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
