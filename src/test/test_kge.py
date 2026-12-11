import polars as pl

from src.models.kge.train import build_pykeen_triples


def test_build_pykeen_triples_preserves_distinct_relations():
    edges = pl.DataFrame(
        [
            {"from": "DRG1", "to": "DIS1", "label": "DRG-DIS", "relation": "INDICATION"},
            {"from": "DRG2", "to": "DIS1", "label": "DRG-DIS", "relation": "CONTRAINDICATION"},
            {"from": "DRG2", "to": "GEN1", "label": "DRG-GEN", "relation": "ANTAGONIST"},
        ]
    )
    triples = build_pykeen_triples(edges)
    assert triples.shape == (3, 3)
    assert set(triples[:, 1].tolist()) == {
        "DRG-DIS:INDICATION",
        "DRG-DIS:CONTRAINDICATION",
        "DRG-GEN:ANTAGONIST",
    }
