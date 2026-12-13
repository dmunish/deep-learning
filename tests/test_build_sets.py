"""Tests for M4b set construction (`src/data/build_sets.py`) on a tiny synthetic graph."""

from __future__ import annotations

import json
import unittest

import polars as pl

from src.data.build_sets import build_sets
from src.data.taxonomy import qualifies_tier2_safety_flag, qualifies_tier3_phenocopy


def _n(i, label, **props):
    return {"id": i, "label": label, "properties": json.dumps(props)}


def _e(src, dst, label, relation, **props):
    return {"from": src, "to": dst, "label": label, "relation": relation, "properties": json.dumps(props)}


def fixture():
    nodes = [
        _n("D1", "DIS", name="Parkinson disease", exact_synonyms=["parkinsonism"]),
        _n("D2", "DIS", name="Asthma", exact_synonyms=[]),
        _n("D3", "DIS", name="No benefit disease"),
        _n("levo", "DRG", name="levodopa"),
        _n("halo", "DRG", name="haloperidol"),
        _n("rofe", "DRG", name="rofecoxib-like", has_been_withdrawn=True),
        _n("bbw_noshare", "DRG", black_box_warning=True),
        _n("pk_only", "DRG", black_box_warning=True),
        _n("levo2", "DRG"),
        _n("plain_share", "DRG"),
        _n("silent", "DRG"),
        _n("both", "DRG"),
        _n("metoc", "DRG"),
        _n("direct", "DRG"),
        _n("generic", "DRG"),
        _n("contra_phe", "DRG"),
        _n("G1", "GEN"),
        _n("G2", "GEN"),
        *[_n(f"P{i}", "PHE", name=f"specific {i}") for i in range(1, 5)],
        _n("PG1", "PHE", name="Nausea"),
        _n("PG2", "PHE", name="Headache"),
        _n("PG3", "PHE", name="Dizziness"),
        _n("PN", "PHE", name="Parkinsonism"),
    ]
    edges = [
        _e("levo", "D1", "DRG-DIS", "INDICATION", highest_clinical_trial_phase=4.0),
        _e("levo", "D2", "DRG-DIS", "INDICATION", highest_clinical_trial_phase=2.0),
        _e("halo", "D1", "DRG-DIS", "CONTRAINDICATION"),
        _e("silent", "D1", "DRG-DIS", "INDICATION", relation_conflict=True,
           relation_assertions=[{"relation": "INDICATION"}, {"relation": "CONTRAINDICATION"}]),
        _e("both", "D1", "DRG-DIS", "INDICATION", highest_clinical_trial_phase=3.0),
        _e("both", "D1", "DRG-DIS", "CONTRAINDICATION"),
        _e("rofe", "D1", "DRG-DIS", "OFF_LABEL_USE"),  # no phase -> ignored, must not count as benefit
        # targets: levo & rofe & bbw_noshare... share G1 only for levo/rofe/plain_share
        _e("levo", "G1", "DRG-GEN", "AGONIST"),
        _e("rofe", "G1", "DRG-GEN", "INHIBITOR"),
        _e("rofe", "G1", "DRG-GEN", "ENZYME"),  # same gene, also metabolised: the INHIBITOR edge still counts
        # DEC-014: pk_only reaches G1 only as a metabolising enzyme target; levo2 reaches G2 only as a transporter
        _e("pk_only", "G1", "DRG-GEN", "ENZYME"),
        _e("levo2", "D1", "DRG-DIS", "INDICATION", highest_clinical_trial_phase=3.0),
        _e("levo2", "G2", "DRG-GEN", "TRANSPORTER"),
        _e("plain_share", "G1", "DRG-GEN", "INHIBITOR"),
        _e("bbw_noshare", "G2", "DRG-GEN", "INHIBITOR"),
        _e("D1", "G1", "DIS-GEN", "ASSOCIATED_WITH", evidence_score=0.9),
        _e("D1", "G2", "DIS-GEN", "ASSOCIATED_WITH", evidence_score=0.9),
        # disease phenotype profile of D1: 4 specific + 3 generic
        *[_e("D1", f"P{i}", "DIS-PHE", "PHENOTYPE_PRESENT", qualifier_not=False) for i in range(1, 5)],
        *[_e("D1", g, "DIS-PHE", "PHENOTYPE_PRESENT", qualifier_not=False) for g in ("PG1", "PG2", "PG3")],
        # metoc shares 3/4 specific -> Tier 3 overlap
        *[_e("metoc", f"P{i}", "DRG-PHE", "ASSOCIATED_WITH") for i in (1, 2, 3)],
        # generic only: shares 3 generic phenotypes -> must NOT qualify
        *[_e("generic", g, "DRG-PHE", "ASSOCIATED_WITH") for g in ("PG1", "PG2", "PG3")],
        # direct name match via synonym "parkinsonism"
        _e("direct", "PN", "DRG-PHE", "ASSOCIATED_WITH"),
        # only contraindication-phenotype overlap -> tagged
        *[_e("contra_phe", f"P{i}", "DRG-PHE", "CONTRAINDICATION") for i in (2, 3, 4)],
        # therapeutic DRG-PHE must never count
        *[_e("plain_share", f"P{i}", "DRG-PHE", "INDICATION") for i in (1, 2, 3)],
    ]
    return pl.DataFrame(nodes), pl.DataFrame(edges)


class TestBuildSets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nodes, edges = fixture()
        cls.sets, cls.stats = build_sets(nodes, edges, min_shared_targets=1)
        cls.row = {
            (r["disease_id"], r["drug_id"]): r for r in cls.sets.iter_rows(named=True)
        }

    def test_benefit_and_tier1(self):
        self.assertEqual(self.row[("D1", "levo")]["label"], "benefit")
        self.assertEqual(self.row[("D1", "levo")]["phase"], 4.0)
        self.assertEqual((self.row[("D1", "halo")]["label"], self.row[("D1", "halo")]["tier"]), ("harm", 1))

    def test_conflicts_removed_from_both(self):
        self.assertNotIn(("D1", "silent"), self.row)  # relation_conflict edge
        self.assertNotIn(("D1", "both"), self.row)  # INDICATION + CONTRAINDICATION edges
        self.assertEqual(self.stats["conflicts_removed_total_pairs"], 2)
        self.assertEqual(self.stats["conflicts_cross_set_pairs"], 1)

    def test_off_label_without_phase_not_benefit(self):
        self.assertNotEqual(self.row.get(("D1", "rofe"), {}).get("label"), "benefit")

    def test_tier2_needs_flag_and_shared_target(self):
        r = self.row[("D1", "rofe")]
        self.assertEqual(r["tier"], 2)
        self.assertIn("DRG:has_been_withdrawn", r["source_fields"])
        self.assertIn("shared_targets=1", r["source_fields"])
        self.assertNotIn(("D1", "bbw_noshare"), self.row)  # flagged but G2 is not a benefit-drug target
        self.assertNotIn(("D1", "plain_share"), {k for k, v in self.row.items() if v["tier"] == 2})

    def test_tier2_min_shared_targets_filter(self):
        nodes, edges = fixture()
        strict, stats = build_sets(nodes, edges, min_shared_targets=2)  # rofe shares only 1 gene
        self.assertNotIn(("D1", "rofe"), {(r["disease_id"], r["drug_id"]) for r in strict.iter_rows(named=True)})
        self.assertEqual(stats["tier2_pairs_before_target_filter"], 1)
        self.assertEqual(json.loads(stats["tier2_shared_targets_histogram"]), {"1": 1})

    def test_tier2_ignores_metabolism_and_transport_genes(self):
        # DEC-014: ENZYME / TRANSPORTER / CARRIER links never connect a flagged drug to a benefit drug
        self.assertNotIn(("D1", "pk_only"), self.row)  # flagged drug holds G1 only as ENZYME
        self.assertNotIn(("D1", "bbw_noshare"), self.row)  # benefit drug levo2 holds G2 only as TRANSPORTER
        self.assertEqual(self.row[("D1", "rofe")]["tier"], 2)  # G1 is INHIBITOR as well as ENZYME: counts, once
        self.assertIn("shared_targets=1", self.row[("D1", "rofe")]["source_fields"])
        self.assertTrue(self.stats["tier2_pharmacological_only"])

    def test_tier2_legacy_mode_counts_every_drg_gen_edge(self):
        nodes, edges = fixture()
        legacy, stats = build_sets(nodes, edges, min_shared_targets=1, tier2_pharmacological_only=False)
        t2 = {r["drug_id"] for r in legacy.iter_rows(named=True) if r["tier"] == 2}
        self.assertEqual(t2, {"rofe", "pk_only", "bbw_noshare"})
        self.assertFalse(stats["tier2_pharmacological_only"])
        self.assertEqual(stats["tier2_pairs_dropped_by_pharmacological_rule"], 0)

    def test_stats_report_pairs_dropped_by_pharmacological_rule(self):
        self.assertEqual(self.stats["tier2_pairs_if_all_gene_edges_counted"], 3)
        self.assertEqual(self.stats["tier2_pairs_dropped_by_pharmacological_rule"], 2)
        self.assertEqual(self.stats["tier2_pairs"], 1)

    def test_tier3_overlap_direct_and_generic_exclusion(self):
        self.assertEqual(self.row[("D1", "metoc")]["tier"], 3)
        self.assertIn("overlap=3/4", self.row[("D1", "metoc")]["source_fields"])
        self.assertIn("direct_name_match", self.row[("D1", "direct")]["source_fields"])
        self.assertNotIn(("D1", "generic"), self.row)

    def test_tier3_contraindication_phenotype_is_tagged(self):
        self.assertIn("tier3_phe_contraindication", self.row[("D1", "contra_phe")]["source_fields"])

    def test_therapeutic_drg_phe_never_counts(self):
        self.assertNotIn(("D1", "plain_share"), self.row)

    def test_no_tier2_3_for_disease_without_benefit(self):
        self.assertFalse(any(k[0] == "D3" for k in self.row))

    def test_unique_pairs_and_deterministic(self):
        self.assertEqual(self.sets.select("disease_id", "drug_id").is_duplicated().sum(), 0)
        nodes, edges = fixture()
        again, _ = build_sets(nodes, edges, min_shared_targets=1)
        self.assertTrue(self.sets.equals(again))

    def test_matches_scalar_taxonomy_rules(self):
        # Vectorised Tier 2 / Tier 3 logic must agree with the reference helpers.
        ok, _ = qualifies_tier2_safety_flag({"has_been_withdrawn": True}, {"G1"}, {"G1"}, {"G1", "G2"})
        self.assertTrue(ok)
        ok, _ = qualifies_tier2_safety_flag({"black_box_warning": True}, {"G2"}, {"G1"}, {"G1", "G2"})
        self.assertFalse(ok)
        ok, d = qualifies_tier3_phenocopy({"P1", "P2", "P3"}, {"P1", "P2", "P3", "P4"})
        self.assertTrue(ok)
        self.assertEqual(d["shared_specific_phenotypes"], 3)

    def test_wrong_edge_direction_is_rejected(self):
        nodes, edges = fixture()
        flipped = edges.with_columns(
            pl.when(pl.col("label") == "DRG-DIS").then(pl.col("to")).otherwise(pl.col("from")).alias("from"),
            pl.when(pl.col("label") == "DRG-DIS").then(pl.col("from")).otherwise(pl.col("to")).alias("to"),
        )
        with self.assertRaises(ValueError):
            build_sets(nodes, flipped)


if __name__ == "__main__":
    unittest.main()
