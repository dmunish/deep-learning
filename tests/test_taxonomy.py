"""Unit tests for M1b benefit/harm taxonomy rules (`polarity/core/taxonomy.py`)."""

from __future__ import annotations

import json
import unittest

from polarity.core.taxonomy import (
    classify_drg_dis_edge,
    filter_specific_phenotypes,
    is_generic_phenotype,
    qualifies_tier2_safety_flag,
    qualifies_tier3_phenocopy,
    resolve_pair_conflicts,
)


class TestTaxonomyRules(unittest.TestCase):
    def test_indication_clean_and_silent_conflict(self) -> None:
        clean = classify_drg_dis_edge(
            "INDICATION",
            json.dumps({"highest_clinical_trial_phase": 4.0, "relation_conflict": False}),
        )
        self.assertEqual(clean.label, "benefit")
        self.assertEqual(clean.tier, 0)
        self.assertEqual(clean.phase, 4.0)

        # Silent INDICATION+CONTRAINDICATION conflict discovered in M1a (339 rows).
        silent_conflict = classify_drg_dis_edge(
            "INDICATION",
            json.dumps(
                {
                    "highest_clinical_trial_phase": 3.0,
                    "relation_conflict": True,
                    "relation_assertions": [
                        {"relation": "INDICATION"},
                        {"relation": "CONTRAINDICATION"},
                    ],
                }
            ),
        )
        self.assertEqual(silent_conflict.label, "conflict")
        self.assertIsNone(silent_conflict.tier)

        # INDICATION+OFF_LABEL_USE conflict remains therapeutic.
        benign_conflict = classify_drg_dis_edge(
            "INDICATION",
            json.dumps(
                {
                    "highest_clinical_trial_phase": 2.0,
                    "relation_conflict": True,
                    "relation_assertions": [
                        {"relation": "INDICATION"},
                        {"relation": "OFF_LABEL_USE"},
                    ],
                }
            ),
        )
        self.assertEqual(benign_conflict.label, "benefit")
        self.assertEqual(benign_conflict.tier, 0)

    def test_off_label_null_phase_excluded_by_default(self) -> None:
        res = classify_drg_dis_edge(
            "OFF_LABEL_USE",
            json.dumps({"highest_clinical_trial_phase": None}),
        )
        self.assertIsNone(res.label)
        self.assertIsNone(res.tier)

        res_high = classify_drg_dis_edge(
            "OFF_LABEL_USE",
            json.dumps({"highest_clinical_trial_phase": 3.0}),
        )
        self.assertEqual(res_high.label, "benefit")
        self.assertEqual(res_high.tier, 0)

    def test_contraindication_tier1(self) -> None:
        res = classify_drg_dis_edge("CONTRAINDICATION", "{}")
        self.assertEqual(res.label, "harm")
        self.assertEqual(res.tier, 1)

    def test_tier2_requires_flag_and_shared_target(self) -> None:
        ok, reasons = qualifies_tier2_safety_flag(
            {"black_box_warning": True, "has_been_withdrawn": False},
            drug_targets={"DRD2", "HTR2A"},
            disease_benefit_targets={"DRD2"},
            disease_associated_genes={"DRD2", "SNCA"},
        )
        self.assertTrue(ok)
        self.assertIn("DRG:black_box_warning", reasons)

        # Flag without shared target in disease neighborhood must NOT qualify.
        no_target, _ = qualifies_tier2_safety_flag(
            {"has_been_withdrawn": True},
            drug_targets={"CYP3A4"},
            disease_benefit_targets={"DRD2"},
            disease_associated_genes={"DRD2"},
        )
        self.assertFalse(no_target)

    def test_generic_phenotype_exclusion_and_tier3_overlap(self) -> None:
        self.assertTrue(is_generic_phenotype("Nausea"))
        self.assertTrue(is_generic_phenotype("Peripheral edema!"))
        self.assertFalse(is_generic_phenotype("Parkinsonism"))

        phes = {
            "PHE1": "Nausea",
            "PHE2": "Headache",
            "PHE3": "Bradykinesia",
            "PHE4": "Resting tremor",
            "PHE5": "Postural instability",
        }
        specific = filter_specific_phenotypes(phes)
        self.assertEqual(specific, {"PHE3", "PHE4", "PHE5"})

        passed, info = qualifies_tier3_phenocopy(
            drug_specific_phes={"PHE3", "PHE4", "PHE5", "PHE9"},
            disease_specific_phes=specific,
        )
        self.assertTrue(passed)
        self.assertEqual(info["shared_specific_phenotypes"], 3)
        self.assertEqual(info["disease_overlap_fraction"], 1.0)

        failed, _ = qualifies_tier3_phenocopy(
            drug_specific_phes={"PHE3", "PHE4"},
            disease_specific_phes={"PHE3", "PHE4", "PHE5", "PHE6", "PHE7", "PHE8", "PHE9", "PHE10"},
        )
        self.assertFalse(failed)

        direct, _ = qualifies_tier3_phenocopy(set(), set(), direct_name_match=True)
        self.assertTrue(direct)

    def test_resolve_pair_conflicts_strips_both_sides(self) -> None:
        benefit = {("D1", "R1"), ("D1", "R2")}
        harm = {("D1", "R2"): (1, "DRG-DIS:CONTRAINDICATION"), ("D1", "R3"): (2, "DRG:black_box_warning")}
        explicit = {("D2", "R4")}

        clean_b, clean_h, removed = resolve_pair_conflicts(benefit, harm, explicit)
        self.assertEqual(clean_b, {("D1", "R1")})
        self.assertEqual(clean_h, {("D1", "R3"): (2, "DRG:black_box_warning")})
        self.assertEqual(removed, {("D1", "R2"), ("D2", "R4")})


if __name__ == "__main__":
    unittest.main()
