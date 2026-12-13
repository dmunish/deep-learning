"""Executable benefit/harm taxonomy rules for OptimusKG v3.2 (M1b).

Provides pure-Python classification helpers consumed by M4b set construction
(`harm_benefit_sets.parquet`) and tested deterministically in
`src/test/test_taxonomy.py`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, Mapping

# `DRG-GEN` relations that describe metabolism or transport of the drug, not an action of the drug on
# the gene (CYP3A4, UGTs, liver transporters, carrier proteins). `DEC-014`: these never count as the
# "pharmacological target" that links a Tier 2 drug to a disease's benefit drugs, nor as a matched-pair
# shared target.
PK_RELATIONS: tuple[str, ...] = ("ENZYME", "TRANSPORTER", "CARRIER")

# Non-specific symptoms excluded from Tier 3 phenocopy matching.
DEFAULT_GENERIC_PHENOTYPES: frozenset[str] = frozenset(
    {
        "nausea",
        "vomiting",
        "diarrhea",
        "diarrhoea",
        "constipation",
        "abdominal pain",
        "dyspepsia",
        "dry mouth",
        "decreased appetite",
        "anorexia",
        "flatulence",
        "fatigue",
        "asthenia",
        "malaise",
        "pyrexia",
        "fever",
        "chills",
        "pain",
        "edema",
        "oedema",
        "peripheral edema",
        "weight increased",
        "weight decreased",
        "weakness",
        "headache",
        "dizziness",
        "vertigo",
        "insomnia",
        "somnolence",
        "lethargy",
        "sedation",
        "rash",
        "pruritus",
        "erythema",
        "urticaria",
        "hyperhidrosis",
        "sweating",
        "cough",
        "dyspnea",
        "dyspnoea",
        "nasopharyngitis",
        "back pain",
        "arthralgia",
        "myalgia",
        "injection site reaction",
    }
)

# Tier precedence: lower number = stronger clinical evidence (1 > 2 > 3).
HARM_TIER_PRIORITY: dict[int, int] = {1: 1, 2: 2, 3: 3}

# Only non-therapeutic DRG-PHE relations are eligible for Tier 3 phenocopy checks.
DEFAULT_TIER3_DRG_PHE_RELATIONS: frozenset[str] = frozenset({"ASSOCIATED_WITH"})


@dataclass(frozen=True)
class DrgDisClassification:
    """Result of classifying a single DRG-DIS edge."""

    label: str | None  # "benefit", "harm", "conflict", or None (ignored)
    tier: int | None  # 0 for benefit, 1 for Tier 1 harm, None otherwise
    source_field: str
    phase: float | None = None


def parse_properties(raw_props: str | Mapping | None) -> dict:
    """Parse an OptimusKG JSON properties payload safely."""
    if raw_props is None:
        return {}
    if isinstance(raw_props, Mapping):
        return dict(raw_props)
    if isinstance(raw_props, str):
        text = raw_props.strip()
        if not text:
            return {}
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    raise TypeError(f"Unsupported properties type: {type(raw_props)!r}")


def normalize_name(name: str | None) -> str:
    """Lowercase and collapse non-alphanumerics for conservative exact-name matching."""
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()


def normalize_phenotype_name(name: str) -> str:
    """Normalize a phenotype or disease term for matching and exclusion filtering."""
    return normalize_name(name)


def is_generic_phenotype(
    phenotype_name: str,
    generic_terms: Iterable[str] = DEFAULT_GENERIC_PHENOTYPES,
) -> bool:
    """Return True if a phenotype name is in the generic exclusion list."""
    norm = normalize_phenotype_name(phenotype_name)
    if not norm:
        return True
    normalized_set = (
        generic_terms
        if generic_terms is DEFAULT_GENERIC_PHENOTYPES
        else {normalize_phenotype_name(t) for t in generic_terms}
    )
    return norm in normalized_set


def filter_specific_phenotypes(
    phenotypes: Mapping[str, str],
    generic_terms: Iterable[str] = DEFAULT_GENERIC_PHENOTYPES,
) -> set[str]:
    """Filter a mapping `{phe_id: phe_name}` down to non-generic phenotype IDs."""
    return {
        phe_id
        for phe_id, phe_name in phenotypes.items()
        if not is_generic_phenotype(phe_name, generic_terms=generic_terms)
    }


def has_indication_contraindication_conflict(props: Mapping) -> bool:
    """Detect silent INDICATION+CONTRAINDICATION conflicts inside edge properties.

    In OptimusKG v3.2, 339 DRG-DIS rows have `relation == "INDICATION"` while
    `properties.relation_conflict == True` and `relation_assertions` contains
    both INDICATION and CONTRAINDICATION.
    """
    if not props.get("relation_conflict"):
        return False
    assertions = {
        str(item.get("relation", "")).upper()
        for item in props.get("relation_assertions", [])
        if isinstance(item, Mapping)
    }
    return {"INDICATION", "CONTRAINDICATION"}.issubset(assertions)


def classify_drg_dis_edge(
    relation: str,
    raw_props: str | Mapping | None = None,
    *,
    include_off_label_min_phase: float | None = 3.0,
    min_indication_phase: float | None = None,
) -> DrgDisClassification:
    """Classify a DRG-DIS edge into benefit (tier 0), Tier 1 harm, conflict, or ignore."""
    props = parse_properties(raw_props)
    rel = relation.strip().upper()
    raw_phase = props.get("highest_clinical_trial_phase")
    phase = float(raw_phase) if raw_phase is not None else None

    if has_indication_contraindication_conflict(props):
        return DrgDisClassification(
            label="conflict",
            tier=None,
            source_field="DRG-DIS:relation_conflict(INDICATION+CONTRAINDICATION)",
            phase=phase,
        )

    if rel == "CONTRAINDICATION":
        return DrgDisClassification(
            label="harm",
            tier=1,
            source_field="DRG-DIS:CONTRAINDICATION",
            phase=phase,
        )

    if rel == "INDICATION":
        if min_indication_phase is not None and (phase is None or phase < min_indication_phase):
            return DrgDisClassification(
                label=None,
                tier=None,
                source_field=f"DRG-DIS:INDICATION(filtered_phase={phase})",
                phase=phase,
            )
        return DrgDisClassification(
            label="benefit",
            tier=0,
            source_field=f"DRG-DIS:INDICATION(phase={phase})",
            phase=phase,
        )

    if rel == "OFF_LABEL_USE":
        # All 827 OFF_LABEL_USE edges in OptimusKG v3.2 have phase=None, so they
        # are excluded when include_off_label_min_phase is set (default 3.0).
        if include_off_label_min_phase is None or (
            phase is not None and phase >= include_off_label_min_phase
        ):
            return DrgDisClassification(
                label="benefit",
                tier=0,
                source_field=f"DRG-DIS:OFF_LABEL_USE(phase={phase})",
                phase=phase,
            )
        return DrgDisClassification(
            label=None,
            tier=None,
            source_field=f"DRG-DIS:OFF_LABEL_USE(excluded_phase={phase})",
            phase=phase,
        )

    return DrgDisClassification(
        label=None,
        tier=None,
        source_field=f"DRG-DIS:{rel}(ignored)",
        phase=phase,
    )


def qualifies_tier2_safety_flag(
    drug_props: str | Mapping | None,
    drug_targets: Iterable[str],
    disease_benefit_targets: Iterable[str],
    disease_associated_genes: Iterable[str],
) -> tuple[bool, list[str]]:
    """Return (True, reasons) if a drug qualifies for Tier 2 for a disease.

    Requires black_box_warning or has_been_withdrawn on the drug node AND at
    least one shared pharmacological target gene linking the drug, a benefit
    drug for the disease, and the disease's associated genes. The caller passes
    only pharmacological targets (genes whose `DRG-GEN` relation is not one of
    `PK_RELATIONS`, `DEC-014`); this helper does not see relation types.
    """
    props = parse_properties(drug_props)
    flags: list[str] = []
    if props.get("has_been_withdrawn") is True:
        flags.append("DRG:has_been_withdrawn")
    if props.get("black_box_warning") is True:
        flags.append("DRG:black_box_warning")
    if not flags:
        return False, []

    shared = set(drug_targets) & set(disease_benefit_targets) & set(disease_associated_genes)
    if not shared:
        return False, []

    return True, flags + [f"shared_targets={len(shared)}"]


def qualifies_tier3_phenocopy(
    drug_specific_phes: set[str],
    disease_specific_phes: set[str],
    *,
    direct_name_match: bool = False,
    min_shared_phenotypes: int = 3,
    min_disease_overlap: float = 0.30,
) -> tuple[bool, dict[str, float | int | bool]]:
    """Evaluate Tier 3 phenocopy harm on pre-filtered specific phenotype IDs."""
    overlap = drug_specific_phes & disease_specific_phes
    n_shared = len(overlap)
    n_dis = len(disease_specific_phes)
    dis_frac = (n_shared / n_dis) if n_dis > 0 else 0.0

    passed = direct_name_match or (
        n_shared >= min_shared_phenotypes and dis_frac >= min_disease_overlap
    )
    details: dict[str, float | int | bool] = {
        "direct_name_match": direct_name_match,
        "shared_specific_phenotypes": n_shared,
        "disease_specific_phenotypes": n_dis,
        "disease_overlap_fraction": round(dis_frac, 4),
    }
    return passed, details


def resolve_pair_conflicts(
    benefit_pairs: set[tuple[str, str]],
    harm_tier_by_pair: Mapping[tuple[str, str], tuple[int, str]],
    explicit_conflict_pairs: set[tuple[str, str]] | None = None,
) -> tuple[set[tuple[str, str]], dict[tuple[str, str], tuple[int, str]], set[tuple[str, str]]]:
    """Remove any (disease_id, drug_id) appearing in both benefit and harm sets.

    Returns (clean_benefit, clean_harm_by_pair, removed_conflicts).
    """
    conflicts = set(explicit_conflict_pairs or set())
    conflicts |= benefit_pairs & set(harm_tier_by_pair.keys())

    clean_benefit = benefit_pairs - conflicts
    clean_harm = {pair: val for pair, val in harm_tier_by_pair.items() if pair not in conflicts}
    return clean_benefit, clean_harm, conflicts
