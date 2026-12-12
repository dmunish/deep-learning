# Architecture & Design Decisions Log

Record every non-trivial threshold, schema adjustment, or fallback decision here before implementing downstream code.

| Date | ID | Decision | Rationale | Owner | Status |
|---|---|---|---|---|---|
| 2026-12-09 | DEC-001 | Use OptimusKG v3.2 LCC (`191,737` nodes, `21,833,630` edges) | Preserves 100% of `DRG-DIS`, `DIS-PHE`, `DRG-GEN`, and `DIS-GEN`; dropped edges are isolated OnSIDES islands | B | Adopted (`M1a`) |
| 2026-12-09 | DEC-002 | Subgraph `DIS-GEN` cutoff `evidence_score >= 0.30` | Yields `2,881,436` edges (`95,896` nodes), inside the 1.5M–3M target window | B | Adopted (`M4a`) |
| 2026-12-10 | DEC-003 | Omit unmapped/isolated `(disease, drug)` pairs in JSONL predictions instead of scoring `0.0` | Allows `evaluate_predictions()` to separate coverage from ranking quality | C | Adopted (`M3`) |
| TBD | DEC-004 | Tier 3 definition under v3.2 (disconnected OnSIDES `ADVERSE_DRUG_REACTION`) | Needed because LCC has 0 `ADVERSE_DRUG_REACTION` edges | A & B | Pending (`M1b`) |
| TBD | DEC-005 | `OFF_LABEL_USE` & `INDICATION` phase filtering + `339` `relation_conflict` handling | All 827 `OFF_LABEL_USE` edges have `phase=null`; 339 `INDICATION` edges have silent conflicts | A & B | Pending (`M1b`) |
| TBD | DEC-006 | Matched-pair grouping attribute (`has_atc = 0` in v3.2) | External WHO ATC mapping vs. primary-target/scaffold fallback | A & B | Pending (`M7` prep) |
| 2026-12-12 | DEC-007 | M4b: Tier 2/3 are computed only for diseases with >=1 clean benefit drug; pairs in the benefit set, Tier 1, or removed as conflicts never re-enter as Tier 2/3 | Eval needs benefit drugs anyway; keeps tier precedence 1>2>3 and conflict removal consistent | B | Adopted (`M4b`) |
| 2026-12-12 | DEC-008 | M4b Tier 3: `DRG-PHE` `CONTRAINDICATION` phenotypes are included but tagged `tier3_phe_contraindication` in `source_fields` (drop with `--no-phe-contra`); direct match uses disease name + exact synonyms only (no xref match); overlap rule = >=3 shared specific phenotypes AND >=30% of disease profile | Follows `harm_taxonomy.md` Tier 3 rule; A can re-tune thresholds in `M4c` | B | Adopted, pending A's `M4c` precision |
| 2026-12-12 | DEC-009 | M4b Tier 2 additionally requires >= `min_shared_targets` (default 2, pending histogram review) shared target genes. Run 1 with 1 gave 87,395 Tier 2 pairs (88% of harm), too loose | Keeps Tier 2 a meaningful "same target neighbourhood" signal; final cutoff to be chosen from the shared-target histogram and A's M4c precision | B | Pending final value (`M4b`) |
