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
