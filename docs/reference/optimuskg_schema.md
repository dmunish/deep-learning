# OptimusKG v3.2 Schema Notes (M1a)

## Base Table Columns
- **nodes** (`largest_connected_component_nodes.parquet`, 191,737 rows): `id` (str), `label` (str), `properties` (JSON str)
- **edges** (`largest_connected_component_edges.parquet`, 21,833,630 rows): `from` (str), `to` (str), `label` (str), `relation` (str), `undirected` (bool), `properties` (JSON str)
- **LCC vs Full check:** LCC drops 893 `DRG`, 164 `PHE`, 13 `DIS`, and 6 `EXP` nodes, preserving 100% of `DRG-DIS`, `DIS-PHE`, `DRG-GEN`, and `DIS-GEN`.

## Node Property Keys (inside `properties` JSON)
- **DRG** (17,747 nodes): `accession_numbers, alogs, aromatic_carbons, black_box_warning, calculated_log_p, canonical_smiles, cd_formula, cd_id, cd_mol_weight, chemical_abstracts_service_number, description, enhanced_stereo, fda_labels, halogen_count, has_been_withdrawn, hetero_sp2_count, inchi, inchi_key, is_approved, lipinski, maximum_clinical_trial_phase, mol_file_base64, mol_image_base64, mrdef, name, number_of_formulations, o_n, oh_nh, rgb, rotatable_bonds, source_ids, sources, sp2_count, sp3_count, sp_count, status, struct_id, synonyms, tpsa, trade_names, type, unique_ingredient_identifier, year_of_first_approval`
- **DIS** (36,740 nodes): `broad_synonyms, code, concept_ids, concept_names, cui_semantic_type, description, exact_synonyms, name, narrow_synonyms, obsolete_terms, obsolete_xrefs, related_synonyms, snomed_concept_ids, snomed_full_names, sources, therapeutic_areas, umls_cui, xrefs`
- **PHE** (19,177 nodes): `broad_synonyms, code, concept_ids, concept_names, cui_semantic_type, description, exact_synonyms, name, narrow_synonyms, obsolete_terms, obsolete_xrefs, ontology, related_synonyms, snomed_concept_ids, snomed_full_names, sources, type, umls_cui, xrefs`

## Key Findings & Deviations from Project Plan
1. **Eligibility count clears threshold:** **396** diseases have both `INDICATION` and `CONTRAINDICATION` edges (threshold: >=100).
2. **OnSIDES `ADVERSE_DRUG_REACTION` is disconnected in v3.2:** LCC has 0 `ADVERSE_DRUG_REACTION` edges. All 574 `ADVERSE_DRUG_REACTION` edges in the full graph are isolated `RXNORM:* -> meddra:*` components (62 drugs, 164 phenotypes) with 0 overlap with LCC nodes and 0 matching `DIS-PHE` edges. Connected `DRG-PHE` edges in LCC (13,184 total) are `CONTRAINDICATION` (8,278), `ASSOCIATED_WITH` (3,677), `INDICATION` (1,028), and `OFF_LABEL_USE` (201) from `DRUG_CENTRAL` and `OPEN_TARGETS`. Tier 3 in M1b must account for this.
3. **No `atc` field on `DRG`:** `atc` is absent from `DRG` properties (`fda_labels` is an integer count).
4. **All `OFF_LABEL_USE` phases are `null`:** All 827 `DRG-DIS` `OFF_LABEL_USE` edges have `highest_clinical_trial_phase = null`.
5. **Silent source conflicts inside `DRG-DIS`:** 339 `DRG-DIS` rows have `relation = "INDICATION"` while `relation_conflict = true` and `relation_assertions` includes both `INDICATION` and `CONTRAINDICATION`.
6. **`DIS-PHE`:** All 157,144 edges have `relation = "PHENOTYPE_PRESENT"` and `qualifier_not = false`.
