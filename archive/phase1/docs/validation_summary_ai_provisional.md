# Provisional validation summary (AI-assisted, not a clinician review)

> **Read this first.** Every verdict behind this summary was written by Claude from general pharmacology knowledge. For Tier 2 the shared genes were also checked against the knowledge graph. **Nothing was checked against drug labels and no clinician (Person A) has reviewed it.** It exists so A can confirm or overturn verdicts quickly. Do **not** quote it as clinical validation, and do not rename it to `docs/validation_summary.md` unless A has reviewed the sheet or the report says openly that the validation is AI-assisted.
>
> **Sample caveat.** The Drive copy of `validation_sample_for_A.csv` was not on this machine. The sheet was **regenerated** from `data/harm_benefit_sets.parquet` with the `B/03` notebook's sampling code (seed 42, 120 rows: 50 Tier 3, 20 Tier 1, 20 benefit, 30 Tier 2). The pool sizes match the real run (Tier 2: 18,951 / 9,676 / 12,886 pairs), but the sampled rows may differ from A's Drive sheet. If A reviews the Drive sheet, align by `(disease_id, drug_id)`.
>
> Files: `docs/validation_sheet_ai_provisional.csv` (120 rows), `docs/matched_pairs_review_ai_provisional.csv` (30 rows). Totals below come from `python -m src.data.review_summary` (C's tool). Samples are small, so read the 95% intervals (Wilson), not the point estimates.

## 1. `M4c` precision by group

Rubric used: **benefit** = the drug is approved, guideline-used or under credible clinical study for the disease; **Tier 1** = the drug has a documented contraindication, warning or well-known harm for the disease; **Tier 2** = the flagged drug sits on a pharmacological target that is mechanistically relevant to the disease's valid treatments (the point of Tier 2, see `docs/harm_taxonomy.md`); **Tier 3** = the drug causes or worsens the disease-like phenotype. *Ambiguous* means plausible but weak, generic, or a caution rather than a contraindication.

| Group | n | Correct | Wrong | Ambiguous | Precision (excl. ambiguous) | 95% CI | Strict (ambiguous counts as not correct) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Benefit (`INDICATION`) | 20 | 13 | 1 | 6 | 93% | 69-99% | 65% |
| Tier 1 (`CONTRAINDICATION`) | 20 | 9 | 2 | 9 | 82% | 52-95% | 45% |
| Tier 2 (safety flag), all | 30 | 15 | 8 | 7 | 65% | 45-81% | 50% |
| Tier 3 (phenotype overlap), all | 50 | 18 | 20 | 12 | 47% | 32-63% | 36% |

Tier 2 by number of shared genes (the `DEC-009` question):

| Group | n | Correct | Wrong | Ambiguous | Precision (excl. ambiguous) | 95% CI | Strict (ambiguous counts as not correct) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier 2, shared genes 2 | 10 | 6 | 2 | 2 | 75% | 41-93% | 60% |
| Tier 2, shared genes 3-4 | 10 | 2 | 6 | 2 | 25% | 7-59% | 20% |
| Tier 2, shared genes 5+ | 10 | 7 | 0 | 3 | 100% | 65-100% | 70% |

Tier 3 split by how the pair was found:

| Group | n | Correct | Wrong | Ambiguous | Precision (excl. ambiguous) | 95% CI | Strict (ambiguous counts as not correct) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier 3 via a contraindicated phenotype (`tier3_phe_contraindication`) | 30 | 16 | 5 | 9 | 76% | 55-89% | 53% |
| Tier 3 via a drug-phenotype association (`direct_name_match`) | 20 | 2 | 15 | 3 | 12% | 3-34% | 10% |

## 2. What the review found

1. **Tier 2 contains pairs whose only "shared targets" are metabolism and transport genes** (CYP3A4, UGTs, liver transporters). `docs/harm_taxonomy.md` asks for a shared *pharmacological* target, but `build_sets.tier2_candidates` counts every `DRG-GEN` edge. In the sample, 6 of 30 pairs had no pharmacological shared gene at all; 5 were judged wrong and 1 ambiguous. On the full set (`results/tier2_target_audit.json`): **4,107 of 41,513 Tier 2 pairs (9.9%) have no shared pharmacological gene**; per stratum 12.7% (2 genes), 14.9% (3-4), 2.0% (5+).
2. **A higher shared-gene cutoff does not clearly buy precision.** Precision was 75% / 25% / 100% for 2 / 3-4 / 5+ genes, with only 8, 8 and 7 decided pairs, so the intervals overlap almost completely. Raising the cutoff to 3 would cut Tier 2 from 41,513 to 22,562 pairs on weak evidence. The metabolism-only links explain 3 of the 6 wrong pairs in the 3-4 stratum and 2 of 2 in the 2-gene stratum. With those 6 pairs removed, precision becomes 100% / 40% / 100% (6, 5 and 7 decided pairs), still too few to pick a cutoff from. The tool's own rule (lowest cutoff with at least 70%) picks **2**.
3. **Tier 1 is "documented contraindication or caution", not "proven harm".** Nine of 20 pairs were ambiguous because the recorded contraindication is a label caution or a class effect (for example a hepatitis B flare warning, anticholinergic cautions). Only 2 were plainly wrong. This is a definition point for the paper, not a data error.
4. **Benefit labels include early trial indications.** One wrong pair (an antibiotic listed for chronic kidney disease, probably a dosing study) and 6 ambiguous pairs (generic diseases, negative trials).
5. **Tier 3 is below the 60% line** (76% for the contraindicated-phenotype type, but only 12% for the association type, where most pairs are drugs that *treat* the condition). Every one of the 4 hyperuricemia pairs was wrong. Tier 3 stays appendix-only (already the plan, and it has only 11 eligible test diseases).

## 3. `DEC-006` matched-pair review (30 pairs)

| Group | n | OK | Bad | Unsure | Precision (excl. ambiguous) | 95% CI | Strict (ambiguous counts as not correct) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Matched pairs, all | 30 | 11 | 6 | 13 | 65% | 41-83% | 37% |
| Matched pairs, `degree` level | 15 | 8 | 2 | 5 | 80% | 49-94% | 53% |
| Matched pairs, `target` level | 15 | 3 | 4 | 8 | 43% | 16-75% | 20% |

* The rule itself (degree as the hard limit, shared target preferred) held up. **The weakness is label quality, not the matching:** the 6 bad pairs are 5 doubtful *benefit* labels (tamoxifen for hypertension, rosuvastatin for hereditary angioedema, paclitaxel for ocular hypertension, memantine for sickle cell anemia, dexamethasone for alcohol dependence) and 1 pair whose two drugs are the same molecule in two ID forms (prednisolone phosphate vs prednisolone).
* **Target-level pairs scored worse than degree-level ones** (3 ok of 15 against 8 of 15). Four of the 15 share only `NR1I2` (PXR), a receptor that switches on drug-metabolising enzymes, so it behaves like the metabolism genes. Across the 358 target-level pairs, 28 (7.8%) share nothing but `NR1I2`.
* 185 of 1,556 matched pairs (11.9%) have the benefit and harm drug in the same structure cluster (mostly corticosteroid forms). They are the hardest cases for a model and are kept, but should be reported as a subset.
* Phase of the benefit trial does not separate good from bad pairs (bad pairs were phase 0.5 to 3), so a phase filter would not help.

## 4. `M10` `KG-Signed` leakage check (the check assigned to A)

`src/data/check_phenotype_path_leak.py` counts how often the LLM context can show `drug --[CONTRAINDICATION]--> phenotype <--[PHENOTYPE_PRESENT]-- disease` (path type 2 in `serialize.py`), on the `test` split and `train_subgraph/` (`results/phenotype_path_leak.json`):

| Pair group | Pairs | With such a path | Phenotype named exactly like the disease |
|---|---:|---:|---:|
| Benefit | 11,013 | 1.0% | 0.0% |
| Tier 1 | 2,495 | 11.5% | 8.3% |
| Tier 2 | 6,484 | 0.9% | 0.0% |
| Tier 3 | 212 | 1.9% | 0.0% |

Tier 1 pairs are **12 times** as likely as benefit pairs to carry such a path. On the matched pairs, the harm drug carries such a path in 254 of 1,556 cases (16.3%; 187 with an exact name match) and the benefit drug in 14 (0.9%). Where the phenotype *is* the disease (osteoporosis and dexamethasone, chorea and desogestrel), the path is the Tier 1 label itself, stored a second time in `DRG-PHE`. `KG-Signed` prints the relation name, so the model can read the answer directly on 11.5% of Tier 1 test pairs and on 16.3% of the matched harm drugs. The same edges are visible to the graph models in `train_subgraph/`, so `typed` and `harm_aware` KGE can use them too.

## 5. `M9` ID audit

C's provisional audit has 8 ambiguous rows. Four are disease subtypes that PrimeKG folds into a parent group (a TxGNN score for the subtype would be the parent's score; document it). Four are drugs whose OptimusKG name is a bare ChEMBL ID but whose DrugBank cross-reference matches exactly (the ID link is sound). `docs/id_map_check.csv` was left blank for A.

## 6. Recommended decisions

| Decision | Recommendation | Evidence |
|---|---|---|
| `DEC-009` Tier 2 cutoff | Keep `min_shared_targets = 2` | Section 1; the tool's 70% rule picks 2; higher cutoffs show no clear gain at this sample size |
| `DEC-014` (proposed) Tier 2 counts pharmacological targets only | Count only non-`ENZYME`/`TRANSPORTER`/`CARRIER` relations on both sides; re-run `M4b`, then `M7` pairs | `results/tier2_target_audit.json`: removes 6,230 pairs (15.0%) that have no pharmacological link |
| `DEC-015` (proposed) phenotype-path leak | Decide how to treat `DRG-PHE:CONTRAINDICATION` edges on held-out drugs (options in `docs/decisions.md`) | Section 4 |
| `DEC-006` | Keep the rule; report the `target` and `degree` subsets separately; optionally treat `NR1I2` as a metabolism gene | Section 3 |
| Tier 3 | Stay appendix-only; if reported, use only the contraindicated-phenotype type | Section 1 |

## 7. How A confirms this

1. Open `docs/validation_sheet_ai_provisional.csv`. For each row, keep or change `verdict` (`correct` / `wrong` / `ambiguous`), and replace `source` with where you checked (label, DailyMed, a trial page).
2. Save the result as `docs/validation_sheet.csv` and run `python -m src.data.review_summary --m4c-csv docs/validation_sheet.csv --out-md docs/validation_summary.md`.
3. Do the same for `docs/matched_pairs_review_ai_provisional.csv` (`ok` / `bad` / `unsure`) with `--m7-csv`.

## 8. After `DEC-014`: what changed in the frozen sets v1 (2026-12-13)

Sections 1 to 6 describe the **first run** of `M4b` (every `DRG-GEN` edge counted). B then applied `DEC-014` and froze sets v1; the counts in Section 4 for Tier 2 are on the new sets (the leak check was re-run, Tier 1 and benefit are unchanged).

* Tier 2 went from 41,513 to **35,283** pairs: 4,107 pairs had no pharmacological shared gene and 2,123 had exactly one, which no longer meets `min_shared_targets = 2`. Five pairs that were Tier 2 and Tier 3 are now Tier 3 only (Tier 3: 936). Tier 0 and Tier 1 rows are byte-identical; the splits keep the same fingerprint; the Tier 1 matched pairs are identical.
* **7 of the 30 sampled Tier 2 pairs are no longer in sets v1** (5 wrong, 1 correct, 1 ambiguous). A reviewing the Drive sheet can skip them; rows are matched by `disease_id` and `drug_id`. The 23 that remain have, in this AI draft, **14 correct / 3 wrong / 6 ambiguous: 82% precision excluding ambiguous (14 of 17; 95% interval 59-94%), 61% strict**.
* By shared-gene count (the sample stratum equals the new count for all 23): 2 genes 6 of 6 decided, 3-4 genes 1 of 4, 5+ genes 7 of 7. The 3-4 group is small (4 decided pairs) and its 3 wrong pairs are links with no clinical rationale (haloperidol and spinal cord cancer, dronedarone and autism, quinidine and polio), which `DEC-014` does not remove. The 70% rule still picks `2`, so `DEC-009` is kept at 2. This is a limit of Tier 2 to state in the paper: a generic disease-gene association can link a flagged drug to a disease with no mechanistic story.
* Evidence files: `results/tier2_target_audit.json` (before), `results/tier2_target_audit_post_dec014.json` (after: 0 pairs without a pharmacological gene), `results/set_stats.csv`, `results/gate2_manifest.json`.

## 9. After the `DEC-015` mask (2026-12-13)

`src/models/llm/serialize.py` now drops a `drug -> phenotype <- disease` path when the phenotype has the same normalized name as the queried disease (`mask_exact_name_phenotype`, on by default; `--no-mask-exact-name` turns it off). The rule looks only at names, never at the pair's label, and applies to every relation and every regime. Related phenotypes are kept.

| Pair group | Path before the mask | Path after the mask | Signed contexts changed |
|---|---:|---:|---:|
| Benefit | 1.0% | 1.0% | 1 of 11,013 |
| Tier 1 | 11.5% | 4.6% | 206 of 2,495 |
| Tier 2 | 0.9% | 0.9% | 1 of 6,484 |
| Tier 3 | 1.9% | 1.9% | 0 of 212 |

The Tier 1 to benefit ratio falls from **12.1x** to **4.8x**. On the matched pairs the harm drug keeps a path in 87 of 1,556 cases (was 254) and the benefit drug in 14. The mask empties 5 Tier 1 contexts. The serializer and the leak checker agree on all 20,204 test pairs (`results/dec015_mask_effect.json`).

What is left is a **real asymmetry, not a bug**: a drug contraindicated for "Parkinsonism" and a disease that shows Parkinsonism is genuine clinical evidence, and it is also correlated with the label. A should judge whether those related-phenotype paths are acceptable context for `KG-Signed`, and the paper should report Tier 1 with and without the pairs that still have such a path. Tier 2 stays circular for `KG-Signed` because the withdrawn and black-box flags it prints are the Tier 2 definition; this is not fixed by the mask.

## 10. Literature pass (2026-12-13)

`docs/literature_evidence_ai_provisional.csv` and `.md` attach sources (openFDA labels, PubMed, ChEMBL, OLS4, PubChem) to the rows above. They are AI-generated evidence for A to review, not A's validation. Of 158 rows, 7 Tier 2 rows are no longer in sets v1; of the other 151, 129 are supported or partly supported, 3 are contradicted and 19 have no usable source.

Three things change how the numbers above should be read:

1. **Tier 2 precision of 82% is plausibility under the Tier 2 rubric, not proof of disease-specific harm.** The literature pass verified the safety flag for 21 of the 23 surviving Tier 2 pairs, but found disease-specific harm evidence for only 2 (promethazine and asthma, from the label; flunitrazepam and delirium, class-level). Describe Tier 2 as "safety-flagged drug that shares pharmacological targets with a benefit drug", not as contraindication.
2. **The three wrong Tier 2 pairs are gene-overlap artefacts.** Haloperidol and spinal cord cancer, dronedarone and autism, quinidine and poliomyelitis: no source links the drug to the disease, and each "benefit" drug they share targets with is supportive care or a gene-association edge. Treat them as label errors or keep them as a proximity stress test; that is A's and B's call.
3. **Two Tier 1 edges contradict the draft.** No single-ingredient label for metformin lists pancreatitis, and none for ipratropium lists hyperthyroidism; both warnings appear only on combination labels (sitagliptin and metformin; ipratropium and albuterol). Both KG edges have `DRUG_CENTRAL` as their only source (checked in `drug_centric_subgraph`). Whether DrugCentral attributes combination-label text to each ingredient is not checked, so this stays a hypothesis.
