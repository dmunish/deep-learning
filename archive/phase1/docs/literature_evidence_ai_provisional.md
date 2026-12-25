# Literature support for the AI-provisional validation drafts (AI-generated, for A to review)

> **Read this first.** This file and `docs/literature_evidence_ai_provisional.csv` were produced by an AI agent (Claude) on 2026-12-13. They are **AI-generated literature support for Person A to review**. They are **not A's clinical validation** and must not be quoted as such, and must not be renamed to `docs/validation_sheet.csv`, `docs/validation_summary.md` or `docs/id_map_check.csv`. They attach real, retrievable sources to the AI-provisional verdicts (or show where a draft is doubtful) so that A can confirm or overturn each verdict quickly. Every PMID, openFDA `set_id` and ChEMBL/PubChem/OLS4 id below was returned by an API call during this run; where no source was found the CSV says `no_source_found` and the evidence verdict is `insufficient`.

## 1. Method and sources

Inputs (read-only): `docs/validation_sheet_ai_provisional.csv` (120 rows), `docs/matched_pairs_review_ai_provisional.csv` (30), `docs/id_map_check_provisional.csv` (50, of which the 8 `ambiguous` rows were checked), `data/harm_benefit_sets.parquet` (membership check). Work order was P1 Tier 2 rows still in sets, P2 Tier 1 and benefit, P3 matched pairs, P4 ambiguous id-map rows, P5 Tier 3 (all five levels were completed).

| Source | How it was used |
|---|---|
| openFDA drug labels (`api.fda.gov/drug/label.json`) | Contraindications, boxed warning, warnings/precautions, indications text, searched by generic name. For "no mention" claims only single-ingredient labels were counted (combination products were excluded because their warnings belong to other components). Labels are the current versions, not the versions the KG was built from. |
| PubMed via NCBI E-utilities (esearch, esummary, efetch) | Trials, reviews, guidelines, case reports. No email parameter was sent. Abstracts were read where the CSV makes a claim beyond a title. |
| ChEMBL REST API (EBI) | `withdrawn_flag`, `drug_warning`, `drug_indication` records and molecule identity. Note: ChEMBL/OpenTargets is upstream of the KG, so a ChEMBL indication is *not* independent confirmation of a KG benefit edge; it shows the label is trial-derived. |
| EBI OLS4 (MONDO parents/ancestors), PubChem PUG REST (InChIKey to DrugBank synonym) | Only for the `M9` id-map rows. |
| Repo files (read-only) | Membership of Tier 2 pairs in sets v1; for the 3 known-wrong pairs, the KG benefit drugs sharing the target genes (computed from `data/drug_centric_subgraph` with the same pharmacological-relation rule as `src/data/audit_tier2_targets.py`). |

**What the evidence verdict means.** `supports` = retrieved sources are consistent with the draft verdict; `contradicts` = retrieved sources point to a different verdict; `partly` = one half of the draft claim is sourced and the other half is not (or only class-level / in-vitro evidence exists); `insufficient` = no usable source found (this is *not* evidence against the draft); `dropped_from_sets` = the Tier 2 pair is no longer a Tier 2 row in sets v1, no lookup done. For `wrong` drafts, `supports` means a label/PubMed search found no documented link or found that the drug is a therapy for the disease (so the harm label is not valid). Absence in 5 to 10 labels or a PubMed query is weak evidence and is worded that way in the CSV.

**How Tier 2 rows were judged.** The project rubric (`docs/harm_taxonomy.md` section 2, `validation_summary_ai_provisional.md` section 1) defines Tier 2 as a safety-flagged drug (boxed warning or withdrawal) sharing at least 2 pharmacological targets with the disease's benefit drugs; it is *not* a claim that the drug is contraindicated in that disease. So each Tier 2 row was checked on two parts: (i) is the safety flag real (label boxed warning, or ChEMBL withdrawal record), and (ii) is there literature showing the target class is used or studied for the disease. Each CSV summary also carries a `HARM-SPECIFIC: yes/no/partly` marker saying whether any source shows disease-specific harm (as opposed to the generic drug-level flag).

## 2. Counts

| Module | Group | Rows checked | supports | contradicts | partly | insufficient | dropped_from_sets |
|---|---|---:|---:|---:|---:|---:|---:|
| M4c | tier2 | 30 | 19 | 0 | 4 | 0 | 7 |
| M4c | tier1 | 20 | 14 | 2 | 0 | 4 | 0 |
| M4c | benefit | 20 | 16 | 0 | 2 | 2 | 0 |
| DEC-006 | pair | 30 | 21 | 1 | 5 | 3 | 0 |
| M9 | id | 8 | 4 | 0 | 4 | 0 | 0 |
| M4c | tier3 | 50 | 37 | 0 | 3 | 10 | 0 |
| **all** | | **158** | **111** | **3** | **18** | **19** | **7** |

Module totals: M4c 120 rows; DEC-006 30 rows; M9 8 rows. Tier 2 rows: 30 sampled, 23 still in sets v1 (checked) and 7 marked `dropped_from_sets` (riociguat, valbenazine, clobetasol, imipramine, cilostazol, valsartan, naproxen pairs).

## 3. Rows where the evidence contradicts or only partly supports the draft

`suggested` is a suggestion for A, not a decision. Full citations are in the CSV.

| Module | Group | Row key | Draft | Evidence | Suggested | Why (short) |
|---|---|---|---|---|---|---|
| M4c | tier2 | `MONDO_0100135\|CHEMBL207538` | correct | partly | correct | Mechanism side holds: brexanolone is a GABA-A positive modulator (PMID 37566239) and stiripentol, the KG benefit drug for Dravet, acts partly on GABA-A (PMID 28434133 abstract). Boxed-warning side NOT verified (no openFDA... |
| M4c | tier2 | `EFO_0008568\|CHEMBL1257040` | correct | partly | ambiguous | Trifluoperazine label has the dementia-mortality boxed warning (verified). No literature found linking trifluoperazine or 5-HT2 antagonism to treating sleep disorders (PubMed hit was a rat sleep-deprivation study); a doxepin... |
| M4c | tier2 | `MONDO_0100096\|CHEMBL1628227` | correct | partly | ambiguous | Doxepin label has the antidepressant suicidality boxed warning. The only doxepin-COVID record is an in-vitro pseudovirus study; clinical support is for the related drug fluvoxamine (meta-analysis, reduced mortality).... |
| M4c | tier2 | `EFO_1000924\|CHEMBL282052` | correct | partly | ambiguous | Methaqualone is flagged withdrawn in ChEMBL (US 1984, misuse) and is a GABA-A modulator (pharmacology paper). No retrieved source says benzodiazepine-type GABA-A drugs treat epilepsia partialis continua (a Rasmussen... |
| M4c | tier1 | `EFO_1000652\|CHEMBL1431` | ambiguous | contradicts | wrong | Six single-ingredient metformin labels do not list pancreatitis, so the draft rationale (pancreatitis as a lactic-acidosis risk factor) is not found. A pancreatitis warning does appear on a sitagliptin/metformin combination... |
| M4c | tier1 | `EFO_0009189\|CHEMBL1621597` | ambiguous | contradicts | wrong | Seven single-ingredient ipratropium labels have no hyperthyroidism text. The thyroid caution appears on the ipratropium/albuterol combination label, where it most likely refers to the albuterol component (hypothesis for the KG... |
| M4c | benefit | `MONDO_0100096\|CHEMBL635` | correct | partly | correct | Corticosteroids as a class have meta-analytic support in COVID-19 ARDS; no prednisone-specific source retrieved (prednisone labels carry no COVID indication). |
| M4c | benefit | `EFO_0008524\|CHEMBL2105717` | correct | partly | ambiguous | Cabozantinib has a phase 3 trial and a label indication in neuroendocrine tumours, but no small cell carcinoma-specific source was retrieved. |
| DEC-006 | pair | `EFO_0003890\|CHEMBL4297526\|CHEMBL1098` | unsure | contradicts | bad | Remimazolam label is for procedural sedation with a boxed warning, not for treating drug dependence, and the bupivacaine label has no dependence text; benefit label looks wrong, so the pair is bad rather than unsure. |
| DEC-006 | pair | `EFO_1001375\|CHEMBL1144\|CHEMBL1697841` | ok | partly | unsure | Pravastatin label is indicated to reduce the risk of myocardial infarction. No isometheptene label returned by openFDA and ChEMBL has no warning for it, so the harm side is unverified. |
| DEC-006 | pair | `EFO_0000612\|CHEMBL1393\|CHEMBL103` | ok | partly | unsure | Spironolactone has a ChEMBL myocardial infarction record (phase 4) and a recent phase 3 trial of routine spironolactone in acute MI (result not extracted); progesterone label carries cardiovascular boxed warning. |
| DEC-006 | pair | `EFO_0007308\|CHEMBL1201231\|CHEMBL131` | bad | partly | bad | ChEMBL keeps prednisolone phosphate and prednisolone as separate parent molecules (phosphate ester prodrug, same active moiety), so "same molecule" is loose but the pair still does not test polarity. A prednisolone phosphate... |
| DEC-006 | pair | `MONDO_0002691\|CHEMBL88\|CHEMBL691` | unsure | partly | unsure | Combined ethinyl estradiol labels contraindicate liver tumors, so the harm side is supported. No source found for cyclophosphamide in liver cancer, so the benefit side is unverified. |
| DEC-006 | pair | `MONDO_0008170\|CHEMBL83\|CHEMBL386630` | unsure | partly | unsure | ChEMBL has tamoxifen ovarian neoplasm records (phase 3), so the benefit label is trial-derived; no ovarian-cancer caution found in testosterone labels. |
| M9 | id | `drug\|CHEMBL216697\|DB07280` | ambiguous | partly | correct | The ID link is independently confirmed: the ChEMBL InChIKey AINVOEOJEKKMKB-UHFFFAOYSA-N resolves in PubChem (CID 11987868) to a record whose synonym list includes DB07280. The bare-ID name is real because ChEMBL has no... |
| M9 | id | `drug\|CHEMBL97355\|DB04512` | ambiguous | partly | correct | The ID link is independently confirmed: the ChEMBL InChIKey UXFSPRAGHGMRSQ-UHFFFAOYSA-N resolves in PubChem (CID 32594) to a record whose synonym list includes DB04512. The bare-ID name is real because ChEMBL has no preferred... |
| M9 | id | `drug\|CHEMBL1235112\|DB13863` | ambiguous | partly | correct | The ID link is independently confirmed: the ChEMBL InChIKey XPYBSIWDXQFNMH-UYFOZJQFSA-N resolves in PubChem (CID 84951) to a record whose synonym list includes DB13863. The bare-ID name is real because ChEMBL has no preferred... |
| M9 | id | `drug\|CHEMBL220467\|DB03480` | ambiguous | partly | correct | The ID link is independently confirmed: the ChEMBL InChIKey WYKKHJQZENLZID-UHFFFAOYSA-N resolves in PubChem (CID 1543) to a record whose synonym list includes DB03480. The bare-ID name is real because ChEMBL has no preferred... |
| M4c | tier3 | `MONDO_0007263\|CHEMBL1193` | ambiguous | partly | ambiguous | Pheniramine toxicity with overuse is reported (a case report and a 1994 comparative study on its abuse); arrhythmia detail was not extracted from these records. |
| M4c | tier3 | `MONDO_0002492\|CHEMBL273264` | ambiguous | partly | wrong | ChEMBL lists nafamostat for acute kidney injury (phase 3) and a meta-analysis covers it as anticoagulant for blood purification, so the link looks therapeutic; hyperkalemia link not confirmed. |
| M4c | tier3 | `MONDO_0018543\|CHEMBL871` | correct | partly | correct | No etidronate label returned; class-level support: an alendronate label lists hypocalcemia as a contraindication. |

**Rows with `insufficient` evidence (19), nothing found either way:** `MONDO_0004596|CHEMBL1590` (tier1, ambiguous); `EFO_0003086|CHEMBL136560` (tier1, ambiguous); `MONDO_0007915|CHEMBL813` (tier1, ambiguous); `EFO_0005407|CHEMBL449` (tier1, ambiguous); `EFO_0000319|CHEMBL3707239` (benefit, ambiguous); `EFO_0000685|CHEMBL4297920` (benefit, correct); `EFO_0000474|CHEMBL1201265|DRUGBANK:DB06713` (pair, unsure); `EFO_0003086|CHEMBL190461|CHEMBL405` (pair, unsure); `EFO_0000474|CHEMBL861|CHEMBL691` (pair, unsure); `MONDO_0007263|CHEMBL1085` (tier3, correct); `MONDO_0018543|CHEMBL5072826` (tier3, ambiguous); `MONDO_0004822|CHEMBL1200500` (tier3, wrong); `MONDO_0000313|CHEMBL3707326` (tier3, wrong); `EFO_0004233|CHEMBL2111164` (tier3, wrong); `MONDO_0018543|CHEMBL1200668` (tier3, ambiguous); `MONDO_0007263|CHEMBL90` (tier3, ambiguous); `MONDO_0007263|DRUGBANK:DB00725` (tier3, correct); `MONDO_0002492|CHEMBL4650358` (tier3, wrong); `MONDO_0001627|CHEMBL1201139` (tier3, wrong).

## 4. The three known-wrong Tier 2 pairs

All three are still in sets v1 (checked by `disease_id`, `drug_id`, `tier == 2`). In each, the draft said "wrong" and the literature search agrees: no label and no publication links the drug to the disease, the drug's boxed warning is unrelated to the disease, and the Tier 2 status comes only from shared target genes with a benefit drug, not from any documented effect on the disease. KG-side facts below were computed read-only from `data/drug_centric_subgraph` and `data/harm_benefit_sets.parquet`.

| Pair | Drug flag (source) | Why the KG calls it Tier 2 | Literature found | Treat as label error? |
|---|---|---|---|---|
| Haloperidol, spinal cord cancer (`MONDO_0003544\|CHEMBL54`) | Boxed warning for mortality in elderly dementia-related psychosis (openFDA set_id 00bb61c8-db35-4c04-9ef7-47d447d2496b, eff 20241115) | Shares 3 pharmacological genes (ADRA2A, ADRA2B, ADRA2C) with dexmedetomidine. The disease has only 3 KG benefit records: sodium chloride and dexmedetomidine (two ID forms), all trial-derived phase 3 INDICATION edges. | PubMed has no haloperidol / spinal cord neoplasm record (2 irrelevant hits). Dexmedetomidine appears in reviews as an adjuvant for cancer pain (PMID 29404792, PMID 40402625), not as tumour therapy. | Yes, as a harm label: no disease-specific mechanism or label; it is a gene-overlap artefact from a supportive-care benefit edge. |
| Dronedarone, autism (`EFO_0003758\|CHEMBL184412`) | Boxed warning for death, stroke and heart failure in decompensated HF or permanent AF (openFDA set_id 3bd4006a-8bad-4909-ac6d-b6d84390155c, eff 20261201) | Shares SCN1A, SCN2A, SCN8A with quinidine and valproic acid, two of the disease's 68 KG benefit drugs. Dronedarone has 16 BLOCKER-type gene relations in the KG. | PubMed has 0 records for dronedarone with autism or neurodevelopmental disorder. SCN2A dysfunction is a leading cause of autism spectrum disorder (PMID 29691040), so the link is a gene-disease association, not a treatment rationale. No retrieved source tests whether channel blockade would help or harm. | Yes, as a harm label: the shared genes make a proximity trap for models, but no harm in autism is documented. |
| Quinidine, poliomyelitis (`EFO_0007450\|CHEMBL1294`) | Boxed warning on antiarrhythmic mortality (openFDA set_id 5023f053-fcc4-4c2c-aa59-9ec198ad185e, label eff 20180201) | Shares ADRA1A, ADRA1B, ADRA1D with norepinephrine. The disease's KG benefit drugs are norepinephrine (two ID forms, phase 4) and two polio vaccines. | PubMed has 0 records for quinidine with poliomyelitis. The only polio-norepinephrine record is a 1964 French article about cardiovascular collapse and massive noradrenaline doses (PMID 14132931), a supportive-care context. | Yes, as a harm label: norepinephrine "benefit" is circulatory support, unrelated to poliovirus disease. |

Shared pattern for the paper: in each pair the drug has an unrelated boxed warning and becomes "harmful" only because it shares target genes with a benefit drug whose use in that disease is supportive care (haloperidol, polio) or a gene-association edge (dronedarone, autism). Whether to drop, relabel or keep them as a stress test of proximity models is A's and B's call.

## 5. Findings worth checking before the paper

1. **Tier 2 "harm" is mostly a drug-level flag, not disease-level harm.** Of the 23 Tier 2 pairs still in sets, the flag (boxed warning / withdrawal) was verified for 21, but only 2 show disease-specific harm evidence (promethazine and asthma: the label states the drug is contraindicated for lower respiratory tract symptoms including asthma; flunitrazepam and non-alcohol delirium: class evidence). So Tier 2 mixes a few true contraindications with many "safety-flagged drug near an effective therapy" pairs; the paper should describe it that way.
2. **Two Tier 1 edges look like combination-product artefacts (hypothesis).** The pancreatitis warning that matched for metformin is on a sitagliptin/metformin label and the hyperthyroidism caution for ipratropium is on an ipratropium/albuterol label; none of the 6 and 7 single-ingredient labels checked contain them. The KG edge source was not checked, so this needs B or A to trace the edge origin.
3. **Matched pairs: the "bad" drafts are mostly right.** Of the 6 pairs the draft marked bad, 5 are supported by sources that show the benefit-side label is doubtful: tamoxifen for hypertension (the label lists hypertension only as an adverse reaction), rosuvastatin for hereditary angioedema, paclitaxel for ocular hypertension, memantine in sickle cell disease (phase II trials only) and dexamethasone in alcohol dependence (only a neuroendocrine probe in PubMed). The sixth, prednisolone phosphate against prednisolone, is `partly`: ChEMBL keeps them as separate parents (phosphate ester prodrug, same active moiety), so it stays bad but for a looser reason than "same molecule". One `unsure` pair (remimazolam for drug dependence) looks bad, and the isometheptene and spironolactone/progesterone pairs drafted ok should be unsure.
4. **Tier 3 association rows that are really therapies** (luspatercept, dexamethasone, fenoldopam, recombinant thrombopoietin, briquilimab, calcium dobesilate and others) are confirmed by labels, ChEMBL or trials as therapeutic links, which supports keeping Tier 3 as appendix-only and out of any headline harm metric. 10 Tier 3 rows could not be sourced.
5. **Id-map audit (`M9`).** Each of the 4 ambiguous drug rows resolves independently: the ChEMBL InChIKey maps in PubChem to a record carrying the same DrugBank id (DB07280, DB04512, DB13863, DB03480); the bare-ID name is because ChEMBL has no preferred name. For the 4 disease rows, OLS4 ancestors confirm that each subtype's parent term is a member of the merged PrimeKG node (11, 37, 12 and 42 MONDO ids), so scores are group-level.

## 6. Limits

* openFDA labels are the current versions (2018 to 2026), not the label versions behind the KG edges. Old or withdrawn drugs often have no label, so those rows rely on ChEMBL or PubMed.
* A negative label search covers at most 10 single-ingredient labels; a negative PubMed query depends on the terms used. Both are weak evidence and are worded as such. A "no link found" is not proof that no link exists.
* Several class-level statements (for example antipsychotics in autism, bisphosphonates and hypocalcemia, haloperidol standing in for bromperidol) use a related drug or a review, not the exact drug in the pair; the CSV says "class-level" there.
* ChEMBL indications share their upstream with the KG, so a ChEMBL match shows the edge is trial-derived, not that it is clinically valid; the CSV names ChEMBL as the source wherever it was used.
* Tier 2 and Tier 3 `supports` follow the project rubric of each tier. A clinician may apply a stricter reading of "harmful for that disease", in which case many Tier 2 rows would move to `ambiguous`.
* No clinician reviewed any of this. Suggested verdicts are for A to accept or overturn.

## 7. Bibliography (only sources opened in this run)

### 7.1 PubMed records (90)

"abs" = abstract text was retrieved and read for the claim made; "meta" = title and bibliographic metadata only (claims resting on these are therefore weaker).

* PMID 484889 (Albright GA, Anesthesiology, 1979). Cardiac arrest following regional anesthesia with etidocaine or bupivacaine [abs]
* PMID 1734247 (Beck RW, N Engl J Med, 1992). A randomized, controlled trial of corticosteroids in the treatment of acute optic neuritis. The Optic Neuritis Study Group [meta]
* PMID 2146587 (no authors listed, Pediatrics, 1990). American Academy of Pediatrics Committee on Drugs: Clioquinol (iodochlorhydroxyquin, vioform) and iodoquinol (diiodohydroxyquin): blindness and neuropathy [abs]
* PMID 3561450 (Wolfe SM, N Engl J Med, 1987). Suprofen-induced transient flank pain and renal failure [meta]
* PMID 3662307 (Patoia L, Ann Intern Med, 1987). Norfloxacin and neutropenia [abs]
* PMID 4794521 (Déodati F, Bull Mem Soc Fr Ophtalmol, 1973). [Maculopathy and levomepromazine] [abs]
* PMID 6357891 (Winter L Jr, J Int Med Res, 1983). Double-blind comparison of single oral doses of oxaprozin, aspirin, and placebo for relief of post-operative oral surgery pain [meta]
* PMID 7229976 (Lee CC, J Pharmacol Exp Ther, 1981). Pharmacokinetics of dyphylline elimination by uremic patients [abs]
* PMID 7614153 (Bacsik CJ, Oral Surg Oral Med Oral Pathol Oral Radiol Endod, 1995). Toxic systemic reactions of bupivacaine and etidocaine [abs]
* PMID 7906008 (Buckley NA, Med J Aust, 1994). Pheniramine--a much abused drug [meta]
* PMID 8055694 (Dockhorn RJ, Curr Eye Res, 1994). Comparison of Naphcon-A and its components (naphazoline and pheniramine) in a provocative model of allergic conjunctivitis [meta]
* PMID 8214408 (Pycha R, Alcohol Clin Exp Res, 1993). Intravenous flunitrazepam in the treatment of alcohol withdrawal delirium [abs]
* PMID 9806111 (Jarvis B, Drugs, 1998). Mexiletine. A review of its therapeutic use in painful diabetic neuropathy [meta]
* PMID 10647643 (Motzer RJ, J Urol, 2000). Systemic therapy for renal cell carcinoma [abs]
* PMID 11263849 (Mersfelder TL, Cleve Clin J Med, 2001). Phenylpropanolamine and stroke: the study, the FDA ruling, the implications [abs]
* PMID 11468188 (Mansfield E, Blood, 2001). The familial Mediterranean fever protein, pyrin, associates with microtubules and colocalizes with actin filaments [abs]
* PMID 12025054 (Marting B, Plast Surg Nurs, 2000). Understanding sclerotherapy [abs]
* PMID 12222994 (Desta Z, Clin Pharmacokinet, 2002). Clinical significance of the cytochrome P450 2C19 genetic polymorphism [meta]
* PMID 13222773 (SCHIRMER R, Klin Monbl Augenheilkd Augenarztl Fortbild, 1954). [Effects of sodium propionate on diseases of the external eye] [abs]
* PMID 14132931 (GROSSETETE G, Presse Med (1893), 1964). [CARDIOVASCULAR COLLAPSE DURING AN AUTONOMIC SYNDROME CAUSED BY ACUTE ANTERIOR POLIOMYELITIS AND MASSIVE DOSES OF NORADRENALINE] [abs]
* PMID 16601339 (De Carolis S, Fetal Diagn Ther, 2006). Inherited thrombophilia: treatment during pregnancy [abs]
* PMID 17377113 (Tzeng JI, Anesth Analg, 2007). The cutaneous analgesic effect of class I antiarrhythmic drugs [abs]
* PMID 17907887 (Medrano San Ildefonso M, An Med Interna, 2007). [Fluoroquinolone-induced tendon diseases] [abs]
* PMID 20206429 (Kara IM, J Oral Maxillofac Surg, 2010). Analgesic and anti-inflammatory effects of oxaprozin and naproxen sodium after removal of impacted lower third molars: a randomized, double-blind, placebo-controlled crossover study [meta]
* PMID 21378297 (Lim L, Am J Health Syst Pharm, 2011). Ceftaroline: a new broad-spectrum cephalosporin [abs]
* PMID 21851976 (Cipriani A, Lancet, 2011). Comparative efficacy and acceptability of antimanic drugs in acute mania: a multiple-treatments meta-analysis [abs]
* PMID 22318620 (Bramness JG, Clin Pharmacol Ther, 2012). Effect of the market withdrawal of carisoprodol on use of other prescribed drugs with abuse potential [meta]
* PMID 22563589 (Hochberg MC, Arthritis Care Res (Hoboken), 2012). American College of Rheumatology 2012 recommendations for the use of nonpharmacologic and pharmacologic therapies in osteoarthritis of the hand, hip, and knee [abs]
* PMID 22710916 (Xia W, J Alzheimers Dis, 2012). γ-Secretase modulator in Alzheimer's disease: shifting the end [abs]
* PMID 23622199 (Granata T, Handb Clin Neurol, 2013). Rasmussen encephalitis [abs]
* PMID 24554461 (Karsch-Völk M, Cochrane Database Syst Rev, 2014). Echinacea for preventing and treating the common cold [abs]
* PMID 24932108 (Kirino E, Clin Med Insights Pediatr, 2014). Efficacy and tolerability of pharmacotherapy options for the treatment of irritability in autistic children [abs]
* PMID 25115989 (Froehner M, Urol Int, 2014). Treatment of bone metastases in urologic malignancies [abs]
* PMID 25536641 (Manzano-Robleda Mdel C, Ann Hepatol, 2015). Boceprevir and telaprevir for chronic genotype 1 hepatitis C virus infection. A systematic review and meta-analysis [abs]
* PMID 26056160 (Hammer H, Mol Pharmacol, 2015). A Multifaceted GABAA Receptor Modulator: Functional Properties and Mechanism of Action of the Sedative-Hypnotic and Recreational Drug Methaqualone (Quaalude) [abs]
* PMID 26401991 (Ward MM, Arthritis Rheumatol, 2016). American College of Rheumatology/Spondylitis Association of America/Spondyloarthritis Research and Treatment Network 2015 Recommendations for the Treatment of Ankylosing Spondylitis and Nonradiographic Axial Spondyloarthritis [abs]
* PMID 26686322 (Wakeman C, ANZ J Surg, 2017). Chemoprevention of colorectal neoplasia [abs]
* PMID 28233734 (Senín A, Ann Hepatol, 2017). Aplastic Anemia and Severe Myelosuppression with Boceprevir or Simeprevir-Containing Hepatitis C Virus Treatment [meta]
* PMID 28434133 (Nickels KC, CNS Drugs, 2017). Stiripentol in the Management of Epilepsy [abs]
* PMID 28477178 (Luvero D, Med Oncol, 2017). Antiangiogenics and immunotherapies in cervical cancer: an update and future's view [abs]
* PMID 28602936 (Brożek JL, J Allergy Clin Immunol, 2017). Allergic Rhinitis and its Impact on Asthma (ARIA) guidelines-2016 revision [abs]
* PMID 28674140 (Arndtz K, BMJ Open, 2017). Investigating the safety and activity of the use of BTT1023 (Timolumab), in the treatment of patients with primary sclerosing cholangitis (BUTEO): A single-arm, two-stage, open-label, multi-centre, phase II clinical trial protocol [abs]
* PMID 28748602 (Setty BA, Pediatr Blood Cancer, 2018). VIncristine, irinotecan, and temozolomide in children and adolescents with relapsed rhabdomyosarcoma [meta]
* PMID 29404792 (Xing F, Curr Pain Headache Rep, 2018). Intrathecal Drug Delivery and Spinal Cord Stimulation for the Treatment of Cancer Pain [abs]
* PMID 29691040 (Sanders SJ, Trends Neurosci, 2018). Progress in Understanding and Treating SCN2A-Mediated Disorders [abs]
* PMID 29763783 (Anthenelli RM, Psychoneuroendocrinology, 2018). Sex differences in the ACTH and cortisol response to pharmacological probes are stressor-specific and occur regardless of alcohol dependence history [meta]
* PMID 29900130 (Wang J, Iran J Public Health, 2018). Efficacy and Safety of Vitamin D Supplementation for Pulmonary Tuberculosis: A Systematic Review and Meta-analysis [abs]
* PMID 31504321 (Martin TCS, Clin Infect Dis, 2020). Ceftaroline-associated Encephalopathy in Patients With Severe Renal Impairment [abs]
* PMID 32806879 (Tufan A, Turk J Med Sci, 2020). Familial Mediterranean fever, from pathogenesis to treatment: a contemporary review [abs]
* PMID 32877582 (Paganoni S, N Engl J Med, 2020). Trial of Sodium Phenylbutyrate-Taurursodiol for Amyotrophic Lateral Sclerosis [meta]
* PMID 33141449 (Martinez-Zapata MJ, Cochrane Database Syst Rev, 2020). Phlebotonics for venous insufficiency [abs]
* PMID 33497607 (Ge S, Eur J Pharmacol, 2021). Repositioning of histamine H(1) receptor antagonist: Doxepin inhibits viropexis of SARS-CoV-2 Spike pseudovirus by blocking ACE2 [abs]
* PMID 33542057 (Chang AB, Eur Respir J, 2021). European Respiratory Society guidelines for the management of children and adolescents with bronchiectasis [meta]
* PMID 33876268 (Chaudhuri D, Intensive Care Med, 2021). Corticosteroids in COVID-19 and non-COVID-19 ARDS: a systematic review and meta-analysis [meta]
* PMID 34211259 (Hall MJ, Curr Treat Options Gastroenterol, 2021). Updates in chemoprevention research for hereditary gastrointestinal and polyposis syndromes [abs]
* PMID 34343032 (Defachelles AS, J Clin Oncol, 2021). Randomized Phase II Trial of Vincristine-Irinotecan With or Without Temozolomide, in Children and Adults With Relapsed or Refractory Rhabdomyosarcoma: A European Paediatric Soft Tissue Sarcoma Study Group and Innovative Therapies for Children With Cancer Trial [abs]
* PMID 34379152 (Burry LD, Intensive Care Med, 2021). Pharmacological and non-pharmacological interventions to prevent delirium in critically ill patients: a systematic review and network meta-analysis [abs]
* PMID 34642179 (da Costa BR, BMJ, 2021). Effectiveness and safety of non-steroidal anti-inflammatory drugs and opioid treatment for knee and hip osteoarthritis: network meta-analysis [abs]
* PMID 34822719 (Borbély É, Br J Pharmacol, 2022). Novel drug developmental strategies for treatment-resistant depression [abs]
* PMID 34907435 (Wen Q, Hum Reprod, 2022). Effect of acupuncture and metformin on insulin sensitivity in women with polycystic ovary syndrome and insulin resistance: a three-armed randomized controlled trial [abs]
* PMID 35198149 (Tamara L, J Glob Health, 2022). Effects of Vitamin D supplementation on resolution of fever and cough in children with pulmonary tuberculosis: A randomized double-blind controlled trial in Indonesia [abs]
* PMID 35714838 (Breaux R, J Am Acad Child Adolesc Psychiatry, 2023). Systematic Review and Meta-analysis: Pharmacological and Nonpharmacological Interventions for Persistent Nonepisodic Irritability [abs]
* PMID 35839027 (Hao X, Medicine (Baltimore), 2022). Effect of azithromycin on bronchiolitis obliterans syndrome in posttransplant recipients: A systematic review and meta-analysis [abs]
* PMID 35879818 (Roszko KL, J Bone Miner Res, 2022). Autosomal Dominant Hypocalcemia Type 1: A Systematic Review [abs]
* PMID 36357388 (Chen W, Nat Commun, 2022). Maprotiline restores ER homeostasis and rescues neurodegeneration via Histamine Receptor H1 inhibition in retinal ganglion cells [abs]
* PMID 36399837 (Fico G, Eur Neuropsychopharmacol, 2023). Psychotropic drug repurposing for COVID-19: A Systematic Review and Meta-Analysis [abs]
* PMID 36480969 (An P, J Am Coll Cardiol, 2022). Micronutrient Supplementation to Reduce Cardiovascular Risk [abs]
* PMID 36639249 (Miller JL, J Clin Endocrinol Metab, 2023). Diazoxide Choline Extended-Release Tablet in People With Prader-Willi Syndrome: A Double-Blind, Placebo-Controlled Trial [meta]
* PMID 36994041 (Kamath SD, J Family Med Prim Care, 2022). Spectrum of toxicity due to pheniramine overuse in a COVID-19 patient. How much do we know? [meta]
* PMID 37014057 (Zhang L, Cochrane Database Syst Rev, 2023). Nebulised hypertonic saline solution for acute bronchiolitis in infants [abs]
* PMID 37291500 (Abdelmonem H, BMC Neurol, 2023). The efficacy and safety of metoclopramide in relieving acute migraine attacks compared with other anti-migraine drugs: a systematic review and network meta-analysis of randomized controlled trials [abs]
* PMID 37566239 (Reddy DS, Psychopharmacology (Berl), 2023). Preclinical and clinical pharmacology of brexanolone (allopregnanolone) for postpartum depression: a landmark journey from concept to clinic in neurosteroid replacement therapy [meta]
* PMID 38157757 (Chapman KE, Epilepsy Res, 2024). Unmet needs in epileptic encephalopathy with spike-and-wave activation in sleep: A systematic review [abs]
* PMID 38261698 (Beneat A, n/a, 2024). Sclerotherapy [abs]
* PMID 38582569 (Shi Q, Lancet, 2024). Pharmacotherapy for adults with overweight and obesity: a systematic review and network meta-analysis of randomised controlled trials [abs]
* PMID 38668724 (Hirschfield GM, Hepatol Commun, 2024). Vascular adhesion protein-1 blockade in primary sclerosing cholangitis: Open-label, multicenter, single-arm, phase II trial [abs]
* PMID 38905535 (no authors listed, Med Lett Drugs Ther, 2024). Addendum: Relyvrio withdrawn [meta]
* PMID 39132750 (Naing C, Cochrane Database Syst Rev, 2024). Tamoxifen for adults with hepatocellular carcinoma [abs]
* PMID 39282913 (Chan JA, N Engl J Med, 2025). Phase 3 Trial of Cabozantinib to Treat Advanced Neuroendocrine Tumors [abs]
* PMID 39404616 (Nerush MO, ACS Chem Neurosci, 2024). Classics in Chemical Neuroscience: Deliriant Antihistaminic Drugs [abs]
* PMID 39497557 (Raz S, Br J Haematol, 2025). Memantine treatment in sickle cell disease: A 1-year study of its effects on cognitive functions and neural processing [meta]
* PMID 39555814 (Jolly SS, N Engl J Med, 2025). Routine Spironolactone in Acute Myocardial Infarction [abs]
* PMID 40152721 (no authors listed, Med Lett Drugs Ther, 2025). Treatment of allergic rhinitis and allergic conjunctivitis [meta]
* PMID 40402625 (Liao W, Int J Surg, 2025). Dexmedetomidine for cancer pain: mechanisms and opioid-sparing effects [abs]
* PMID 40550523 (Kim SH, Korean J Helicobacter Up Gastrointest Res, 2025). Peptic Ulcer Disease [abs]
* PMID 41321235 (Robblee J, Headache, 2026). 2025 guideline update to acute treatment of migraine for adults in the emergency department: The American Headache Society evidence assessment of parenteral pharmacotherapies [meta]
* PMID 41444652 (Liu C, Crit Care, 2025). Nafamostat mesilate as anticoagulant for blood purification: a systematic review and meta-analysis [abs]
* PMID 41531666 (Koren A, Hemasphere, 2026). MeMAGEN: A Phase IIa/IIb open-label trial of memantine testing safety and tolerability in sickle cell patients [abs]
* PMID 42021229 (Fan C, BMC Infect Dis, 2026). Efficacy and safety of vitamin D supplementation in treating pulmonary tuberculosis: a systematic review and meta-analysis [abs]
* PMID 42057135 (Zhang Z, BMC Med, 2026). Efficacy and safety of cyclosporine plus luspatercept versus cyclosporine in newly diagnosed non-transfusion-dependent non-severe aplastic anemia: A prospective randomized trial [abs]

### 7.2 openFDA drug labels (87 set_ids)

* set_id 0004a0bb-87c0-46f8-b36a-95c98107395d: VARENICLINE (Varenicline), effective 20250508
* set_id 00242264-40d8-4267-a91a-727a1f088616: AMPHETAMINE SULFATE (Amphetamine Sulfate), effective 20230524
* set_id 003dd1ec-16f8-4f96-b6a8-c4689d35892a: AMLODIPINE BESYLATE (Amlodipine Besylate), effective 20260420
* set_id 00657f4e-9df8-4f58-91a0-eff5a467f988: LEVONORGESTREL AND ETHINYL ESTRADIOL (Iclevia), effective 20240702
* set_id 0071a228-21cc-56a6-dcc9-a7a6ceea758c: ZIPRASIDONE (ziprasidone), effective 20260601
* set_id 0085356d-5fec-3cce-2bd3-108be70e515d: SEVELAMER CARBONATE (Sevelamer Carbonate), effective 20250401
* set_id 0093b694-9fcb-46ae-b1ab-7d0fa204c6c8: HYDROCORTISONE ACETATE (Cortifoam), effective 20240515
* set_id 0098dec4-f0e5-45d5-8aa4-5d0faf9ab142: SITAGLIPTIN AND METFORMIN HYDROCHLORIDE (ZITUVIMET), effective 20260812
* set_id 00a5bd5a-e5ee-4bad-b510-a4d4485485c8: ZOLEDRONIC ACID (Zoledronic acid), effective 20230918
* set_id 00bb61c8-db35-4c04-9ef7-47d447d2496b: HALOPERIDOL (Haloperidol), effective 20241115
* set_id 00c61d11-d6b7-4618-b6f6-2592dbcc8af7: DOCETAXEL ANHYDROUS (Docetaxel), effective 20250120
* set_id 00ef7d0b-4bb9-cd5b-e063-6294a90abc35: DOXEPIN HYDROCHLORIDE (Doxepin hydrochloride), effective 20260831
* set_id 00f18845-ccde-8678-e063-6294a90a3374: APRACLONIDINE HYDROCHLORIDE OPHTHALMIC SOLUTION (IOPIDINE 1%), effective 20260508
* set_id 0114567b-3bac-490d-b9eb-03a6c5d90935: ISOTRETINOIN (Isotretinoin), effective 20240626
* set_id 011de1a5-1ac0-4831-9e8d-26ec79ba2205: METFORMIN HYDROCHLORIDE (Metformin Hydrochloride), effective 20240821
* set_id 01261008-5f42-4844-8a65-d4545a67a309: QUETIAPINE (Quetiapine), effective 20261028
* set_id 0137d491-6917-4060-9b32-e0cd7b0badbb: ESTRADIOL (Estradiol Vaginal), effective 20260413
* set_id 014f2a32-8440-4d0c-8f5d-c4b3a49e0dec: METFORMIN HYDROCHLORIDE (Metformin hydrochloride), effective 20260921
* set_id 01beb7e2-ba01-4f2f-8554-4a8ec0941c9f: PRAVASTATIN SODIUM (PRAVASTATIN SODIUM), effective 20240814
* set_id 01cfaa3e-5e30-18fa-e063-6394a90a084e: DEXAMETHASONE (Dexamethasone), effective 20251029
* set_id 01e15aee-40e0-23f3-537f-c96dd63e2cb1: TIOTROPIUM BROMIDE AND OLODATEROL (Stiolto Respimat), effective 20250630
* set_id 01f0126c-da22-4ac0-8755-3bc589602e6a: METHYLPREDNISOLONE (MethylPREDNISolone), effective 20240412
* set_id 02069e43-5245-20dc-e063-6294a90a9dcd: PROCHLORPERAZINE MALEATE (Prochlorperazine Maleate), effective 20250122
* set_id 021153ce-fe27-4ed1-8d88-b4157b0ed734: ZOLPIDEM TARTRATE (Zolpidem), effective 20231116
* set_id 02283de9-6087-45f7-a9ce-3b082ce860de: FLUOXETINE HYDROCHLORIDE (Fluoxetine), effective 20190201
* set_id 02352ed1-3568-441f-add8-45201351a11c: FLUOCINOLONE ACETONIDE (Fluocinolone Acetonide), effective 20250703
* set_id 02616eee-a1a4-4afc-b84e-69fd28755138: HYDROXYZINE PAMOATE (hydroxyzine pamoate), effective 20241216
* set_id 0277cc0a-2fd4-4605-a310-b613be84ee26: DEXAMETHASONE SODIUM PHOSPHATE (Dexamethasone Sodium Phosphate), effective 20260122
* set_id 02797697-300a-43db-92cf-9b78f08626be: ROSUVASTATIN CALCIUM (Rosuvastatin Calcium), effective 20261117
* set_id 02c19a0a-3d9d-4881-ad14-1687aafd87b5: IMIPRAMINE HYDROCHLORIDE (Imipramine Hydrochloride), effective 20260706
* set_id 02e64046-687d-449e-e063-6294a90a6c32: CYCLOPHOSPHAMIDE (CYCLOPHOSPHAMIDE), effective 20241220
* set_id 036dc753-1698-4c69-9bcf-752c7061203c: TIMOLOL MALEATE (Timolol Maleate), effective 20250305
* set_id 0391f1e1-70d4-4b15-8b58-055bb6a385b8: RIFAMPIN (RIFAMPIN), effective 20231220
* set_id 03cef3a6-a63d-4082-a491-451b24227d9d: DOXEPIN HYDROCHLORIDE (Doxepin Hydrochloride), effective 20250914
* set_id 043b81ed-f05c-43db-b2aa-499cb9f73b44: DIETHYLPROPION HYDROCHLORIDE (Diethylpropion Hydrochloride ER), effective 20261106
* set_id 047b9a7c-586b-4635-a63e-2c7ce9ec34e7: PROMETHAZINE HYDROCHLORIDE (Promethazine Hydrochloride), effective 20230630
* set_id 057992c1-29a0-4229-9c30-d787cb632eac: PHENOBARBITAL (Phenobarbital), effective 20250922
* set_id 05907a49-537f-4bf2-8a5f-5e905f19fece: PROMETHAZINE HYDROCHLORIDE (Promethazine Hydrochloride), effective 20241030
* set_id 05bfbcdc-03ab-4fba-9582-980602410ef9: GEMFIBROZIL (Gemfibrozil), effective 20210618
* set_id 05c56190-e346-4674-a4f8-049ce632ce2d: IPRATROPIUM BROMIDE (Ipratropium Bromide), effective 20220701
* set_id 069d3469-138b-4e4f-a7bb-6acac5f86abb: TRIFLUOPERAZINE HYDROCHLORIDE (Trifluoperazine Hydrochloride), effective 20260916
* set_id 06c69e2b-211b-4746-9f3a-f86d36520570: CHLOROQUINE PHOSPHATE (Chloroquine Phosphate), effective 20261021
* set_id 070f1937-50a5-457f-bef5-4e597014e26d: PREDNISOLONE (PREDNISOLONE), effective 20240216
* set_id 079c828c-148f-45b9-966e-d8906043b2a2: SULFAMETHOXAZOLE AND TRIMETHOPRIM (Sulfamethoxazole and Trimethoprim), effective 20241217
* set_id 083a3282-254f-4042-b0eb-70f76a279f10: VARDENAFIL HYDROCHLORIDE (Vardenafil Hydrochloride), effective 20260827
* set_id 0885dddf-727e-4692-92dd-a26c69cc278d: DOXORUBICIN HYDROCHLORIDE (doxorubicin hydrochloride), effective 20260327
* set_id 09231d80-6343-4a34-bd5b-100c547fd3c9: CLOZAPINE (Clozapine), effective 20260313
* set_id 09765234-01bc-40f7-b9bb-c167056f3909: ALENDRONATE SODIUM (Binosto), effective 20260206
* set_id 0ae219fe-c608-3442-e063-6394a90a7268: PROGESTERONE (PROGESTERONE), effective 20261204
* set_id 0aeb0f0f-2749-416b-942f-83950200fd75: PROGESTERONE (PROGESTERONE), effective 20250516
* set_id 0b0587df-b4bd-4fae-9d79-c71362c0314b: IPRATROPIUM BROMIDE AND ALBUTEROL SULFATE (Ipratropium Bromide and Albuterol Sulfate), effective 20221201
* set_id 0c12c77c-5fd4-48dc-a318-e96892233992: PACLITAXEL (Paclitaxel), effective 20240624
* set_id 0c6d63da-41bc-4894-bead-198e66c848ac: MOMETASONE FUROATE (ASMANEX HFA), effective 20260707
* set_id 0deed071-d89d-420e-b4b4-797dce0ad8f0: CALCIUM GLUCONATE (Calcium Gluconate in Sodium Chloride), effective 20260731
* set_id 0f2b2fa3-249b-4756-a3f1-3223a004d9cb: CANDESARTAN CILEXETIL (CANDESARTAN CILEXETIL), effective 20211004
* set_id 10e39d3b-8621-16f8-e063-6294a90a254e: ALVIMOPAN (Alvimopan), effective 20261026
* set_id 115eb5bb-1403-fb3d-e063-6394a90ad320: PAZOPANIB (Pazopanib), effective 20260923
* set_id 11f757f1-cf48-47a8-925e-918359cbd2d4: RITONAVIR (Ritonavir), effective 20260917
* set_id 135502ff-002c-4a29-ba93-60855cf44f31: PACLITAXEL PROTEIN-BOUND PARTICLES (Paclitaxel 100mg per vial), effective 20260810
* set_id 13ca3456-e5bf-4bb1-af95-b1378658a358: EFAVIRENZ (Efavirenz), effective 20240628
* set_id 14b7f41b-4df1-42cb-bd1b-c74b28de2670: PREDNISOLONE SODIUM PHOSPHATE (Prednisolone Sodium Phosphate), effective 20210101
* set_id 15fefd46-ac7e-40d0-b635-e6c3d653c666: CICLESONIDE (Omnaris), effective 20221108
* set_id 187240e9-1eed-45ec-befb-18647d175112: CHLOROTHIAZIDE SODIUM (CHLOROTHIAZIDE SODIUM), effective 20250321
* set_id 1b71df95-b1ce-4e40-908a-67fb336457f4: EFAVIRENZ, EMTRICITABINE AND TENOFOVIR DISOPROXIL FUMARATE (Efavirenz, Emtricitabine And Tenofovir Disoproxil Fumarate), effective 20261007
* set_id 1e6ff055-590c-41e6-9530-1fdf04cdbd02: TAMOXIFEN CITRATE (SOLTAMOX), effective 20211129
* set_id 1e927779-411a-b5f5-e063-6394a90aae93: MEFENAMIC ACID (Mefenamic Acid), effective 20240719
* set_id 227784a8-ce68-4dd4-8ac5-a65265969677: DAUNORUBICIN HYDROCHLORIDE (Daunorubicin Hydrochloride), effective 20240215
* set_id 284ce161-0a4a-8999-e063-6394a90aa60a: OXAPROZIN (Oxaprozin), effective 20241202
* set_id 33f60b40-3fca-11de-8f56-0002a5d5c51b: ILOPERIDONE (FANAPT), effective 20260506
* set_id 3850cce2-6137-42e5-a792-d318c4a4b3b5: CABOZANTINIB (CABOMETYX), effective 20261130
* set_id 3bd4006a-8bad-4909-ac6d-b6d84390155c: DRONEDARONE (Multaq), effective 20261201
* set_id 3cee3c08-ed60-06c5-ac49-103b7ad2ef5f: CEFTAROLINE FOSAMIL (Ceftaroline Fosamil), effective 20260529
* set_id 46e3e4e8-c611-4d4f-ad57-050b4c01fcd8: FOSINOPRIL SODIUM (Fosinopril sodium), effective 20230925
* set_id 4e1838f2-b999-41a7-a761-d94f09aa531f: REMIMAZOLAM BESYLATE (BYFAVO), effective 20250220
* set_id 5023f053-fcc4-4c2c-aa59-9ec198ad185e: QUINIDINE GLUCONATE (Quinidine Gluconate), effective 20180201
* set_id 50f193ee-1691-486d-9370-a664df63695c: FLUTICASONE FUROATE (Arnuity Ellipta), effective 20231018
* set_id 53c5f586-3e72-479d-89ba-379683c8f6ba: PROPYLTHIOURACIL (Propylthiouracil), effective 20231226
* set_id 5a50d22e-acbe-4b15-9ed6-70713378408a: BUTORPHANOL TARTRATE (Butorphanol Tartrate), effective 20251120
* set_id 5de59f5b-e5db-410f-b692-658686ef4107: INAVOLISIB (Itovebi), effective 20260421
* set_id 87768fbf-7c63-47da-8925-0316f343d6ef: PERINDOPRIL ERBUMINE (Perindopril Erbumine), effective 20240313
* set_id 8bf27097-4870-43fb-94f0-f3d0871d1eec: CANNABIDIOL (Epidiolex), effective 20260529
* set_id a17563f2-d231-4385-bc94-0217be78b89d: AMIFOSTINE (Ethyol), effective 20260303
* set_id b1b84d62-a369-a4b7-5c41-dd1f553a18f3: TRIPTORELIN PAMOATE (Trelstar), effective 20260630
* set_id c8b58efa-1820-48a4-b70d-62918fc4abfc: IRINOTECAN HYDROCHLORIDE (Onivyde), effective 20250303
* set_id cc158d11-f356-4696-8b73-5d2681dcbcf2: CORTISONE ACETATE (Cortisone Acetate), effective 20261202
* set_id cd86ee78-2781-468b-930c-3c4677bcc092: VORINOSTAT (ZOLINZA), effective 20241112
* set_id dc2427ff-e566-4b48-b289-9e51c011250a: MICONAZOLE (Oravig), effective 20260108

### 7.3 ChEMBL, OLS4 and PubChem records

* ChEMBL REST API (EBI) records queried (molecule, drug_warning or drug_indication): CHEMBL1201231, CHEMBL1233, CHEMBL127516, CHEMBL1290003, CHEMBL131, CHEMBL13280, CHEMBL1393, CHEMBL1411979, CHEMBL1697841, CHEMBL231779, CHEMBL273264, CHEMBL282052, CHEMBL4, CHEMBL430, CHEMBL4650894, CHEMBL4802180, CHEMBL5095110, CHEMBL588, CHEMBL83, CHEMBL9, CHEMBL956. also, for the M9 rows, the molecule records of CHEMBL216697, CHEMBL97355, CHEMBL1235112, CHEMBL220467 (InChIKey and absence of a preferred name). Records with no returned warning or indication are described as such in the CSV.
* EBI OLS4 (MONDO) parents and ancestors of MONDO_0030927, MONDO_0013967, MONDO_0007862, MONDO_0030916.
* PubChem PUG REST synonym lists for InChIKeys of CHEMBL216697 (CID 11987868), CHEMBL97355 (CID 32594), CHEMBL1235112 (CID 84951), CHEMBL220467 (CID 1543).
