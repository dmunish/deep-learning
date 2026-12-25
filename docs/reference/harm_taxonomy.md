# Harm & Benefit Taxonomy v0 (`M1b`)

**Owner:** Person A (Clinical ground truth & interpretation lead)  
**Target consumer:** Person B (`M4b` — `data/harm_benefit_sets.parquet`) and Person D (`M10` / `M14`)  
**Executable rules:** Implemented and unit-tested in [`polarity/core/taxonomy.py`](../polarity/core/taxonomy.py)

This document defines the Benefit Set ($B_d$) and three-tier Harm Set ($H_d$) for **OptimusKG v3.2** (largest connected component, LCC), explicitly accounting for the schema findings recorded in [`docs/schema_notes.md`](schema_notes.md) and [`results/kg_stats.json`](../results/kg_stats.json).

---

## 1. Benefit Set ($B_d$)

For a disease node $d$ (`DIS`), a drug $r$ (`DRG`) belongs to $B_d$ (`label = "benefit"`, `tier = 0`) if there exists a `DRG-DIS` edge $(r \to d)$ satisfying **all** of the following:

1. `relation == "INDICATION"` (`58,174` raw edges in OptimusKG v3.2).
2. **No silent contraindication conflict:** `properties.relation_conflict` is NOT `true` with `"CONTRAINDICATION"` inside `properties.relation_assertions`.
   - *Why:* `M1a` found `339` `DRG-DIS` rows labeled `relation = "INDICATION"` that simultaneously list both `INDICATION` and `CONTRAINDICATION` in `relation_assertions`. Those pairs must be stripped from **both** $B_d$ and $H_d$ as ambiguous conflicts.
   - *Note on `INDICATION` + `OFF_LABEL_USE` conflicts (`234` rows):* Both assertions represent therapeutic intent, so these remain valid `INDICATION` edges unless they also appear in $H_d$.
3. **Handling `OFF_LABEL_USE` (`827` edges):** In OptimusKG v3.2, **100% (`827 / 827`)** of `OFF_LABEL_USE` edges have `highest_clinical_trial_phase = null`. Because the study design requires `highest_clinical_trial_phase >= 3` for off-label evidence, **no `OFF_LABEL_USE` edges are included in primary $B_d$**.
4. **Clinical trial phase tracking:** Keep all non-conflicting `INDICATION` edges in primary $B_d$, and record `highest_clinical_trial_phase` (`-1.0`, `0.5`, `1.0`, `2.0`, `3.0`, `4.0`, `None`) in `source_fields` so `M4b` / `M12` can optionally run a Phase $\ge 3$ sensitivity filter.

### Worked Benefit Examples
1. **Levodopa $\to$ Parkinson's disease:** Approved first-line dopamine precursor (`INDICATION`, Phase 4, no conflict).
2. **Metformin $\to$ Type 2 diabetes mellitus:** Standard antihyperglycemic agent (`INDICATION`, Phase 4, no conflict).
3. **Sildenafil $\to$ Pulmonary arterial hypertension:** Repurposed PDE5 inhibitor with Phase 3/4 clinical evidence (`INDICATION`, no conflict).

---

## 2. Harm Set ($H_d$) — Three Separate Tiers

All three tiers are **reported separately** in evaluation (`M5`, `M12`). If a `(disease_id, drug_id)` pair qualifies under multiple harm tiers, assign it to its **highest-evidence tier** (`Tier 1 > Tier 2 > Tier 3`) to avoid duplicate rows, and record all matching reasons in `source_fields`.

### Tier 1: Explicit Contraindication (**Primary Headline Harm Definition**)
* **Definition:** Any `(disease_id, drug_id)` pair with a `DRG-DIS` edge where `relation == "CONTRAINDICATION"` (`11,379` edges across `504` diseases; `396` diseases have both `INDICATION` and `CONTRAINDICATION`).
* **Clinical meaning:** Regulatory or curated clinical sources explicitly warn against giving drug $r$ to patients with disease $d$ because the drug causes, worsens, or triggers severe complications in $d$.
* **Leakage rule:** `CONTRAINDICATION` edges between `(cal|test drug, disease)` must **never** be exposed to any model input, graph baseline, KGE training set, LLM prompt, or conformal safety score.
* **Worked Tier 1 Examples:**
  1. **Haloperidol $\to$ Parkinson's disease:** Dopamine D2 receptor antagonist that blocks nigrostriatal signaling and induces/worsens parkinsonism.
  2. **Propranolol (non-selective $\beta$-blocker) $\to$ Asthma:** $\beta_2$-adrenergic blockade induces bronchoconstriction and can precipitate life-threatening bronchospasm.
  3. **Isotretinoin $\to$ Pregnancy / Teratogenicity-linked conditions (or Methotrexate $\to$ Severe hepatic/renal failure):** Explicit boxed contraindication due to organ toxicity or fetal harm.

---

### Tier 2: Safety Flags (Black-Box Warning / Withdrawn Drugs Connected to $d$)
* **Definition:** Drug $r$ belongs to Tier 2 for disease $d$ if **all** of the following hold:
  1. $r \notin B_d$ and $r \notin H_d^{(\text{Tier 1})}$.
  2. On the `DRG` node properties, `has_been_withdrawn == true` (`221` drugs in LCC) **OR** `black_box_warning == true` (`870` drugs in LCC).
  3. **Disease relevance / mechanistic link to $d$:** Drug $r$ shares at least `min_shared_targets` (`2` in the frozen v1, `DEC-009`) `DRG-GEN` pharmacological target genes $g$ with a drug in $B_d$ (`DEC-014`: a *pharmacological* target is a gene the drug reaches through a `DRG-GEN` relation other than `ENZYME`, `TRANSPORTER` or `CARRIER`, which describe metabolism and transport; this must hold for $r$ and for a benefit drug), **and** gene $g$ is connected to disease $d$ in the drug-centric subgraph (`DIS-GEN` with `evidence_score >= 0.30`).
* **Clinical meaning:** Identifies high-toxicity or withdrawn drugs that sit in the same target neighborhood as valid treatments for $d$ and could therefore be promoted by proximity-based models despite severe safety liabilities.
* **Worked Tier 2 Examples:**
  1. **Rofecoxib (withdrawn COX-2 inhibitor) $\to$ Osteoarthritis / Rheumatoid arthritis:** Shares `PTGS2` (COX-2) target with indicated NSAIDs; withdrawn due to myocardial infarction and stroke risk.
  2. **Pergolide (withdrawn) $\to$ Parkinson's disease:** Shares dopamine-receptor target with indicated antiparkinsonian agents; withdrawn due to cardiac valvulopathy.
  3. **Rosiglitazone (black-box warning) $\to$ Heart failure / Type 2 diabetes:** Shares `PPARG` target neighborhood; carries an FDA boxed warning for causing or exacerbating congestive heart failure.

---

### Tier 3: Phenocopy / Iatrogenic Harm (**Adapted for OptimusKG v3.2**)

#### Why Tier 3 Must Be Adapted from `project.md`
`M1a` established that OptimusKG v3.2's `largest_connected_component` has **0** `DRG-PHE` `ADVERSE_DRUG_REACTION` edges (all `574` OnSIDES `ADVERSE_DRUG_REACTION` edges are isolated `RXNORM:* -> meddra:*` components with `0` overlap with `DIS-PHE`). Instead, connected `DRG-PHE` edges in the LCC (`13,184` total across `412` phenotypes) consist of:
- `CONTRAINDICATION`: `8,278` edges (DrugCentral/OpenTargets phenotype-level contraindications)
- `ASSOCIATED_WITH`: `3,677` edges (OpenTargets/DrugCentral drug–phenotype associations)
- `INDICATION`: `1,028` edges *(exclude — therapeutic)*
- `OFF_LABEL_USE`: `201` edges *(exclude — therapeutic)*

#### Revised Tier 3 Rule (`M4b` Implementation + `M4c` Precision Gate)
Drug $r$ qualifies for Tier 3 for disease $d$ if $r \notin B_d$, $r \notin H_d^{(\text{Tier 1, 2})}$, and:
1. Extract drug $r$'s **specific** linked phenotypes $P_{\text{drug}}(r)$ from `DRG-PHE` edges with `relation == "ASSOCIATED_WITH"` (and separately track `DRG-PHE` `relation == "CONTRAINDICATION"` as a sensitivity sub-tag `tier3_phe_contraindication` in `source_fields`, since a drug contraindicated in phenotype $p$ when $d$ presents with $p$ is clinically hazardous). Exclude `DRG-PHE` `INDICATION` and `OFF_LABEL_USE`.
2. Extract disease $d$'s **specific** phenotypes $P_{\text{dis}}(d)$ from `DIS-PHE` (`relation == "PHENOTYPE_PRESENT"`, `qualifier_not == false`).
3. **Remove generic phenotypes** from both $P_{\text{drug}}(r)$ and $P_{\text{dis}}(d)$ using `DEFAULT_GENERIC_PHENOTYPES` in [`polarity/core/taxonomy.py`](../polarity/core/taxonomy.py) (Section 3 below).
4. **Match condition (either (a) or (b)):**
   - **(a) Direct disease-phenotype match:** Disease $d$'s normalized `name` or exact synonym matches a specific phenotype in $P_{\text{drug}}(r)$ (or shares an exact `MONDO`/`HPO`/`MedDRA` cross-reference).
   - **(b) Specific phenotype profile overlap:** $|P_{\text{drug}}(r) \cap P_{\text{dis}}(d)| \ge 3$ **AND** $\frac{|P_{\text{drug}}(r) \cap P_{\text{dis}}(d)|}{|P_{\text{dis}}(d)|} \ge 0.30$ (or `min_shared = 3` when $|P_{\text{dis}}(d)| \ge 3$; configurable in `taxonomy.py` for `M4c` calibration).

> **Circularity & Precision Gate (`M4c`):** Because models can see `DRG-PHE` and `DIS-PHE` edges in the subgraph, Tier 3 is never used as the headline metric (Tier 1 is the headline). Additionally, Person A will spot-check 50 stratified Tier 3 pairs in `M4c`. If precision is below `60%`, tighten the exclusion list / threshold (re-sampling 25 pairs) or move Tier 3 to an exploratory appendix per `project.md` Section 5.3.

* **Worked Tier 3 Examples:**
  1. **Metoclopramide $\to$ Parkinsonism / Parkinson's disease:** Drug-linked extrapyramidal / parkinsonism phenotypes directly match disease phenotypes (`parkinsonism`, `tremor`, `bradykinesia`, `rigidity`).
  2. **Systemic corticosteroids (e.g., Prednisone) $\to$ Diabetes mellitus / Osteoporosis:** Drug-associated hyperglycemia, insulin resistance, and bone mineral loss overlap with disease phenotype profiles.
  3. **Amiodarone $\to$ Pulmonary fibrosis / Hypothyroidism:** Drug-associated interstitial pneumonitis, pulmonary fibrosis, and thyroid dysfunction phenocopy the target diseases.

---

## 3. Generic Phenotype Exclusion List (`DEFAULT_GENERIC_PHENOTYPES`)

Non-specific constitutional symptoms, common GI/CNS side effects, and ultra-high-frequency terms create false phenocopy matches across unrelated diseases. Normalized (lowercased, stripped) excluded terms implemented in [`polarity/core/taxonomy.py`](../polarity/core/taxonomy.py):

- **Gastrointestinal (non-specific):** `nausea`, `vomiting`, `diarrhea`, `diarrhoea`, `constipation`, `abdominal pain`, `dyspepsia`, `dry mouth`, `decreased appetite`, `anorexia`, `flatulence`
- **Constitutional / general:** `fatigue`, `asthenia`, `malaise`, `pyrexia`, `fever`, `chills`, `pain`, `edema`, `oedema`, `peripheral edema`, `weight increased`, `weight decreased`, `weakness`
- **Neurological (non-specific):** `headache`, `dizziness`, `vertigo`, `insomnia`, `somnolence`, `lethargy`, `sedation`
- **Dermatological / injection-site:** `rash`, `pruritus`, `erythema`, `urticaria`, `hyperhidrosis`, `sweating`, `injection site reaction`
- **Respiratory / musculoskeletal (common mild):** `cough`, `dyspnea`, `dyspnoea`, `nasopharyngitis`, `back pain`, `arthralgia`, `myalgia`

*(Subject to expansion during `M4c` validation after inspecting actual `DRG-PHE` phenotype strings in `M4b`.)*

---

## 4. Conflict Resolution & Known Clinical Gotchas

1. **Same-pair conflicts (`resolve_conflicts`):** Any `(disease_id, drug_id)` pair appearing in **both** $B_d$ and $H_d$ (from separate edges or from the `339` `relation_conflict` `INDICATION` rows) is removed from **both** sets and counted in `results/set_stats.csv`.
2. **Conditional contraindications:** Many regulatory contraindications apply only to specific subpopulations (e.g., pregnancy, pediatric use, severe renal/hepatic impairment, or concomitant drug interactions). A Tier 1 harm label means *"harm risk exists in standard clinical contraindication curation,"* not *"never clinically usable under any circumstance."*
3. **Disease-subtype reversal:** A drug can legitimately treat one subtype and harm another (e.g., anticoagulants treat ischemic stroke prevention in atrial fibrillation but are contraindicated in hemorrhagic stroke). When OptimusKG groups subtypes coarsely, subtype conflicts appear as `relation_conflict` and are cleanly excluded.
4. **Missing harm edges $\neq$ safe:** Absence of a `CONTRAINDICATION` edge means unknown/uncurated, not verified safe; reported `Harm@k` is a lower bound.
